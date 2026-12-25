#!/usr/bin/env python3
"""Refit FTX3 per-region calibration temperatures and evaluate pairwise tie-breakers on val/CV."""

import argparse
import hashlib
import json
import math
import struct
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

import train

LABELS = train.LABELS
LABEL_INDEX = train.LABEL_INDEX
READ_LIMIT = 64 * 1024
TAIL_LIMIT = 4096
ASCII_WS = b" \t\r\n\x0b\x0c"

LEGACY_TEMPERATURES = {
    "outer": 1.0,
    "code": 1.0,
    "comment": 0.8,
    "string": 0.32,
}

PAIRWISE_BUCKETS = 1024
DEFAULT_PAIRWISE_CANDIDATES = [
    ("c", "rust"),
    ("markdown", "plain"),
    ("markdown", "html"),
    ("ini", "toml"),
    ("java", "csharp"),
    ("kotlin", "swift"),
]

_WORKER_MODEL = None


def refuse_blind_path(path: Path) -> None:
    """Guard against accidentally tuning or evaluating calibration on blind splits."""
    if "blind" in path.parts:
        raise SystemExit(f"refusing to tune or analyze on blind path: {path}")


def load_ftx3_model(model_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load FTX3 biases, per-class scales, and int8 weights from model.bin."""
    data = model_path.read_bytes()
    magic, buckets, classes, _flags = struct.unpack_from("<4sIII", data, 0)
    if magic != b"FTX3":
        raise SystemExit(f"expected FTX3 model, got {magic!r}")
    if buckets != train.BUCKETS or classes != len(LABELS):
        raise SystemExit(f"unexpected FTX3 shape: buckets={buckets} classes={classes}")
    offset = 16
    biases = np.frombuffer(data, dtype=np.float32, count=classes, offset=offset).astype(np.float64)
    offset += 4 * classes
    scales = np.frombuffer(data, dtype=np.float32, count=classes, offset=offset).astype(np.float64)
    offset += 4 * classes
    weights = np.frombuffer(data, dtype=np.int8, count=classes * buckets, offset=offset).reshape(classes, buckets)
    return biases, scales, weights


def read_path_blood(path: Path) -> bytes:
    """Mirror src/main.blood bounded file reading (64 KiB head + 4 KiB tail)."""
    raw = path.read_bytes()
    if len(raw) <= READ_LIMIT + TAIL_LIMIT:
        return raw
    return raw[:READ_LIMIT] + b"\n" + raw[-TAIL_LIMIT:]


def split_lines_blood(raw: bytes) -> list[bytes]:
    """Mirror src/segments.blood split_lines (split on '\\n', strip trailing '\\r')."""
    lines = []
    start = 0
    total = len(raw)
    while start < total:
        nl = raw.find(b"\n", start)
        if nl == -1:
            end = total
            nxt = total
        else:
            end = nl
            nxt = nl + 1
        if end > start and raw[end - 1] == 13:
            end -= 1
        lines.append(raw[start:end])
        start = nxt
    return lines


def strip_comment_markers(raw: bytes) -> bytes:
    """Mirror src/lib.blood strip_comment_markers."""
    first = raw.lstrip(ASCII_WS)
    is_block_c = first.startswith(b"/*")
    is_block_html = first.startswith(b"<!--")
    out = []
    start = 0
    total = len(raw)
    while start <= total:
        end = raw.find(b"\n", start)
        if end == -1:
            end = total
        cleaned = raw[start:end].lstrip(ASCII_WS)
        if is_block_c:
            cleaned = cleaned.rstrip(ASCII_WS)
            if cleaned.endswith(b"*/"):
                cleaned = cleaned[:-2]
            cleaned = cleaned.rstrip(ASCII_WS)
            if cleaned.startswith(b"/*"):
                cleaned = cleaned[2:]
                if cleaned.startswith(b"*"):
                    cleaned = cleaned[1:]
            elif cleaned.startswith(b"*"):
                cleaned = cleaned[1:]
            cleaned = cleaned.strip(ASCII_WS)
        elif is_block_html:
            if cleaned.startswith(b"<!--"):
                cleaned = cleaned[4:]
            cleaned = cleaned.rstrip(ASCII_WS)
            if cleaned.endswith(b"-->"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip(ASCII_WS)
        else:
            if cleaned.startswith(b"//"):
                rest = cleaned[2:]
                cleaned = rest[1:] if rest.startswith((b"/", b"!")) else rest
            elif cleaned.startswith(b"#"):
                cleaned = cleaned[1:]
            elif cleaned.startswith(b"--"):
                cleaned = cleaned[2:]
            elif cleaned.startswith(b";"):
                cleaned = cleaned[1:]
            cleaned = cleaned.strip(ASCII_WS)
        out.append(cleaned)
        if end >= total:
            break
        start = end + 1
    return b"\n".join(out) + b"\n"


def extract_features_blood(raw: bytes) -> tuple[dict[int, float], float, int]:
    """Mirror src/features.blood extract_features_into returning (normed, l2_norm, raw_events)."""
    sample = raw[:train.MAX_SAMPLE]
    raw_counts: dict[int, int] = {}
    raw_events = 0
    previous = None
    previous_skel = None
    previous_two_skel = None
    prev_nonblank_indent = 0
    prev_nonblank_ended_colon = False
    pos = 0
    sample_len = len(sample)

    def add_feat(tag: int, payload: bytes) -> None:
        nonlocal raw_events
        h = train.fmix32(train.fnv1a_32(tag, payload))
        sign = 1 if (h >> 31) == 0 else -1
        if tag in train.STRUCT_TAGS:
            bucket = h & 0x3FFF
        else:
            bucket = train.STRUCT_BUCKETS + (h % train.LEX_BUCKETS)
        raw_counts[bucket] = raw_counts.get(bucket, 0) + sign
        raw_events += 1

    while pos < sample_len:
        nl = sample.find(b"\n", pos)
        line = sample[pos : nl if nl != -1 else sample_len]
        pos = nl + 1 if nl != -1 else sample_len
        line_len = len(line)
        trim_end = line_len
        while trim_end > 0 and line[trim_end - 1] in (32, 9, 13):
            trim_end -= 1
        ws_end = 0
        has_tab = False
        indent_cols = 0
        if trim_end > 0:
            while ws_end < trim_end and line[ws_end] in (32, 9):
                if line[ws_end] == 9:
                    has_tab = True
                    indent_cols += 4
                else:
                    indent_cols += 1
                ws_end += 1
            if ws_end == 0:
                indent_tag = b"col0"
            elif has_tab:
                indent_tag = b"tab"
            elif ws_end % 4 == 0:
                indent_tag = b"sp4"
            elif ws_end % 4 == 2:
                indent_tag = b"sp2"
            else:
                indent_tag = b"sp_odd"
        else:
            indent_tag = b""

        line_first = None
        line_last = None
        line_count = 0
        in_string = 0
        index = 0

        def emit_token(lex: bytes, skel: bytes) -> None:
            nonlocal line_first, line_last, line_count
            nonlocal previous, previous_skel, previous_two_skel
            if line_count == 0:
                line_first = lex
                line_last = lex
                line_count = 1
                add_feat(train.TAG_LINE_START, lex)
            else:
                line_count += 1
                line_last = lex
                if line_count == 2 and line_first is not None:
                    add_feat(train.TAG_LINE_BIGRAM, line_first + b"\xff" + lex)
            add_feat(train.TAG_UNIGRAM, lex)
            if previous is not None:
                add_feat(train.TAG_BIGRAM, previous + b"\xff" + lex)
            if previous_two_skel is not None and previous_skel is not None:
                add_feat(
                    train.TAG_TRIGRAM,
                    previous_two_skel + b"\xff" + previous_skel + b"\xff" + skel,
                )
            previous_two_skel = previous_skel
            previous_skel = skel
            previous = lex

        while index < line_len:
            b = line[index]
            if in_string != 0:
                if b == 92:
                    index += 2 if index + 1 < line_len else 1
                    continue
                if b == in_string:
                    in_string = 0
                    index += 1
                    continue
                if index + 1 < line_len:
                    sigil = line[index : index + 2]
                    if sigil in train.INTERP_SIGILS:
                        emit_token(sigil, sigil)
                        index += 2
                        continue
                index += 1
                continue
            if b in (32, 9, 13) or b >= 128:
                index += 1
                continue
            if b == 34:
                in_string = 34
                emit_token(b"$str", b"$str")
                index += 1
                continue
            if b == 39:
                prev_ident = index > 0 and (
                    train.is_ascii_alnum(line[index - 1]) or line[index - 1] == 95
                )
                if not prev_ident:
                    in_string = 39
                    emit_token(b"$str", b"$str")
                else:
                    emit_token(b"'", b"'")
                index += 1
                continue
            if train.is_ascii_alpha(b) or b == 95:
                end = index + 1
                while end < line_len and (train.is_ascii_alnum(line[end]) or line[end] == 95):
                    end += 1
                raw_id = line[index:end]
                lex = raw_id.lower()
                shape, style_tag, is_caps, is_pascal = train.classify_ident(raw_id)
                if is_caps or is_pascal:
                    add_feat(train.TAG_CASE_SHAPE, raw_id)
                if style_tag:
                    add_feat(train.TAG_CASE_SHAPE, style_tag)
                skel = lex if lex in train.SKELETON_KEYWORDS else shape
                emit_token(lex, skel)
                index = end
                continue
            if train.is_ascii_digit(b):
                end = index + 1
                while end < line_len and (train.is_ascii_alnum(line[end]) or line[end] in (46, 95)):
                    end += 1
                emit_token(b"0", b"0")
                index = end
                continue
            if index + 4 <= line_len and line[index : index + 4] in train.OPS_4:
                op = line[index : index + 4]
                emit_token(op, op)
                index += 4
                continue
            if index + 3 <= line_len and line[index : index + 3] in train.OPS_3:
                op = line[index : index + 3]
                emit_token(op, op)
                index += 3
                continue
            if index + 2 <= line_len and line[index : index + 2] in train.OPS_2:
                op = line[index : index + 2]
                emit_token(op, op)
                index += 2
                continue
            op = line[index : index + 1]
            emit_token(op, op)
            index += 1

        if line_count > 0 and indent_tag:
            add_feat(train.TAG_INDENT, indent_tag)
            if prev_nonblank_ended_colon and indent_cols > prev_nonblank_indent:
                add_feat(train.TAG_INDENT, b"colon_indent")
            prev_nonblank_indent = indent_cols
            prev_nonblank_ended_colon = line[trim_end - 1] == 58
        if line_last is not None:
            add_feat(train.TAG_LINE_END, line_last)
            if line_first is not None:
                add_feat(train.TAG_LINE_SHAPE, line_first + b"\xff" + line_last)
            if line_count <= 1:
                lb = 1
            elif line_count == 2:
                lb = 2
            elif line_count == 3:
                lb = 3
            elif line_count <= 6:
                lb = 4
            elif line_count <= 10:
                lb = 5
            else:
                lb = 6
            add_feat(train.TAG_LINE_LENGTH, bytes([lb]))

    vals: dict[int, float] = {}
    norm_sq = 0.0
    for bucket, count in raw_counts.items():
        if count == 0:
            continue
        mag = 1.0 + math.log2(abs(count))
        v = mag if count > 0 else -mag
        vals[bucket] = v
        norm_sq += v * v
    if norm_sq <= 0.0:
        return {}, 0.0, raw_events
    l2_norm = math.sqrt(norm_sq)
    return {b: v / l2_norm for b, v in vals.items()}, l2_norm, raw_events


def _init_score_worker(model_path_str: str) -> None:
    global _WORKER_MODEL
    _WORKER_MODEL = load_ftx3_model(Path(model_path_str))


def content_scores_with_model(
    raw_bytes: bytes,
    biases: np.ndarray,
    scales: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute exact FTX3 + 0.25 * window_pool_scores matching src/lib.blood."""
    classes = len(LABELS)
    if not raw_bytes.strip(ASCII_WS):
        return np.zeros(classes, dtype=np.float32)
    feats, l2, _ = extract_features_blood(raw_bytes)
    if l2 <= 0.0 or not feats:
        return np.zeros(classes, dtype=np.float32)
    idx = np.fromiter(feats.keys(), dtype=np.int64)
    val = np.fromiter(feats.values(), dtype=np.float64)
    scores = biases + scales * (weights[:, idx] @ val)

    sample = raw_bytes[:train.MAX_SAMPLE]
    non_blank = []
    start = 0
    slen = len(sample)
    while start <= slen:
        end = sample.find(b"\n", start)
        if end == -1:
            end = slen
        line = sample[start:end]
        if line.strip(ASCII_WS):
            non_blank.append(line)
        if end >= slen:
            break
        start = end + 1

    if len(non_blank) >= 3:
        top1 = np.full(classes, -np.inf, dtype=np.float64)
        top2 = np.full(classes, -np.inf, dtype=np.float64)
        qualifying = 0
        for w in range(len(non_blank) - 2):
            wbytes = non_blank[w] + b"\n" + non_blank[w + 1] + b"\n" + non_blank[w + 2]
            wf, wl2, wr = extract_features_blood(wbytes)
            if wl2 > 0.0 and wr >= 6:
                widx = np.fromiter(wf.keys(), dtype=np.int64)
                wval = np.fromiter(wf.values(), dtype=np.float64)
                dots = scales * (weights[:, widx] @ wval)
                m1 = dots >= top1
                top2[m1] = top1[m1]
                top1[m1] = dots[m1]
                m2 = (~m1) & (dots > top2)
                top2[m2] = dots[m2]
                qualifying += 1
        if qualifying == 1:
            scores = scores + 0.25 * top1
        elif qualifying > 1:
            scores = scores + 0.25 * 0.5 * (top1 + top2)
    return scores.astype(np.float32)


def _score_bytes_worker(raw_bytes: bytes) -> np.ndarray:
    biases, scales, weights = _WORKER_MODEL
    return content_scores_with_model(raw_bytes, biases, scales, weights)


def run_fintax_segments(binary: str, path: Path) -> dict:
    cmd = [binary, "--content-only", "--json", "--top", "25", "--segments", str(path)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def softmax_temp(scores: np.ndarray, temp: float) -> np.ndarray:
    scaled = scores / np.float32(temp)
    ex = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
    return ex / np.sum(ex, axis=1, keepdims=True)


def combine_prob(m: np.ndarray, r: np.ndarray) -> np.ndarray:
    return 1.0 - (1.0 - np.clip(m, 0.0, 1.0)) * (1.0 - np.clip(r, 0.0, 1.0))


def infer_rule_confidence(observed_conf: float, model_conf_at_legacy: float) -> float:
    if observed_conf > model_conf_at_legacy + 1e-4 and (1.0 - model_conf_at_legacy) > 1e-4:
        return min(1.0, max(0.0, 1.0 - (1.0 - observed_conf) / (1.0 - model_conf_at_legacy)))
    return 0.0


def final_dist_truth_prob(
    model_probs: np.ndarray,
    selected: np.ndarray,
    truth: np.ndarray,
    conf: np.ndarray,
) -> np.ndarray:
    """Mirror src/lib.blood final_distribution for the truth class probability."""
    count, num_classes = model_probs.shape
    out = np.zeros(count, dtype=np.float64)
    plain_idx = LABEL_INDEX["plain"]
    for i in range(count):
        sel = int(selected[i])
        tru = int(truth[i])
        p = model_probs[i].astype(np.float64)
        c = float(conf[i])
        orig = float(p[sel])
        if c < orig and orig > 0.0:
            if sel != plain_idx:
                sc = c / orig
                if tru == sel:
                    out[i] = c
                elif tru != plain_idx:
                    out[i] = float(p[tru]) * sc
                else:
                    sum_non_plain = c + (float(np.sum(p[1:])) - orig) * sc
                    out[i] = max(1.0 - sum_non_plain, 0.0)
            else:
                excess = orig - c
                out[i] = c if tru == sel else float(p[tru]) + excess / (num_classes - 1)
        else:
            others = float(np.sum(p)) - orig
            rem = max(1.0 - c, 0.0)
            if tru == sel:
                out[i] = c
            else:
                out[i] = float(p[tru]) * rem / others if others > 0.0 else rem / (num_classes - 1)
    return out


def compute_ece(confs: np.ndarray, corrects: np.ndarray) -> float:
    bins = np.zeros((10, 3), dtype=np.float64)
    idx = np.minimum(9, np.maximum(0, (confs * 10.0).astype(np.int64)))
    for b, c, ok in zip(idx, confs, corrects):
        bins[b, 0] += 1
        bins[b, 1] += c
        bins[b, 2] += 1.0 if ok else 0.0
    total = np.sum(bins[:, 0])
    err = np.sum(np.abs(bins[:, 1] - bins[:, 2]))
    return float(err / total) if total else 0.0


def extract_outer_bytes(raw: bytes, raw_lines: list[bytes], segs: list[dict]) -> bytes:
    non_outer = [s for s in segs if s["kind"] != "outer"]
    if not non_outer:
        return raw
    keep_lines: list[bytes] = []
    for s in segs:
        if s["kind"] == "outer":
            keep_lines.extend(raw_lines[s["start_line"] - 1 : s["end_line"]])
        elif s["kind"] == "comment":
            block = b"\n".join(raw_lines[s["start_line"] - 1 : s["end_line"]])
            if block.lstrip(ASCII_WS).startswith(b"<!--"):
                keep_lines.extend(raw_lines[s["start_line"] - 1 : s["end_line"]])
    outer_bytes = b"\n".join(keep_lines) + b"\n"
    return outer_bytes if outer_bytes.strip(ASCII_WS) else raw


def evaluate_region_temperature(
    scores: np.ndarray,
    truth: np.ndarray,
    sel: np.ndarray,
    correct: np.ndarray,
    rules: np.ndarray,
    temp: float,
) -> dict:
    idx = np.arange(len(truth))
    mp = softmax_temp(scores.astype(np.float32), temp).astype(np.float64)
    mc = mp[idx, sel]
    conf = combine_prob(mc, rules)
    tp_post = final_dist_truth_prob(mp, sel, truth, conf)
    tp_model = mp[idx, truth]
    return {
        "temperature": float(temp),
        "model_nll": float(-np.mean(np.log(np.maximum(1e-12, tp_model)))),
        "post_nll": float(-np.mean(np.log(np.maximum(1e-12, tp_post)))),
        "post_ece": compute_ece(conf, correct),
        "model_ece": compute_ece(mc, correct),
        "avg_conf": float(np.mean(conf)),
        "avg_model": float(np.mean(mc)),
    }


def fit_region_calibration(
    name: str,
    scores: np.ndarray,
    truth: np.ndarray,
    sel: np.ndarray,
    correct: np.ndarray,
    rules: np.ndarray,
    legacy_t: float,
    optimize_post: bool = False,
) -> dict:
    """Fit NLL-minimizing temperature and compare against legacy FTX2 temperature."""
    res_model = minimize_scalar(
        lambda t: evaluate_region_temperature(scores, truth, sel, correct, rules, t)["model_nll"],
        bounds=(0.05, 10.0),
        method="bounded",
    )
    res_post = minimize_scalar(
        lambda t: evaluate_region_temperature(scores, truth, sel, correct, rules, t)["post_nll"],
        bounds=(0.05, 10.0),
        method="bounded",
    )
    recommended_t = float(res_post.x if optimize_post else res_model.x)
    legacy_metrics = evaluate_region_temperature(scores, truth, sel, correct, rules, legacy_t)
    model_opt_metrics = evaluate_region_temperature(scores, truth, sel, correct, rules, float(res_model.x))
    post_opt_metrics = evaluate_region_temperature(scores, truth, sel, correct, rules, float(res_post.x))
    return {
        "region": name,
        "n": int(len(truth)),
        "accuracy": float(np.mean(correct)),
        "legacy": legacy_metrics,
        "opt_model_nll": model_opt_metrics,
        "opt_post_nll": post_opt_metrics,
        "recommended_temperature": recommended_t,
    }


def run_calibration_fit(val_dir: Path, binary: str, model_path: Path, jobs: int) -> dict:
    """Collect all 4 region datasets on val, verify Blood parity, and refit FTX3 temperatures."""
    files = [
        (label, p)
        for label in LABELS
        if (val_dir / label).is_dir()
        for p in sorted((val_dir / label).glob("*.sample"))
    ]
    if not files:
        raise SystemExit(f"no .sample files found under {val_dir}")

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        bin_results = list(ex.map(lambda item: (item[0], item[1], run_fintax_segments(binary, item[1])), files))

    outer_meta = []
    outer_bytes_list = []
    code_meta = []
    code_bytes_list = []
    string_meta = []
    string_bytes_list = []

    for label, path, data in bin_results:
        if not data["sufficient_content"]:
            continue
        raw = read_path_blood(path)
        raw_lines = split_lines_blood(raw)
        segs = data.get("segments", [])
        outer_bytes_list.append(extract_outer_bytes(raw, raw_lines, segs))
        outer_meta.append((
            LABEL_INDEX[label],
            LABEL_INDEX[data["language"]],
            data["language"] == label,
            float(data["confidence"]),
            float(data["content_confidence"]),
        ))
        for s in segs:
            kind = s["kind"]
            if kind == "code" and s.get("hint"):
                code_bytes_list.append(b"\n".join(raw_lines[s["start_line"] - 1 : s["end_line"]]))
                code_meta.append((
                    LABEL_INDEX[s["hint"]],
                    LABEL_INDEX[s["language"]],
                    s["language"] == s["hint"],
                    float(s["confidence"]),
                    float(s["content_confidence"]),
                ))
            elif kind == "string":
                string_bytes_list.append(b"\n".join(raw_lines[s["start_line"] - 1 : s["end_line"]]))
                string_meta.append((
                    LABEL_INDEX[label],
                    LABEL_INDEX[s["language"]],
                    s["language"] == label,
                    float(s["confidence"]),
                    float(s["content_confidence"]),
                ))

    comment_meta = []
    comment_bytes_list = []
    with tempfile.TemporaryDirectory(prefix="fintax-cal-comments-") as tmpdir:
        tmp_root = Path(tmpdir)
        ctasks = []
        for idx, (label, path, data) in enumerate(bin_results):
            if not data["sufficient_content"]:
                continue
            lines = path.read_text(errors="ignore").splitlines()
            if len(lines) < 8:
                continue
            wrapped = tmp_root / f"{idx:05d}-{label}-{path.name}"
            wrapped.write_text("\n".join("// " + ln for ln in lines) + "\n")
            ctasks.append((label, wrapped))
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            cresults = list(ex.map(lambda item: (item[0], item[1], run_fintax_segments(binary, item[1])), ctasks))
        for label, wrapped, data in cresults:
            comments = [s for s in data.get("segments", []) if s["kind"] == "comment"]
            if not comments:
                continue
            seg = max(comments, key=lambda item: item["end_line"] - item["start_line"])
            raw = read_path_blood(wrapped)
            raw_lines = split_lines_blood(raw)
            seg_bytes = b"\n".join(raw_lines[seg["start_line"] - 1 : seg["end_line"]])
            comment_bytes_list.append(strip_comment_markers(seg_bytes))
            comment_meta.append((
                LABEL_INDEX[label],
                LABEL_INDEX[seg["language"]],
                seg["language"] == label,
                float(seg["confidence"]),
                float(seg["content_confidence"]),
            ))

    with ProcessPoolExecutor(
        max_workers=jobs,
        initializer=_init_score_worker,
        initargs=(str(model_path),),
    ) as ex:
        outer_scores = np.vstack(list(ex.map(_score_bytes_worker, outer_bytes_list, chunksize=64)))
        code_scores = np.vstack(list(ex.map(_score_bytes_worker, code_bytes_list, chunksize=32)))
        comment_scores = np.vstack(list(ex.map(_score_bytes_worker, comment_bytes_list, chunksize=64)))
        string_scores = np.vstack(list(ex.map(_score_bytes_worker, string_bytes_list, chunksize=32)))

    def finalize_region(meta, scores, legacy_t, explicit_rules=None):
        truth = np.array([m[0] for m in meta], dtype=np.int64)
        sel = np.array([m[1] for m in meta], dtype=np.int64)
        correct = np.array([m[2] for m in meta], dtype=bool)
        obs_conf = np.array([m[3] for m in meta], dtype=np.float64)
        obs_model = np.array([m[4] for m in meta], dtype=np.float64)
        probs = softmax_temp(scores, legacy_t)
        py_model = probs[np.arange(len(meta)), sel]
        max_diff = float(np.max(np.abs(py_model - obs_model)))
        if max_diff > 1e-4:
            raise SystemExit(f"parity mismatch against {binary}: max_diff={max_diff:.6f}")
        if explicit_rules is not None:
            rules = explicit_rules
        else:
            rules = np.array(
                [infer_rule_confidence(float(c), float(m)) for c, m in zip(obs_conf, py_model)],
                dtype=np.float64,
            )
        return truth, sel, correct, rules, max_diff

    o_t, o_s, o_ok, o_r, o_diff = finalize_region(outer_meta, outer_scores, LEGACY_TEMPERATURES["outer"])
    code_rules = np.array([0.9 if ok else 0.0 for _, _, ok, _, _ in code_meta], dtype=np.float64)
    c_t, c_s, c_ok, c_r, c_diff = finalize_region(code_meta, code_scores, LEGACY_TEMPERATURES["code"], code_rules)
    m_t, m_s, m_ok, m_r, m_diff = finalize_region(comment_meta, comment_scores, LEGACY_TEMPERATURES["comment"])
    s_t, s_s, s_ok, s_r, s_diff = finalize_region(
        string_meta, string_scores, LEGACY_TEMPERATURES["string"], np.zeros(len(string_meta))
    )

    # Use model_nll optimum for code/comment/string (avoids distorting model_confidence via RULE_SEGMENT_HINT),
    # and compare both model_nll and post_nll for outer (where both agree near ~0.79-0.82).
    reports = {
        "outer": fit_region_calibration("outer", outer_scores, o_t, o_s, o_ok, o_r, LEGACY_TEMPERATURES["outer"], optimize_post=True),
        "code": fit_region_calibration("code", code_scores, c_t, c_s, c_ok, c_r, LEGACY_TEMPERATURES["code"], optimize_post=False),
        "comment": fit_region_calibration("comment", comment_scores, m_t, m_s, m_ok, m_r, LEGACY_TEMPERATURES["comment"], optimize_post=False),
        "string": fit_region_calibration("string", string_scores, s_t, s_s, s_ok, s_r, LEGACY_TEMPERATURES["string"], optimize_post=False),
    }
    return {
        "parity_max_diff": {
            "outer": o_diff,
            "code": c_diff,
            "comment": m_diff,
            "string": s_diff,
        },
        "regions": reports,
        "recommended": {
            "TEMPERATURE_OUTER": round(reports["outer"]["recommended_temperature"], 2),
            "TEMPERATURE_CODE": round(reports["code"]["recommended_temperature"], 2),
            "TEMPERATURE_COMMENT": round(reports["comment"]["recommended_temperature"], 2),
            "TEMPERATURE_STRING": round(reports["string"]["recommended_temperature"], 2),
        },
    }


def _to_1024_csr(feat_rows: list[dict[int, float]]) -> csr_matrix:
    rows, cols, vals = [], [], []
    for r, feats in enumerate(feat_rows):
        acc: dict[int, float] = {}
        for b, v in feats.items():
            pb = b & (PAIRWISE_BUCKETS - 1)
            acc[pb] = acc.get(pb, 0.0) + v
        nsq = sum(x * x for x in acc.values())
        if nsq > 0.0:
            inv = 1.0 / math.sqrt(nsq)
            for pb, x in acc.items():
                rows.append(r)
                cols.append(pb)
                vals.append(x * inv)
    return csr_matrix((vals, (rows, cols)), shape=(len(feat_rows), PAIRWISE_BUCKETS), dtype=np.float64)


def _fit_residual_head(X: csr_matrix, y01: np.ndarray, offset: np.ndarray, c_val: float = 1.0) -> tuple[np.ndarray, float]:
    sign = np.where(y01 == 1, 1.0, -1.0)
    dim = X.shape[1]
    reg = 1.0 / c_val

    def loss_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:dim]
        b = params[dim]
        z = offset + X.dot(w) + b
        yz = sign * z
        loss = np.sum(np.logaddexp(0.0, -yz)) + 0.5 * reg * float(np.dot(w, w))
        sig = 1.0 / (1.0 + np.exp(np.clip(yz, -50.0, 50.0)))
        gz = -sign * sig
        gw = np.asarray(X.T.dot(gz)).ravel() + reg * w
        gb = float(np.sum(gz))
        return float(loss), np.append(gw, gb)

    res = minimize(loss_grad, np.zeros(dim + 1), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    return res.x[:dim], float(res.x[dim])


def _top2_pair_mask(logits: np.ndarray, i1: int, i2: int) -> np.ndarray:
    top2 = np.argsort(logits, axis=1)[:, -2:]
    return ((top2[:, 0] == i1) & (top2[:, 1] == i2)) | ((top2[:, 0] == i2) & (top2[:, 1] == i1))


def _nll_from_logits(logits: np.ndarray, y: np.ndarray) -> float:
    ex = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = ex / np.sum(ex, axis=1, keepdims=True)
    return float(-np.mean(np.log(np.maximum(1e-12, probs[np.arange(len(y)), y]))))


def run_pairwise_eval(train_dir: Path, val_dir: Path, model_path: Path, jobs: int) -> dict:
    """Evaluate 1,024-bucket pairwise linear delta heads on 5-fold OOF CV and val."""
    biases, scales, weights = load_ftx3_model(model_path)
    train_docs = train.load_corpus("", "", False, [str(train_dir)])
    train_hashes = {hashlib.sha256(data).digest() for _, _, data in train_docs}
    raw_val = train.load_corpus("", "", False, [str(val_dir)])
    val_docs = [item for item in raw_val if hashlib.sha256(item[2]).digest() not in train_hashes]

    with ProcessPoolExecutor(max_workers=jobs) as ex:
        tr_feats = list(ex.map(train.extract_features, [d[2] for d in train_docs], chunksize=256))
        val_feats = list(ex.map(train.extract_features, [d[2] for d in val_docs], chunksize=128))

    tr_labels = np.array([d[0] for d in train_docs], dtype=np.int64)
    val_labels = np.array([d[0] for d in val_docs], dtype=np.int64)
    val_65k = train.build_matrix(val_feats, train.BUCKETS)
    val_1k = _to_1024_csr(val_feats)
    val_logits = (val_65k @ weights.T) * scales + biases
    val_preds = np.argmax(val_logits, axis=1)
    base_val_correct = int(np.sum(val_preds == val_labels))
    base_val_nll = _nll_from_logits(val_logits, val_labels)

    pair_results = []
    for name1, name2 in DEFAULT_PAIRWISE_CANDIDATES:
        i1, i2 = LABEL_INDEX[name1], LABEL_INDEX[name2]
        idx_tr = np.where((tr_labels == i1) | (tr_labels == i2))[0]
        y_pair = (tr_labels[idx_tr] == i1).astype(np.int64)
        pair_feats = [tr_feats[i] for i in idx_tr]
        X65 = train.build_matrix(pair_feats, train.BUCKETS)
        X1k = _to_1024_csr(pair_feats)

        skf = StratifiedKFold(5, shuffle=True, random_state=1)
        oof_65k = np.zeros(len(idx_tr), dtype=np.float64)
        oof_std_1k = np.zeros(len(idx_tr), dtype=np.float64)
        for tr_f, te_f in skf.split(np.zeros((len(y_pair), 1)), y_pair):
            m65 = train.make_logistic_regression(4.0, max_iter=300)
            m65.fit(X65[tr_f], y_pair[tr_f])
            oof_65k[te_f] = m65.decision_function(X65[te_f])
            m1k = train.make_logistic_regression(1.0, max_iter=300)
            m1k.fit(X1k[tr_f], y_pair[tr_f])
            oof_std_1k[te_f] = m1k.decision_function(X1k[te_f])

        oof_res_1k = np.zeros(len(idx_tr), dtype=np.float64)
        for tr_f, te_f in skf.split(np.zeros((len(y_pair), 1)), y_pair):
            wr, br = _fit_residual_head(X1k[tr_f], y_pair[tr_f], oof_65k[tr_f], c_val=1.0)
            oof_res_1k[te_f] = X1k[te_f].dot(wr) + br

        err_65k = int(np.sum((oof_65k >= 0) != y_pair))
        err_std = int(np.sum(((oof_65k + 0.25 * oof_std_1k) >= 0) != y_pair))
        err_res = int(np.sum(((oof_65k + oof_res_1k) >= 0) != y_pair))

        m1k_full = train.make_logistic_regression(1.0, max_iter=300)
        m1k_full.fit(X1k, y_pair)
        val_std = m1k_full.decision_function(val_1k)

        tr_margin_bin = (
            ((X65 @ weights[i1]) * scales[i1] + biases[i1])
            - ((X65 @ weights[i2]) * scales[i2] + biases[i2])
        )
        wr_full, br_full = _fit_residual_head(X1k, y_pair, tr_margin_bin, c_val=1.0)
        val_res = val_1k.dot(wr_full) + br_full

        gate = _top2_pair_mask(val_logits, i1, i2)
        l_std = val_logits.copy()
        l_std[gate, i1] += 0.25 * val_std[gate]
        l_std[gate, i2] -= 0.25 * val_std[gate]
        l_res = val_logits.copy()
        l_res[gate, i1] += val_res[gate]
        l_res[gate, i2] -= val_res[gate]

        pair_results.append({
            "pair": f"{name1}/{name2}",
            "n_train": int(len(idx_tr)),
            "oof_err_65k": err_65k,
            "oof_err_65k_plus_std_1k": err_std,
            "oof_err_65k_plus_res_1k": err_res,
            "val_gate_n": int(np.sum(gate)),
            "val_delta_correct_std": int(np.sum(np.argmax(l_std, axis=1) == val_labels)) - base_val_correct,
            "val_delta_nll_std": _nll_from_logits(l_std, val_labels) - base_val_nll,
            "val_delta_correct_res": int(np.sum(np.argmax(l_res, axis=1) == val_labels)) - base_val_correct,
            "val_delta_nll_res": _nll_from_logits(l_res, val_labels) - base_val_nll,
        })

    return {
        "val_n": int(len(val_labels)),
        "base_val_correct": base_val_correct,
        "base_val_nll": base_val_nll,
        "pairs": pair_results,
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Refit FTX3 per-region temperatures and evaluate pairwise heads.")
    parser.add_argument("--val", default=str(repo_root / ".fintax-data" / "val"))
    parser.add_argument("--train", default=str(repo_root / ".fintax-data" / "train"))
    parser.add_argument("--bin", default=str(repo_root / "target" / "blood" / "fintax"))
    parser.add_argument("--model", default=str(repo_root / "model.bin"))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--pairwise", action="store_true", help="Also run 1,024-bucket pairwise tie-breaker CV/val eval")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    val_dir = Path(args.val)
    train_dir = Path(args.train)
    refuse_blind_path(val_dir)
    refuse_blind_path(train_dir)

    cal_summary = run_calibration_fit(val_dir, args.bin, Path(args.model), max(1, args.jobs))
    print("Blood parity max_diff:", cal_summary["parity_max_diff"])
    for kind in ("outer", "code", "comment", "string"):
        reg = cal_summary["regions"][kind]
        leg = reg["legacy"]
        opt_m = reg["opt_model_nll"]
        opt_p = reg["opt_post_nll"]
        print(
            f"[{kind:7s}] n={reg['n']:4d} acc={reg['accuracy']:.4f} | "
            f"legacy T={leg['temperature']:.2f} (post_nll={leg['post_nll']:.4f}, ece={leg['post_ece']:.4f}, model_nll={leg['model_nll']:.4f}) | "
            f"opt_model T={opt_m['temperature']:.4f} (post_nll={opt_m['post_nll']:.4f}, ece={opt_m['post_ece']:.4f}, model_nll={opt_m['model_nll']:.4f}) | "
            f"opt_post T={opt_p['temperature']:.4f} (post_nll={opt_p['post_nll']:.4f}, ece={opt_p['post_ece']:.4f})"
        )
    print("\nRecommended src/confidence.blood constants:")
    for const_name, value in cal_summary["recommended"].items():
        print(f"  pub const {const_name}: f32 = {value:.2f}")

    output = {"calibration": cal_summary}
    if args.pairwise:
        pw_summary = run_pairwise_eval(train_dir, val_dir, Path(args.model), max(1, args.jobs))
        output["pairwise"] = pw_summary
        print(
            f"\nPairwise 1,024-bucket eval (base FTX3 val={pw_summary['base_val_correct']}/{pw_summary['val_n']}, "
            f"nll={pw_summary['base_val_nll']:.5f}):"
        )
        for p in pw_summary["pairs"]:
            print(
                f"  {p['pair']:16s} n_tr={p['n_train']:4d} "
                f"OOF_err[65k={p['oof_err_65k']:3d}, +std1k={p['oof_err_65k_plus_std_1k']:3d}, +res1k={p['oof_err_65k_plus_res_1k']:3d}] | "
                f"VAL[gate={p['val_gate_n']:3d}: dAcc_std={p['val_delta_correct_std']:+d}, dNLL_std={p['val_delta_nll_std']:+.5f}, "
                f"dAcc_res={p['val_delta_correct_res']:+d}, dNLL_res={p['val_delta_nll_res']:+.5f}]"
            )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
