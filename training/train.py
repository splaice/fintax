#!/usr/bin/env python3
"""Phase 2 fintax trainer: 65,536-bucket partitioned features, crop augmentation, and FTX3 int8 export."""

import argparse
import gc
import hashlib
import inspect
import json
import math
import random
import struct
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

LABELS = [
    "plain", "rust", "python", "javascript", "go", "c", "java", "csharp",
    "swift", "kotlin", "ruby", "php", "lua", "sql", "yaml", "toml",
    "markdown", "shell", "json", "html", "css", "ini", "make", "docker", "diff",
]
LABEL_INDEX = {name: i for i, name in enumerate(LABELS)}
BUCKETS = 65536
STRUCT_BUCKETS = 16384
LEX_BUCKETS = 49152
MAX_SAMPLE = 8192
ASCII_WS = b" \t\r\n\x0b\x0c"

TAG_LINE_START = 94   # '^'
TAG_LINE_BIGRAM = 76  # 'L'
TAG_LINE_END = 69     # 'E'
TAG_LINE_SHAPE = 82   # 'R'
TAG_LINE_LENGTH = 83  # 'S'
TAG_TRIGRAM = 84      # 'T' (syntactic-skeleton trigrams)
TAG_INDENT = 73       # 'I'
TAG_CASE_SHAPE = 67   # 'C'
TAG_UNIGRAM = 117     # 'u'
TAG_BIGRAM = 98       # 'b'

STRUCT_TAGS = {
    TAG_LINE_START,
    TAG_LINE_BIGRAM,
    TAG_LINE_END,
    TAG_LINE_SHAPE,
    TAG_LINE_LENGTH,
    TAG_TRIGRAM,
    TAG_INDENT,
    TAG_CASE_SHAPE,
}

OPS_4 = (b"<!--",)
OPS_3 = frozenset((b"===", b"!==", b"...", b"..=", b"#![", b"-->"))
OPS_2 = frozenset((
    b"::", b"->", b"=>", b":=", b"==", b"!=", b"<=", b">=",
    b"&&", b"||", b"?.", b"??", b"<<", b">>", b"+=", b"-=",
    b"<?", b"?>", b"#[", b"//", b"/*", b"*/", b"--", b"|>",
))
INTERP_SIGILS = frozenset((b"${", b"#{", b"%{", b"{}"))

CLASS_WEIGHT_EXP = 0.65
CLASS_WEIGHT_MIN = 0.25
CLASS_WEIGHT_MAX = 120.0
HARD_MARGIN_THRESHOLD = 0.25
HARD_UPWEIGHT = 2.0
HARD_WEIGHT_CAP = 120.0
DEFAULT_C_GRID = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]

KEYWORDS_FILE = Path(__file__).resolve().parent / "skeleton_keywords.txt"
SKELETON_KEYWORDS_LIST = [
    line.strip()
    for line in KEYWORDS_FILE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
SKELETON_KEYWORDS = frozenset(kw.encode("ascii") for kw in SKELETON_KEYWORDS_LIST)

PYGMENTS_ALIASES = {
    "rust": ["rust"],
    "python": ["python"],
    "javascript": ["js", "jsx", "ts", "tsx"],
    "go": ["go"],
    "c": ["c", "cpp", "cuda", "arduino"],
    "java": ["java"],
    "csharp": ["csharp"],
    "swift": ["swift"],
    "kotlin": ["kotlin"],
    "ruby": ["rb"],
    "php": ["php"],
    "lua": ["lua", "luau"],
    "sql": ["psql", "postgresql", "tsql"],
    "yaml": ["yaml", "yaml+jinja"],
    "toml": ["toml"],
    "markdown": ["markdown", "md"],
    "shell": ["bash", "fish", "tcsh"],
    "json": ["json", "jsonld"],
    "html": ["html", "xml", "xslt", "vue", "rhtml"],
    "css": ["css"],
    "ini": ["ini", "properties", "unixconfig", "pkgconfig", "ldaprc", "pacmanconf"],
    "make": ["make"],
    "docker": ["docker"],
    "diff": [],
}


def fnv1a_32(tag: int, payload: bytes) -> int:
    h = 2166136261
    h ^= tag
    h = (h * 16777619) & 0xFFFFFFFF
    for byte in payload:
        h ^= byte
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def fmix32(h: int) -> int:
    h &= 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def add_signed_feature(raw_counts: dict[int, int], tag: int, payload: bytes) -> None:
    h = fmix32(fnv1a_32(tag, payload))
    sign = 1 if (h >> 31) == 0 else -1
    if tag in STRUCT_TAGS:
        bucket = h & 0x3FFF
    else:
        bucket = STRUCT_BUCKETS + (h % LEX_BUCKETS)
    raw_counts[bucket] = raw_counts.get(bucket, 0) + sign


def is_ascii_alpha(b: int) -> bool:
    return (65 <= b <= 90) or (97 <= b <= 122)


def is_ascii_digit(b: int) -> bool:
    return 48 <= b <= 57


def is_ascii_alnum(b: int) -> bool:
    return is_ascii_alpha(b) or is_ascii_digit(b)


def classify_ident(raw: bytes) -> tuple[bytes, bytes, bool, bool]:
    """Return (skeleton_shape, style_tag_or_empty, emit_word_all_caps, emit_word_pascal)."""
    has_upper = False
    has_lower = False
    has_underscore = False
    upper_count = 0
    all_upper_or_us = True
    for b in raw:
        if 65 <= b <= 90:
            has_upper = True
            upper_count += 1
        elif 97 <= b <= 122:
            has_lower = True
            all_upper_or_us = False
        elif b == 95:
            has_underscore = True
        else:
            all_upper_or_us = False

    if len(raw) >= 2 and all_upper_or_us and upper_count >= 2:
        return b"$u", b"$sty_upper", True, False
    if 65 <= raw[0] <= 90 and has_lower and not has_underscore:
        return b"$p", b"$sty_pascal", False, True
    if 97 <= raw[0] <= 122 and has_upper and not has_underscore:
        return b"$c", b"$sty_camel", False, False
    if has_underscore and has_lower and not has_upper and raw[0] != 95 and raw[-1] != 95:
        return b"$s", b"$sty_snake", False, False
    return b"$l", b"", False, False


def finalize_line(raw_counts: dict[int, int], first: bytes | None, last: bytes | None, count: int) -> None:
    if last is None:
        return
    add_signed_feature(raw_counts, TAG_LINE_END, last)
    if first is not None:
        add_signed_feature(raw_counts, TAG_LINE_SHAPE, first + b"\xff" + last)
    if count <= 1:
        length_bucket = 1
    elif count == 2:
        length_bucket = 2
    elif count == 3:
        length_bucket = 3
    elif count <= 6:
        length_bucket = 4
    elif count <= 10:
        length_bucket = 5
    else:
        length_bucket = 6
    add_signed_feature(raw_counts, TAG_LINE_LENGTH, bytes([length_bucket]))


def extract_features_with_norm(data: bytes) -> tuple[dict[int, float], float]:
    sample = data[:MAX_SAMPLE]
    raw_counts: dict[int, int] = {}

    previous: bytes | None = None
    previous_skel: bytes | None = None
    previous_two_skel: bytes | None = None

    prev_nonblank_indent = 0
    prev_nonblank_ended_colon = False

    pos = 0
    sample_len = len(sample)
    while pos < sample_len:
        nl = sample.find(b"\n", pos)
        line = sample[pos : nl if nl != -1 else sample_len]
        pos = nl + 1 if nl != -1 else sample_len
        line_len = len(line)

        # Compute leading indentation; emit I tags only if the line yields >= 1 token.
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

        line_first: bytes | None = None
        line_last: bytes | None = None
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
                add_signed_feature(raw_counts, TAG_LINE_START, lex)
            else:
                line_count += 1
                line_last = lex
                if line_count == 2 and line_first is not None:
                    add_signed_feature(raw_counts, TAG_LINE_BIGRAM, line_first + b"\xff" + lex)
            add_signed_feature(raw_counts, TAG_UNIGRAM, lex)
            if previous is not None:
                add_signed_feature(raw_counts, TAG_BIGRAM, previous + b"\xff" + lex)
            if previous_two_skel is not None and previous_skel is not None:
                add_signed_feature(
                    raw_counts,
                    TAG_TRIGRAM,
                    previous_two_skel + b"\xff" + previous_skel + b"\xff" + skel,
                )
            previous_two_skel = previous_skel
            previous_skel = skel
            previous = lex

        while index < line_len:
            b = line[index]
            if in_string != 0:
                if b == 92:  # '\\'
                    index += 2 if index + 1 < line_len else 1
                    continue
                if b == in_string:
                    in_string = 0
                    index += 1
                    continue
                if index + 1 < line_len:
                    sigil = line[index : index + 2]
                    if sigil in INTERP_SIGILS:
                        emit_token(sigil, sigil)
                        index += 2
                        continue
                index += 1
                continue

            if b in (32, 9, 13) or b >= 128:
                index += 1
                continue
            if b == 34:  # '"'
                in_string = 34
                emit_token(b"$str", b"$str")
                index += 1
                continue
            if b == 39:  # '\''
                prev_ident = index > 0 and (is_ascii_alnum(line[index - 1]) or line[index - 1] == 95)
                if not prev_ident:
                    in_string = 39
                    emit_token(b"$str", b"$str")
                else:
                    emit_token(b"'", b"'")
                index += 1
                continue
            if is_ascii_alpha(b) or b == 95:
                end = index + 1
                while end < line_len and (is_ascii_alnum(line[end]) or line[end] == 95):
                    end += 1
                raw = line[index:end]
                lex = raw.lower()
                shape, style_tag, is_caps, is_pascal = classify_ident(raw)
                if is_caps or is_pascal:
                    add_signed_feature(raw_counts, TAG_CASE_SHAPE, raw)
                if style_tag:
                    add_signed_feature(raw_counts, TAG_CASE_SHAPE, style_tag)
                skel = lex if lex in SKELETON_KEYWORDS else shape
                emit_token(lex, skel)
                index = end
                continue
            if is_ascii_digit(b):
                end = index + 1
                while end < line_len and (is_ascii_alnum(line[end]) or line[end] in (46, 95)):
                    end += 1
                emit_token(b"0", b"0")
                index = end
                continue
            if index + 4 <= line_len and line[index : index + 4] in OPS_4:
                op = line[index : index + 4]
                emit_token(op, op)
                index += 4
                continue
            if index + 3 <= line_len and line[index : index + 3] in OPS_3:
                op = line[index : index + 3]
                emit_token(op, op)
                index += 3
                continue
            if index + 2 <= line_len and line[index : index + 2] in OPS_2:
                op = line[index : index + 2]
                emit_token(op, op)
                index += 2
                continue
            op = line[index : index + 1]
            emit_token(op, op)
            index += 1

        if line_count > 0 and indent_tag:
            add_signed_feature(raw_counts, TAG_INDENT, indent_tag)
            if prev_nonblank_ended_colon and indent_cols > prev_nonblank_indent:
                add_signed_feature(raw_counts, TAG_INDENT, b"colon_indent")
            prev_nonblank_indent = indent_cols
            prev_nonblank_ended_colon = (line[trim_end - 1] == 58)  # ':'

        finalize_line(raw_counts, line_first, line_last, line_count)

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
        return {}, 0.0
    l2_norm = math.sqrt(norm_sq)
    normed = {bucket: val / l2_norm for bucket, val in vals.items()}
    return normed, l2_norm


def extract_features(data: bytes) -> dict[int, float]:
    normed, _ = extract_features_with_norm(data)
    return normed


def make_deterministic_crop(data: bytes) -> bytes | None:
    if len(data) < 512:
        return None
    lines = data.splitlines(keepends=True)
    if len(lines) < 12:
        return None
    seed = int.from_bytes(hashlib.sha256(data).digest()[:8], "little")
    rng = random.Random(seed)
    k = rng.randint(5, min(12, len(lines) - 2))
    start = rng.randint(2, len(lines) - k)
    crop = b"".join(lines[start : start + k])
    if not crop.strip(ASCII_WS):
        return None
    return crop[:MAX_SAMPLE]


def read_sample(path: Path) -> bytes | None:
    try:
        with open(path, "rb") as handle:
            data = handle.read(MAX_SAMPLE)
    except OSError:
        return None
    if not data or b"\x00" in data:
        return None
    if not data.strip(ASCII_WS):
        return None
    return data


def read_snippet(path: Path) -> bytes | None:
    data = read_sample(path)
    if data is None:
        return None
    start = data.find(b"---input---")
    if start == -1:
        return None
    start += len(b"---input---")
    end = data.find(b"---tokens---", start)
    if end == -1:
        end = len(data)
    body = data[start:end].strip(b"\r\n")
    if not body or not body.strip(ASCII_WS):
        return None
    return body[:MAX_SAMPLE]


def load_corpus(pygments_root: str, curated_root: str, use_snippets: bool, extras: list[str]) -> list[tuple[int, str, bytes]]:
    docs = []
    seen_hashes = set()
    dedup_skipped = 0

    def add_doc(label_index: int, source: str, data: bytes) -> None:
        nonlocal dedup_skipped
        digest = hashlib.sha256(data).digest()
        if digest in seen_hashes:
            dedup_skipped += 1
            return
        seen_hashes.add(digest)
        docs.append((label_index, source, data))

    if pygments_root:
        examples = Path(pygments_root) / "tests" / "examplefiles"
        for label, aliases in PYGMENTS_ALIASES.items():
            for alias in aliases:
                folder = examples / alias
                if folder.is_dir():
                    for path in sorted(folder.rglob("*")):
                        if not path.is_file() or path.name.endswith(".output"):
                            continue
                        data = read_sample(path)
                        if data is not None:
                            add_doc(LABEL_INDEX[label], f"pyg:{alias}/{path.name}", data)
                if use_snippets:
                    snippets = Path(pygments_root) / "tests" / "snippets" / alias
                    if snippets.is_dir():
                        for path in sorted(snippets.rglob("*")):
                            if not path.is_file():
                                continue
                            data = read_snippet(path)
                            if data is not None:
                                add_doc(LABEL_INDEX[label], f"snp:{alias}/{path.name}", data)
    if curated_root:
        root = Path(curated_root)
        for label in LABELS:
            folder = root / label
            if not folder.is_dir():
                continue
            for path in sorted(folder.rglob("*")):
                if not path.is_file():
                    continue
                data = read_sample(path)
                if data is not None:
                    add_doc(LABEL_INDEX[label], f"cur:{label}/{path.name}", data)
    for extra in extras:
        root = Path(extra)
        for label in LABELS:
            folder = root / label
            if not folder.is_dir():
                continue
            for path in sorted(folder.rglob("*")):
                if not path.is_file():
                    continue
                data = read_sample(path)
                if data is not None:
                    add_doc(LABEL_INDEX[label], f"ext:{label}/{path.name}", data)
    if dedup_skipped:
        print(f"dedup: skipped {dedup_skipped} duplicate docs (sha256)")
    return docs


def build_matrix(feature_rows: list[dict[int, float]], buckets: int) -> csr_matrix:
    rows = []
    cols = []
    values = []
    for row_index, features in enumerate(feature_rows):
        for bucket, val in features.items():
            rows.append(row_index)
            cols.append(bucket % buckets)
            values.append(float(val))
    return csr_matrix((values, (rows, cols)), shape=(len(feature_rows), buckets), dtype=np.float64)


def augment_training_set(
    docs_subset: list[tuple[int, str, bytes]],
    features_subset: list[dict[int, float]],
    buckets: int,
) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    aug_features = list(features_subset)
    aug_labels = [label for label, _, _ in docs_subset]
    aug_mult = [1.0] * len(docs_subset)
    for (label, _, data) in docs_subset:
        crop = make_deterministic_crop(data)
        if crop is None:
            continue
        crop_feats = extract_features(crop)
        if not crop_feats:
            continue
        aug_features.append(crop_feats)
        aug_labels.append(label)
        aug_mult.append(0.5)
    return (
        build_matrix(aug_features, buckets),
        np.array(aug_labels, dtype=np.int64),
        np.array(aug_mult, dtype=np.float64),
    )


def compute_class_weights(labels: np.ndarray, sample_mult: np.ndarray | None = None) -> dict[int, float]:
    # Compute class weights from un-cropped (mult == 1.0) counts if multipliers are provided.
    counts: Counter = Counter()
    if sample_mult is None:
        for label in labels:
            counts[int(label)] += 1
    else:
        for label, mult in zip(labels, sample_mult):
            if mult >= 0.75:
                counts[int(label)] += 1
    non_empty = [count for count in counts.values() if count > 0]
    if not non_empty:
        return {}
    n_median = float(np.median(non_empty))
    weights = {}
    for cls, count in counts.items():
        raw = (n_median / float(count)) ** CLASS_WEIGHT_EXP
        weights[cls] = float(np.clip(raw, CLASS_WEIGHT_MIN, CLASS_WEIGHT_MAX))
    return weights


def make_logistic_regression(c_value: float, max_iter: int = 250, tol: float = 1e-3) -> LogisticRegression:
    params = inspect.signature(LogisticRegression.__init__).parameters
    kwargs = {
        "solver": "lbfgs",
        "max_iter": max_iter,
        "tol": tol,
        "random_state": 1,
    }
    if "alpha" in params:
        kwargs["alpha"] = 1.0 / float(c_value)
    else:
        kwargs["C"] = float(c_value)
    return LogisticRegression(**kwargs)


def hard_negative_weights(model, matrix, labels, base_weights):
    probs = model.predict_proba(matrix)
    preds = model.classes_[np.argmax(probs, axis=1)]
    if probs.shape[1] >= 2:
        top2 = np.partition(probs, -2, axis=1)[:, -2:]
        margins = top2[:, 1] - top2[:, 0]
    else:
        margins = np.ones(len(labels), dtype=np.float64)
    hard_mask = (preds != labels) | (margins < HARD_MARGIN_THRESHOLD)
    weights = base_weights.copy()
    weights[hard_mask] = np.minimum(weights[hard_mask] * HARD_UPWEIGHT, HARD_WEIGHT_CAP)
    return weights, hard_mask, preds


def fit_model(matrix, labels, sample_mult=None, c_value=1.0, return_stats=False, max_iter=250, tol=1e-3):
    class_weights = compute_class_weights(labels, sample_mult)
    if sample_mult is None:
        base_weights = np.array(
            [class_weights[int(label)] for label in labels],
            dtype=np.float64,
        )
    else:
        base_weights = np.array(
            [class_weights[int(label)] * float(mult) for label, mult in zip(labels, sample_mult)],
            dtype=np.float64,
        )
    pass1 = make_logistic_regression(c_value, max_iter=max_iter, tol=tol)
    pass1.fit(matrix, labels, sample_weight=base_weights)
    pass2_weights, hard_mask, pass1_preds = hard_negative_weights(
        pass1, matrix, labels, base_weights
    )
    pass1_iters = [int(n) for n in np.atleast_1d(pass1.n_iter_)]
    del pass1
    gc.collect()
    pass2 = make_logistic_regression(c_value, max_iter=max_iter, tol=tol)
    pass2.fit(matrix, labels, sample_weight=pass2_weights)
    if not return_stats:
        return pass2
    pass2_probs = pass2.predict_proba(matrix)
    pass2_preds = pass2.classes_[np.argmax(pass2_probs, axis=1)]
    stats = {
        "pass1_acc": float(np.mean(pass1_preds == labels)),
        "pass2_acc": float(np.mean(pass2_preds == labels)),
        "hard_count": int(np.sum(hard_mask)),
        "total": int(len(labels)),
        "pass1_iters": pass1_iters,
        "pass2_iters": [int(n) for n in np.atleast_1d(pass2.n_iter_)],
        "class_weights": class_weights,
    }
    return pass2, stats


def eval_predictions(model, matrix, labels):
    probs = model.predict_proba(matrix)
    preds = model.classes_[np.argmax(probs, axis=1)]
    acc = float(np.mean(preds == labels))
    class_to_col = {int(cls): idx for idx, cls in enumerate(model.classes_)}
    nll_sum = 0.0
    for row_idx, truth in enumerate(labels):
        col = class_to_col.get(int(truth))
        prob = float(probs[row_idx, col]) if col is not None else 0.0
        nll_sum -= math.log(max(1e-12, prob))
    nll = nll_sum / len(labels) if len(labels) else 0.0
    return acc, nll, preds


def resolve_val_dir(val_arg: str, extras: list[str]) -> Path | None:
    if val_arg in ("none", ""):
        return None
    if val_arg != "auto":
        path = Path(val_arg)
        if path.name == "blind":
            raise SystemExit("refusing to tune hyperparameters on blind set")
        return path if path.is_dir() else None
    for extra in extras:
        extra_path = Path(extra)
        if extra_path.name == "train":
            candidate = extra_path.parent / "val"
            if candidate.is_dir():
                return candidate
    return None


def tune_c(docs, features, c_grid, val_dir, buckets):
    if len(c_grid) == 1:
        return c_grid[0]
    labels = np.array([label for label, _, _ in docs], dtype=np.int64)
    if val_dir is not None:
        train_hashes = {hashlib.sha256(data).digest() for _, _, data in docs}
        raw_val_docs = load_corpus("", "", False, [str(val_dir)])
        val_docs = [
            item for item in raw_val_docs
            if hashlib.sha256(item[2]).digest() not in train_hashes
        ]
        if val_docs:
            val_features = [extract_features(data) for _, _, data in val_docs]
            val_matrix = build_matrix(val_features, buckets)
            val_labels = np.array([label for label, _, _ in val_docs], dtype=np.int64)
            train_matrix, train_labels, train_mult = augment_training_set(docs, features, buckets)
            val_source = f"val dir ({val_dir}, {len(val_docs)} docs, train+crops={len(train_labels)})"
        else:
            val_dir = None
    if val_dir is None:
        counts = Counter(int(label) for label in labels)
        eligible = np.array([counts[int(label)] >= 2 for label in labels])
        rare = ~eligible
        eligible_idx = np.where(eligible)[0]
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=1)
        rel_train, rel_val = next(splitter.split(np.zeros((len(eligible_idx), 1)), labels[eligible_idx]))
        train_idx = np.concatenate([np.where(rare)[0], eligible_idx[rel_train]])
        val_idx = eligible_idx[rel_val]
        train_docs_sub = [docs[i] for i in train_idx]
        train_feats_sub = [features[i] for i in train_idx]
        train_matrix, train_labels, train_mult = augment_training_set(train_docs_sub, train_feats_sub, buckets)
        val_matrix = build_matrix([features[i] for i in val_idx], buckets)
        val_labels = labels[val_idx]
        val_source = f"internal stratified split ({len(val_idx)} docs, train+crops={len(train_labels)})"

    print(f"tuning C over {c_grid} on {val_source}:", flush=True)
    best_c = c_grid[0]
    best_key = None
    for c_val in c_grid:
        model, stats = fit_model(
            train_matrix, train_labels, sample_mult=train_mult, c_value=c_val, return_stats=True
        )
        val_acc, val_nll, _ = eval_predictions(model, val_matrix, val_labels)
        print(
            f"  C={c_val:<5g} val_acc={val_acc:.4f} val_nll={val_nll:.4f} "
            f"train_p1={stats['pass1_acc']:.4f} train_p2={stats['pass2_acc']:.4f} "
            f"hard={stats['hard_count']}/{stats['total']} "
            f"iters={stats['pass1_iters']}->{stats['pass2_iters']}",
            flush=True,
        )
        del model
        gc.collect()
        key = (round(val_acc, 6), -val_nll)
        if best_key is None or key > best_key:
            best_key = key
            best_c = c_val
    print(f"selected C={best_c}", flush=True)
    return best_c


def evaluate_cv(docs, features, buckets, folds=5, c_value=1.0):
    labels = np.array([label for label, _, _ in docs], dtype=np.int64)
    counts = Counter(labels)
    keep_idx = [i for i, label in enumerate(labels) if counts[label] >= folds]
    kept_docs = [docs[i] for i in keep_idx]
    kept_features = [features[i] for i in keep_idx]
    kept_labels = labels[keep_idx]
    splitter = StratifiedKFold(folds, shuffle=True, random_state=1)
    correct = 0
    total = 0
    confusion = {}
    for fold_idx, (train_idx, test_idx) in enumerate(
        splitter.split(np.zeros((len(kept_labels), 1)), kept_labels), start=1
    ):
        tr_docs = [kept_docs[i] for i in train_idx]
        tr_feats = [kept_features[i] for i in train_idx]
        tr_matrix, tr_labels, tr_mult = augment_training_set(tr_docs, tr_feats, buckets)
        te_matrix = build_matrix([kept_features[i] for i in test_idx], buckets)
        model = fit_model(tr_matrix, tr_labels, sample_mult=tr_mult, c_value=c_value)
        predictions = model.predict(te_matrix)
        truth = kept_labels[test_idx]
        fold_correct = int(np.sum(predictions == truth))
        print(f"  fold {fold_idx}/{folds}: {fold_correct}/{len(truth)} = {fold_correct / len(truth):.4f}", flush=True)
        for want, got in zip(truth, predictions):
            total += 1
            if want == got:
                correct += 1
            else:
                key = (LABELS[want], LABELS[got])
                confusion[key] = confusion.get(key, 0) + 1
        del model, tr_matrix, te_matrix
        gc.collect()
    print(f"cv (C={c_value}): {correct}/{total} = {correct / total:.3f}" if total else "cv: no samples", flush=True)
    for (truth, predicted), count in sorted(confusion.items(), key=lambda item: -item[1])[:15]:
        print(f"  {truth:10s} -> {predicted:10s}  {count}")


def quantize_ftx3(model):
    coef = model.coef_.astype(np.float64)
    intercept = model.intercept_.astype(np.float64)
    num_classes = coef.shape[0]
    biases_f32 = intercept.astype(np.float32)
    scales_f32 = np.zeros(num_classes, dtype=np.float32)
    weights_i8 = np.zeros_like(coef, dtype=np.int8)
    max_abs_all = float(np.max(np.abs(coef)))
    for c in range(num_classes):
        max_abs_c = max(float(np.max(np.abs(coef[c]))), 1e-9)
        scale_c = np.float32(max_abs_c / 127.0)
        if float(scale_c) <= 0.0:
            scale_c = np.float32(1e-9)
        scales_f32[c] = scale_c
        q = np.rint(coef[c] / float(scale_c)).astype(np.int32)
        weights_i8[c] = np.clip(q, -127, 127).astype(np.int8)
    return weights_i8, biases_f32, scales_f32, max_abs_all


def write_model_ftx3(path: Path, weights_i8: np.ndarray, biases_f32: np.ndarray, scales_f32: np.ndarray) -> str:
    out = bytearray()
    out.extend(struct.pack("<4sIII", b"FTX3", BUCKETS, len(LABELS), 0))
    out.extend(struct.pack(f"<{len(LABELS)}f", *[float(v) for v in biases_f32]))
    out.extend(struct.pack(f"<{len(LABELS)}f", *[float(v) for v in scales_f32]))
    out.extend(weights_i8.astype(np.int8).tobytes(order="C"))
    out_bytes = bytes(out)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(out_bytes)
    digest = hashlib.sha256(out_bytes).hexdigest()
    print(
        f"model: {path} ({len(out_bytes)} bytes, FTX3, {BUCKETS} buckets, {len(LABELS)} classes, "
        f"sha256={digest})"
    )
    return digest


def build_parity_samples() -> list[dict]:
    return [
        {
            "id": "typescript",
            "expected_label": "javascript",
            "content": (
                "export interface UserProfile {\n"
                "  readonly id: string;\n"
                "  displayName: string;\n"
                "  roles: readonly string[];\n"
                "}\n\n"
                "export const getProfile = async (id: string): Promise<UserProfile | null> => {\n"
                "  const url = `/api/users/${id}`;\n"
                "  return id !== \"\" ? { id, displayName: \"User\", roles: [] } : null;\n"
                "};\n"
            ),
        },
        {
            "id": "tsx",
            "expected_label": "javascript",
            "content": (
                "import React from \"react\";\n\n"
                "export function Badge({ label, count = 0 }: { label: string; count?: number }) {\n"
                "  const statusText = count === 0 ? \"empty\" : `${label} (${count})`;\n"
                "  return <span className=\"badge\">{statusText}</span>;\n"
                "}\n"
            ),
        },
        {
            "id": "cpp",
            "expected_label": "c",
            "content": (
                "#include <string>\n"
                "#include <vector>\n\n"
                "namespace ui {\n"
                "std::vector<int> computeOffsets(const std::string& label) {\n"
                "  std::vector<int> out;\n"
                "  if (!label.empty()) {\n"
                "    out.push_back(static_cast<int>(label.size()));\n"
                "  }\n"
                "  return out;\n"
                "}\n"
                "} // namespace ui\n"
            ),
        },
        {
            "id": "sql",
            "expected_label": "sql",
            "content": (
                "SELECT u.id, u.email, COUNT(o.id) AS order_count\n"
                "FROM users u\n"
                "LEFT JOIN orders o ON o.user_id = u.id\n"
                "WHERE u.active = TRUE AND u.deleted_at IS NULL\n"
                "GROUP BY u.id, u.email\n"
                "HAVING COUNT(o.id) >= 1;\n"
            ),
        },
        {
            "id": "make",
            "expected_label": "make",
            "content": (
                ".PHONY: all build test clean\n"
                "CC := gcc\n"
                "CFLAGS ?= -O2 -Wall\n\n"
                "all: build test\n\n"
                "build:\n"
                "\t$(CC) $(CFLAGS) -o app main.c\n\n"
                "clean:\n"
                "\trm -f app\n"
            ),
        },
        {
            "id": "docker",
            "expected_label": "docker",
            "content": (
                "FROM rust:1.82-alpine AS builder\n"
                "WORKDIR /app\n"
                "COPY Cargo.toml Cargo.lock ./\n"
                "RUN cargo build --release\n"
                "FROM alpine:3.20\n"
                "COPY --from=builder /app/target/release/app /usr/local/bin/app\n"
                "ENTRYPOINT [\"/usr/local/bin/app\"]\n"
            ),
        },
        {
            "id": "go",
            "expected_label": "go",
            "content": (
                "package main\n\n"
                "import (\n"
                "\t\"fmt\"\n"
                "\t\"strings\"\n"
                ")\n\n"
                "func formatHeader(name string) string {\n"
                "\ttrimmed := strings.TrimSpace(name)\n"
                "\treturn fmt.Sprintf(\"hello %s\", trimmed)\n"
                "}\n"
            ),
        },
        {
            "id": "csharp",
            "expected_label": "csharp",
            "content": (
                "using System;\n"
                "using System.Collections.Generic;\n\n"
                "namespace Demo.Services {\n"
                "    public sealed class AccountService {\n"
                "        public string? FormatName(string? name) => name?.Trim();\n"
                "    }\n"
                "}\n"
            ),
        },
        {
            "id": "kotlin",
            "expected_label": "kotlin",
            "content": (
                "package demo.model\n\n"
                "data class ItemResult(val id: String, val score: Double = 0.0)\n\n"
                "fun describeItem(item: ItemResult?): String {\n"
                "    val id = item?.id ?: \"unknown\"\n"
                "    return \"item:${id}\"\n"
                "}\n"
            ),
        },
        {
            "id": "python",
            "expected_label": "python",
            "content": (
                "def normalize_items(items: list[str]) -> list[str]:\n"
                "    out = []\n"
                "    for item in items:\n"
                "        if not item:\n"
                "            continue\n"
                "        out.append(\"{}\".format(item.strip()))\n"
                "    return out\n"
            ),
        },
        {
            "id": "rust",
            "expected_label": "rust",
            "content": (
                "#![allow(dead_code)]\n"
                "#[derive(Debug, Clone)]\n"
                "pub struct TokenSpan {\n"
                "    pub start: usize,\n"
                "    pub end: usize,\n"
                "}\n\n"
                "pub fn span_len(span: &TokenSpan) -> usize {\n"
                "    span.end.saturating_sub(span.start)\n"
                "}\n"
            ),
        },
        {
            "id": "markdown",
            "expected_label": "markdown",
            "content": (
                "# Deployment Notes\n\n"
                "Don't edit generated files directly; it's overwritten by the pipeline.\n"
                "Always sanitize `<script>` tags and review `<!-- comments -->`.\n\n"
                "```bash\n"
                "just fintax-eval\n"
                "```\n"
            ),
        },
        {
            "id": "json",
            "expected_label": "json",
            "content": (
                "{\n"
                "  \"name\": \"fintax\",\n"
                "  \"version\": 2,\n"
                "  \"enabled\": true,\n"
                "  \"tags\": [\"classifier\", \"simd\"],\n"
                "  \"limits\": { \"max_bytes\": 8192, \"buckets\": 65536 }\n"
                "}\n"
            ),
        },
        {
            "id": "yaml",
            "expected_label": "yaml",
            "content": (
                "name: ci\n"
                "on:\n"
                "  push:\n"
                "    branches:\n"
                "      - main\n"
                "jobs:\n"
                "  test:\n"
                "    runs-on: ubuntu-latest\n"
            ),
        },
        {
            "id": "utf8_prose",
            "expected_label": "plain",
            "content": (
                "今朝の東京はよく晴れていて、駅へ向かう通りには涼しい風が吹いていた。"
                "パン屋の前では焼きたての香りが広がり、通勤客が足早に通り過ぎていく。"
                "川沿いの並木道では鳥の声が聞こえ、昨日の雨で洗われた葉が朝日を受けて静かに光っていた。\n"
            ),
        },
    ]


def compute_ftx3_logits(
    features: dict[int, float],
    weights_i8: np.ndarray,
    biases_f32: np.ndarray,
    scales_f32: np.ndarray,
) -> list[float]:
    num_classes = len(LABELS)
    logits = []
    for c in range(num_classes):
        dot = 0.0
        w_row = weights_i8[c]
        for bucket, val in features.items():
            dot += float(int(w_row[bucket])) * float(val)
        logits.append(float(biases_f32[c]) + float(scales_f32[c]) * dot)
    return logits


def export_parity_vectors(
    out_path: Path,
    model_sha256: str,
    weights_i8: np.ndarray,
    biases_f32: np.ndarray,
    scales_f32: np.ndarray,
) -> None:
    samples = build_parity_samples()
    vectors = []
    for item in samples:
        data = item["content"].encode("utf-8")
        feats, l2_norm = extract_features_with_norm(data)
        logits = compute_ftx3_logits(feats, weights_i8, biases_f32, scales_f32)
        pred_idx = int(np.argmax(logits))
        vectors.append({
            "id": item["id"],
            "expected_label": item["expected_label"],
            "predicted_label": LABELS[pred_idx],
            "input_utf8": item["content"],
            "byte_len": len(data),
            "l2_norm": l2_norm,
            "features": {str(k): feats[k] for k in sorted(feats)},
            "ftx3_logits": logits,
        })
    payload = {
        "format": "FTX3",
        "buckets": BUCKETS,
        "struct_buckets": STRUCT_BUCKETS,
        "lex_buckets": LEX_BUCKETS,
        "classes": len(LABELS),
        "labels": LABELS,
        "model_sha256": model_sha256,
        "skeleton_keywords": SKELETON_KEYWORDS_LIST,
        "vectors": vectors,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"parity vectors: {out_path} ({len(vectors)} samples)")


def parse_c_grid(raw: str) -> list[float]:
    values = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if not values or any(v <= 0 for v in values):
        raise SystemExit(f"invalid --c-grid: {raw}")
    return values


def main():
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--pygments", default="")
    parser.add_argument("--curated", default=str(Path(__file__).resolve().parent / "curated"))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "model.bin"))
    parser.add_argument("--parity-out", default=str(repo_root / ".fintax-data" / "parity_vectors.json"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-snippets", action="store_true")
    parser.add_argument("--extra", action="append", default=[])
    parser.add_argument("--val", default="auto", help="Validation dir for C tuning ('auto', 'none', or path)")
    parser.add_argument(
        "--c-grid",
        default=",".join(str(v) for v in DEFAULT_C_GRID),
        help="Comma-separated C regularization grid",
    )
    args = parser.parse_args()
    c_grid = parse_c_grid(args.c_grid)
    docs = load_corpus(args.pygments, args.curated, not args.no_snippets, args.extra)
    print("corpus:", len(docs), "docs")
    counts = Counter(label for label, _, _ in docs)
    for idx, label in enumerate(LABELS):
        print(f"  {label:10s} {counts.get(idx, 0)}")
    features = [extract_features(data) for _, _, data in docs]
    val_dir = resolve_val_dir(args.val, args.extra)
    best_c = tune_c(docs, features, c_grid, val_dir, BUCKETS)
    if args.folds > 1:
        evaluate_cv(docs, features, BUCKETS, args.folds, c_value=best_c)
    full_matrix, full_labels, full_mult = augment_training_set(docs, features, BUCKETS)
    print(f"full train+crops: {len(full_labels)} rows ({len(docs)} originals + {len(full_labels) - len(docs)} crops)")
    model, stats = fit_model(
        full_matrix, full_labels, sample_mult=full_mult, c_value=best_c, return_stats=True, max_iter=350, tol=5e-4
    )
    if list(model.classes_) != list(range(len(LABELS))):
        raise SystemExit(f"unexpected class labels: {model.classes_}")
    print(
        f"train metrics (C={best_c}): pass1_acc={stats['pass1_acc']:.4f} "
        f"pass2_acc={stats['pass2_acc']:.4f} hard_samples={stats['hard_count']}/{stats['total']} "
        f"iters={stats['pass1_iters']}->{stats['pass2_iters']}"
    )
    weights_i8, biases_f32, scales_f32, max_abs = quantize_ftx3(model)
    print(
        f"quant stats (FTX3): max_abs={max_abs:.6f} "
        f"int8=[{int(weights_i8.min())}, {int(weights_i8.max())}] "
        f"bias=[{float(biases_f32.min()):.4f}, {float(biases_f32.max()):.4f}] "
        f"scale=[{float(scales_f32.min()):.6f}, {float(scales_f32.max()):.6f}]"
    )
    model_sha256 = write_model_ftx3(Path(args.out), weights_i8, biases_f32, scales_f32)
    if args.parity_out:
        export_parity_vectors(Path(args.parity_out), model_sha256, weights_i8, biases_f32, scales_f32)


if __name__ == "__main__":
    main()
