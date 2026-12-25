#!/usr/bin/env python3
import argparse
import json
import math
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LABELS = [
    "plain", "rust", "python", "javascript", "go", "c", "java", "csharp",
    "swift", "kotlin", "ruby", "php", "lua", "sql", "yaml", "toml",
    "markdown", "shell", "json", "html", "css", "ini", "make", "docker", "diff",
]
THRESHOLDS = [0.5, 0.8, 0.9, 0.95]


def run_json(binary, path, segments):
    command = [binary, "--content-only", "--json", "--top", "25"]
    if segments:
        command.append("--segments")
    command.append(str(path))
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def probabilities(data):
    values = {}
    for item in data.get("alternatives", []):
        values[item["language"]] = max(0.0, float(item["confidence"]))
    return values


def ece_from_rows(rows):
    bins = [[0, 0.0, 0.0] for _ in range(10)]
    for confidence, correct in rows:
        index = min(9, max(0, int(confidence * 10)))
        bins[index][0] += 1
        bins[index][1] += confidence
        bins[index][2] += 1.0 if correct else 0.0
    total = sum(item[0] for item in bins)
    error = sum(abs(item[1] - item[2]) for item in bins if item[0])
    details = []
    for index, item in enumerate(bins):
        if not item[0]:
            continue
        details.append({
            "low": index / 10,
            "high": (index + 1) / 10,
            "n": item[0],
            "avg_confidence": item[1] / item[0],
            "accuracy": item[2] / item[0],
        })
    return error / total if total else 0.0, details


def calibration_report(rows):
    if not rows:
        return {
            "n": 0,
            "nll": 0.0,
            "ece": 0.0,
            "bins": [],
            "thresholds": [],
        }
    nll = 0.0
    ece_rows = []
    for truth, data in rows:
        confidence = float(data["confidence"])
        probabilities_by_language = probabilities(data)
        truth_probability = max(1e-12, probabilities_by_language.get(truth, 0.0))
        nll -= math.log(truth_probability)
        ece_rows.append((confidence, data["language"] == truth))
    ece, bins = ece_from_rows(ece_rows)
    thresholds = []
    for threshold in THRESHOLDS:
        selected = [
            (truth, data)
            for truth, data in rows
            if float(data["confidence"]) >= threshold
        ]
        correct = sum(1 for truth, data in selected if data["language"] == truth)
        thresholds.append({
            "threshold": threshold,
            "n": len(selected),
            "correct": correct,
            "accuracy": correct / len(selected) if selected else 0.0,
            "coverage": len(selected) / len(rows),
        })
    return {
        "n": len(rows),
        "nll": nll / len(rows),
        "ece": ece,
        "bins": bins,
        "thresholds": thresholds,
    }


class SegmentAccumulator:
    def __init__(self):
        self.n = 0
        self.correct = 0
        self.confidence = 0.0
        self.content_confidence = 0.0
        self.rows = []

    def add(self, truth, segment):
        confidence = float(segment["confidence"])
        content = float(segment.get("content_confidence", confidence))
        correct = segment["language"] == truth
        self.n += 1
        self.correct += 1 if correct else 0
        self.confidence += confidence
        self.content_confidence += content
        self.rows.append((confidence, correct))

    def summary(self):
        ece, bins = ece_from_rows(self.rows)
        return {
            "n": self.n,
            "correct": self.correct,
            "accuracy": self.correct / self.n if self.n else 0.0,
            "avg_confidence": self.confidence / self.n if self.n else 0.0,
            "avg_content_confidence": self.content_confidence / self.n if self.n else 0.0,
            "ece": ece,
            "bins": bins,
        }


def segment_report(file_records):
    accumulators = {
        "outer": SegmentAccumulator(),
        "code": SegmentAccumulator(),
        "string": SegmentAccumulator(),
    }
    unhinted_code = 0
    for label, data, sufficient in file_records:
        if not sufficient:
            continue
        for segment in data.get("segments", []):
            kind = segment["kind"]
            if kind == "outer":
                accumulators["outer"].add(label, segment)
            elif kind == "code":
                hint = segment.get("hint")
                if hint:
                    accumulators["code"].add(hint, segment)
                else:
                    unhinted_code += 1
            elif kind == "string":
                accumulators["string"].add(label, segment)
    return {
        "kinds": {
            kind: accumulator.summary()
            for kind, accumulator in accumulators.items()
        },
        "unhinted_code": unhinted_code,
    }


def synthetic_comment_report(items, binary, jobs):
    accumulator = SegmentAccumulator()
    tasks = []
    with tempfile.TemporaryDirectory(prefix="fintax-comments-") as temp:
        temp_root = Path(temp)
        for index, (label, path, sufficient) in enumerate(items):
            if not sufficient:
                continue
            lines = path.read_text(errors="ignore").splitlines()
            if len(lines) < 8:
                continue
            body = "\n".join("// " + line for line in lines) + "\n"
            wrapped = temp_root / f"{index:05d}-{label}-{path.name}"
            wrapped.write_text(body)
            tasks.append((label, wrapped))

        def run(task):
            label, wrapped = task
            data = run_json(binary, wrapped, True)
            comments = [
                segment
                for segment in data.get("segments", [])
                if segment["kind"] == "comment"
            ]
            if not comments:
                return None
            segment = max(
                comments,
                key=lambda item: item["end_line"] - item["start_line"],
            )
            return label, segment

        with ThreadPoolExecutor(max_workers=jobs) as executor:
            for result in executor.map(run, tasks):
                if result is None:
                    continue
                label, segment = result
                accumulator.add(label, segment)
    return accumulator.summary()


def main():
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--bin", default=str(repo_root / "target" / "blood" / "fintax"))
    parser.add_argument("--json-out", default="")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--no-segments", action="store_true")
    parser.add_argument("--synthetic-comments", action="store_true")
    args = parser.parse_args()
    root = Path(args.dir)
    jobs = max(1, args.jobs)
    items = []
    for label in LABELS:
        folder = root / label
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.sample")):
            items.append((label, path))

    def evaluate(item):
        label, path = item
        data = run_json(args.bin, path, not args.no_segments)
        sufficient = bool(data["sufficient_content"])
        return label, path, data, sufficient

    truth_counts = Counter()
    predicted_counts = Counter()
    correct_counts = Counter()
    confusion = Counter()
    errors = []
    total = 0
    correct = 0
    sufficient_total = 0
    sufficient_correct = 0
    sufficient_rows = []
    file_records = []
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        results = list(executor.map(evaluate, items))
    for label, path, data, sufficient in results:
        truth_counts[label] += 1
        total += 1
        predicted = data["language"]
        predicted_counts[predicted] += 1
        file_records.append((label, data, sufficient))
        if predicted == label:
            correct += 1
            correct_counts[label] += 1
        else:
            confusion[(label, predicted)] += 1
            errors.append({
                "file": str(path),
                "truth": label,
                "predicted": predicted,
                "confidence": data["confidence"],
                "content_confidence": data.get("content_confidence", data["confidence"]),
                "sufficient_content": sufficient,
                "alternatives": data["alternatives"][:3],
            })
        if sufficient:
            sufficient_total += 1
            sufficient_rows.append((label, data))
            if predicted == label:
                sufficient_correct += 1

    calibration = calibration_report(sufficient_rows)
    file_report = {
        "n": sufficient_total,
        "correct": sufficient_correct,
        "accuracy": sufficient_correct / sufficient_total if sufficient_total else 0.0,
        "calibration": calibration,
    }
    segments = None
    if not args.no_segments:
        segments = segment_report(file_records)
        if args.synthetic_comments:
            segments["kinds"]["comment"] = synthetic_comment_report(
                [(label, path, sufficient) for label, path, data, sufficient in results],
                args.bin,
                jobs,
            )
        else:
            segments["kinds"]["comment"] = SegmentAccumulator().summary()

    print(f"overall: {correct}/{total} = {correct / total:.3f}" if total else "overall: no files")
    if sufficient_total:
        print(
            f"sufficient content (fintax sufficient_content): "
            f"{sufficient_correct}/{sufficient_total} = {sufficient_correct / sufficient_total:.3f}"
        )
        print(
            f"calibration: nll={calibration['nll']:.3f} ece={calibration['ece']:.3f}"
        )
        for band in calibration["bins"]:
            if band["n"] < 5:
                continue
            print(
                f"  conf {band['low']:.1f}-{band['high']:.1f}: "
                f"n={band['n']:4d} acc={band['accuracy']:.3f} avg={band['avg_confidence']:.3f}"
            )
        for threshold in calibration["thresholds"]:
            if not threshold["n"]:
                continue
            print(
                f"  conf>={threshold['threshold']:.2f}: "
                f"{threshold['correct']}/{threshold['n']} = {threshold['accuracy']:.3f} "
                f"coverage={threshold['coverage']:.3f}"
            )
    print()
    print(f"{'label':12s} {'n':>4s} {'correct':>8s} {'recall':>7s} {'prec':>7s}")
    for label in LABELS:
        n = truth_counts[label]
        if not n:
            continue
        precision = correct_counts[label] / predicted_counts[label] if predicted_counts[label] else 0.0
        recall = correct_counts[label] / n
        print(f"{label:12s} {n:4d} {correct_counts[label]:8d} {recall:7.3f} {precision:7.3f}")
    if segments is not None:
        print()
        print("segments (sufficient-content files):")
        print(f"{'kind':10s} {'n':>5s} {'correct':>8s} {'acc':>7s} {'avg_conf':>9s} {'avg_model':>10s} {'ece':>7s}")
        for kind in ["outer", "code", "comment", "string"]:
            summary = segments["kinds"][kind]
            print(
                f"{kind:10s} {summary['n']:5d} {summary['correct']:8d} "
                f"{summary['accuracy']:7.3f} {summary['avg_confidence']:9.3f} "
                f"{summary['avg_content_confidence']:10.3f} {summary['ece']:7.3f}"
            )
        print(f"  unhinted code segments skipped for accuracy: {segments['unhinted_code']}")
    print()
    print("top confusions:")
    for (truth, predicted), count in confusion.most_common(20):
        print(f"  {truth:12s} -> {predicted:12s} {count}")
    if args.json_out:
        report = {
            "total": total,
            "correct": correct,
            "accuracy": correct / total if total else 0.0,
            "sufficient": file_report,
            "per_class": {
                label: {
                    "n": truth_counts[label],
                    "correct": correct_counts[label],
                    "precision": correct_counts[label] / predicted_counts[label] if predicted_counts[label] else 0.0,
                    "recall": correct_counts[label] / truth_counts[label] if truth_counts[label] else 0.0,
                }
                for label in LABELS if truth_counts[label]
            },
            "confusion": [
                {"truth": truth, "predicted": predicted, "count": count}
                for (truth, predicted), count in confusion.most_common()
            ],
            "segments": segments,
            "errors": errors,
        }
        Path(args.json_out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
