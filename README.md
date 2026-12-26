# fintax

Fast text language detection written in Blood with an embedded linear model.

`fintax` identifies source languages and config formats from file content. Filenames, extensions, shebangs and modelines are soft hints; the content model is the primary signal and can still identify a renamed or extensionless file.

See [`MODEL_CARD.md`](MODEL_CARD.md) for model provenance, artifact hashes, evaluation evidence, and limitations.

- No Python at runtime
- No Pygments code copied into this repository
- No third-party runtime dependencies
- Embedded model (`FTX3`): 25 classes, 65,536 hashed feature buckets, per-class `int8` quantization, 1.64 MB (`1,638,616` bytes)

## CLI

```sh
just build
./target/blood/fintax path/to/file
./target/blood/fintax --json --top 3 path/to/file
./target/blood/fintax --content-only --top 3 path/to/file
./target/blood/fintax --segments path/to/file
./target/blood/fintax --less examples/showcase.md
cat mystery | ./target/blood/fintax -
```

Output:

```text
path/to/file: rust (1.00)
```

`--content-only` ignores filename/extension hints (shebang/modeline still apply). `--json` prints language, calibrated confidence, model-only `content_confidence`, `sufficient_content`, and alternatives (use `--top N` for more). `--segments` prints the primary format plus line ranges for outer, code, comment and string segments, each with its detected format, structural `hint`, confidence and model-only confidence. Files below the minimum content threshold are marked `[insufficient content]`.

## Library

Add `fintax` as a Blood dependency in `package.blood`, then call `fintax.detect(bytes)`, `fintax.detect_with_hints(Option.Some(path), bytes)`, `fintax.analyze(bytes)`, `fintax.analyze_with_hints(Option.Some(path), bytes)`, `fintax.scan_regions(bytes)`, `fintax.classify_region_bytes(...)`, and `fintax.language_name(detection.language)`.

`Detection` carries `language`, `confidence`, `content_confidence`, and `sufficient_content`; `Analysis.segments` carries line ranges, kind, hint, language, confidence, and model confidence.

`Detection.language` falls back to `Language.Plain` when the model is uncertain. `Detection.confidence` is the calibrated confidence for the selected language, combining calibrated model probability with separate rule/hint evidence. `Detection.content_confidence` is the calibrated model probability for that language alone, so hints and structural rules do not masquerade as statistical certainty. `Analysis.segments` partitions the input into outer/code/comment/string regions with line ranges, structural hints and per-region confidence.

## Built-in Pager (`--less`)

`fintax --less` opens the built-in multi-syntax terminal pager (ported from `mess`). It displays left-side line numbers and inserts a horizontal syntax divider before each detected segment (without occupying a line number), with the segment's line range left-justified and the `fintax`-detected language right-justified.

An example Markdown document covering all 25 languages supported by `fintax` ships at `examples/showcase.md`:

```sh
just build
./target/blood/fintax --less examples/showcase.md
```

Pager options (such as `-S`, `--width N`, `--raw`, `-F`, `--no-line-numbers`, `+N`, `+/pattern`, `-`) can be passed alongside `--less`. When piped (non-TTY) or invoked with `-F` on a one-screen file, `fintax --less` emits truecolor GrokNight ANSI output.

### Minimum content

`MIN_CONTENT_BYTES` is 256 non-whitespace bytes. Inputs below that threshold are flagged with `sufficient_content = false` (and `sufficient_content(bytes)` reports it). Without a filename/shebang/modeline hint, their confidence and model-only confidence are capped at 0.5; the predicted language is preserved so existing content-detection callers keep working. Named dotfiles and tiny hinted files can still be identified through their hints. Evaluation reports both overall and sufficient-content accuracy so tiny files are not treated as reliable classification targets.

### Confidence scoring

Confidence is separated into three layers:

1. Calibrated model probability: softmax of the raw content-model scores, with per-region temperatures fitted on the held-out validation set (`outer` 0.82, `code` 1.07, `comment` 0.83, `string` 1.27). The same temperature-scaled distribution is used for alternatives.
2. Rule/hint evidence: filename (strong 0.9, extension 0.8), shebang 0.95, modeline 0.9, Markdown fence/HTML embed 0.9, prose gate 0.85 and explicit segment fence/tag hint 0.9. Rules affect language selection with score bonuses and are combined as independent evidence with the calibrated model probability using noisy-OR.
3. Output confidence: `1 - (1 - model_prob) * (1 - rule_prob)` for the selected language, capped for insufficient content. `content_confidence` retains the model-only probability for inspection.

## Model & training

The embedded `FTX3` model is a 65,536-bucket hashed linear classifier with per-class `int8` quantization, L2-normalized token/char-ngram/line/skeleton features, and multi-window pooling (`0.25 × max window score`). It is trained offline from a deterministic corpus built from permissive open-source repositories, local system/project sources, and `training/curated` samples (deduplicated and disjoint across train/val/blind splits).

```sh
just corpus-fetch
just corpus-build
just train
just build
just eval
```

Or run the entire pipeline end-to-end with `just rebuild-all`.

To regenerate the embedded Blood constants after updating `model.bin`:

```sh
just gen-model
```

### Evaluation

`training/evaluate.py` evaluates any directory of `<language>/*.sample` files. It reports overall and sufficient-content accuracy, calibration (NLL, ECE, confidence bands and risk/coverage thresholds), and per-region metrics for outer/code/comment/string segments:

```sh
python3 training/evaluate.py --dir .fintax-data/val \
  --bin target/blood/fintax --jobs 8 \
  --json-out .fintax-data/reports/val.json
python3 training/evaluate.py --dir .fintax-data/blind \
  --bin target/blood/fintax --jobs 8 --no-segments \
  --json-out .fintax-data/reports/blind.json
python3 training/probes.py --bin target/blood/fintax
```

Current results with the committed Phase 3 `FTX3` model (25 classes, 65,536 buckets, 1.64 MB):

| Dataset | Files | Sufficient | Sufficient accuracy | Overall accuracy | NLL | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation (25 classes) | 3,341 | 2,857 | 99.44% (2,841/2,857) | 98.92% (3,305/3,341) | 0.023 | 0.003 |
| Blind eval (25 classes) | 3,341 | 2,875 | 99.48% (2,860/2,875) | 99.25% (3,316/3,341) | 0.032 | 0.003 |

Empirical edge-case probe suite (`training/probes.py`): **12/12 PASS**.

Validation segment metrics (sufficient-content files):

| Region | Count | Correct | Accuracy | Avg confidence | Avg model confidence | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Outer | 9,150 | 9,135 | 99.84% | 0.996 | 0.985 | 0.002 |
| Code | 605 | 576 | 95.21% | 0.954 | 0.648 | 0.038 |
| Comment | 2,764 | 2,737 | 99.02% | 0.991 | 0.989 | 0.002 |
| String | 390 | 314 | 80.51% | 0.751 | 0.751 | 0.083 |
