# fintax model card

Date: 2026-12-25
Artifact: `model.bin` (embedded in `src/model_data.blood` via `tools/gen_fintax_model.py`)
Scope: content-based source-language detection for syntax highlighting and plain-text editors

## Summary

`fintax` is a zero-runtime-dependency language detector implemented in Blood. It uses an embedded hashed linear classifier (`FTX3`) plus runtime segmentation, rule/hint evidence, and calibrated confidence.

| Item | Value |
| --- | --- |
| Classes | 25 |
| Feature buckets | 65,536 |
| Model format | `FTX3`, per-class `int8` weights + `f32` biases and scales |
| Model size | 1,638,616 bytes (1.64 MB) |
| Model SHA-256 | `9b50eb529e578a259cf497811494cad9f69279f920ca4e7fba22ea8540009804` |
| Training documents | 32,259 (balanced across all 25 classes) |
| Runtime dependencies | none beyond the Blood standard library |

## Intended use

- Detecting a primary language for editor syntax highlighting and file-type inference from content.
- Detecting languages in extensionless or renamed files, with filenames, extensions, shebangs, and modelines as soft hints.
- Reporting embedded regions (Markdown fenced code, HTML `<script>`/`<style>`, comments, strings/heredocs) as line-ranged segments with per-region language and calibrated confidence.
- Flagging inputs below the minimum-content threshold so callers do not over-trust tiny-file predictions.

Out of scope:

- Security, forensic, authorship, or provenance attribution.
- Exact language-family disambiguation beyond the supported labels (for example, C/C++/CUDA are mapped to `c`, JavaScript/TypeScript to `javascript`, HTML/XML-family to `html`).
- Guaranteed correctness of a single high-confidence prediction; confidence is calibrated probability, not a guarantee.

## Supported classes

`plain`, `rust`, `python`, `javascript`, `go`, `c`, `java`, `csharp`, `swift`, `kotlin`, `ruby`, `php`, `lua`, `sql`, `yaml`, `toml`, `markdown`, `shell`, `json`, `html`, `css`, `ini`, `make`, `docker`, `diff`

## Model and runtime details

- Offline trainer: `training/train.py` (L2-regularized multinomial logistic regression with validation-tuned regularization, short-snippet augmentation, and per-class symmetric `int8` quantization into `model.bin`).
- Features (hashed with FNV-1a into 65,536 buckets, L2-normalized): lowercased token unigrams/bigrams/trigrams, character n-grams, keyword skeleton transitions (`training/skeleton_keywords.txt`), line-start/line-end/line-shape/line-length features, and UTF-8 / punctuation indicators.
- Runtime scoring: whole-file features blended with `0.25 × max window score`, then region-aware segmentation. Embedded code/comment/string regions are excluded from the outer primary evidence where appropriate.
- Rules and hints: Markdown fences and HTML embeds add container evidence; prose-structure gate favors `plain`; filename/extension/shebang/modeline hints add soft bonuses. Hints are not used as shortcuts that replace content detection.
- Confidence:
  - `confidence`: calibrated probability for the selected language after combining calibrated model probability with separate rule/hint evidence.
  - `content_confidence`: calibrated model-only probability for the selected language.
  - Region-specific model temperatures fitted via `training/fit_calibration.py` on held-out validation data (`src/confidence.blood`): outer `0.82`, code `1.07`, comment `0.83`, string `1.27`.
  - Rule evidence is kept separate from model probability; hints and structural rules do not inflate the model-only confidence.
- Minimum content: 256 non-whitespace bytes. Smaller inputs set `sufficient_content = false`; without hints, confidence values are capped at 0.5 while the language prediction is retained for existing callers.

## Provenance

### Model artifact

- File: `model.bin`
- SHA-256: `9b50eb529e578a259cf497811494cad9f69279f920ca4e7fba22ea8540009804`
- Layout: 16-byte header (`FTX3`, 65,536 buckets, 25 classes, flags), 25 `f32` biases, 25 `f32` per-class scales, 25 × 65,536 `int8` weights.
- Generated Blood code: `src/model_data.blood` (bucket-major transposed table split into 16 chunks of 4,096 buckets for cache locality and Blood's 1 MiB constant cap).

### Training data

Built deterministically with `just corpus-fetch && just corpus-build` (`training/build_corpus.py`, seed 42) and trained with `just train`:

```sh
python3 training/build_corpus.py --fetch-oss --fetch-only
python3 training/build_corpus.py --clean
uv run --with numpy --with scipy --with scikit-learn python training/train.py \
  --curated "" --extra .fintax-data/train
python3 tools/gen_fintax_model.py
```

Corpus split totals (all 25 classes populated across train, val, and blind):

- Train: **32,259** documents (up to 2,000 per class)
- Validation: **3,341** documents (up to 150 per class)
- Blind eval: **3,341** documents (up to 150 per class)

Per-class corpus counts:

| Label | Train | Val | Blind | Label | Train | Val | Blind |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| plain | 1,340 | 150 | 150 | sql | 2,000 | 150 | 150 |
| rust | 2,000 | 150 | 150 | yaml | 2,000 | 150 | 150 |
| python | 2,000 | 150 | 150 | toml | 1,591 | 150 | 150 |
| javascript | 2,000 | 150 | 150 | markdown | 2,000 | 150 | 150 |
| go | 2,000 | 150 | 150 | shell | 1,879 | 150 | 150 |
| c | 2,000 | 150 | 150 | json | 2,000 | 150 | 150 |
| java | 693 | 148 | 148 | html | 2,000 | 150 | 150 |
| csharp | 826 | 150 | 150 | css | 513 | 110 | 110 |
| swift | 413 | 88 | 88 | ini | 1,508 | 150 | 150 |
| kotlin | 614 | 131 | 131 | make | 657 | 140 | 140 |
| ruby | 449 | 96 | 96 | docker | 278 | 59 | 59 |
| php | 517 | 110 | 110 | diff | 616 | 131 | 131 |
| lua | 365 | 78 | 78 | | | | |

Data hygiene:

- All 25 test fixture hashes (`tests/fixtures/*.fixture`) are excluded from corpus splits.
- Documents are deduplicated by content hash and partitioned deterministically into disjoint train, validation, and blind splits (`.fintax-data/MANIFEST.json` and `.fintax-data/PROVENANCE.jsonl`, not committed).
- Calibration temperatures and regularization were tuned solely on validation (`training/fit_calibration.py` refuses blind paths); blind eval is reported strictly as aggregate metrics.

## Evaluation results

Reproduction commands:

```sh
just build
just eval
```

File-level results (content-only, 25-class `FTX3` model):

| Dataset | Files | Sufficient | Sufficient accuracy | Overall accuracy | NLL | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 3,341 | 2,857 | 99.44% (2,841/2,857) | 98.92% (3,305/3,341) | 0.023 | 0.003 |
| Blind eval | 3,341 | 2,875 | 99.48% (2,860/2,875) | 99.25% (3,316/3,341) | 0.032 | 0.003 |

Empirical probe suite (`training/probes.py --bin target/blood/fintax`): **12/12 PASS**.

Segment-level results on validation (sufficient-content files):

| Region | Count | Correct | Accuracy | Avg confidence | Avg model confidence | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Outer | 9,150 | 9,135 | 99.84% | 0.996 | 0.985 | 0.002 |
| Code | 605 | 576 | 95.21% | 0.954 | 0.648 | 0.038 |
| Comment | 2,764 | 2,737 | 99.02% | 0.991 | 0.989 | 0.002 |
| String | 390 | 314 | 80.51% | 0.751 | 0.751 | 0.083 |

Verification:

- `just test` runs `blood check`, `blood lint` (0 findings), and `blood test` (47/47 passing, including Python-to-Blood parity vector checks within `1e-5` when `.fintax-data/parity_vectors.json` is present).

## Limitations and risks

- **Tiny inputs are unreliable by design.** Inputs under 256 non-whitespace bytes are flagged insufficient; decisive hints (for example `.bashrc`, shebang, modeline) can still identify small named files.
- **Residual confident mistakes exist.** Calibration is strong in aggregate (0.003 ECE), but a small number of ambiguous, generated, or comment-heavy files (e.g., prose-like Markdown vs. plain text, or minimal INI files) can still be misclassified.
- **String-region accuracy is lower than whole-file accuracy.** Short string literals often lack language-distinctive syntax compared to full source files.
- **Path hints can affect the decision.** `--content-only` disables filename/extension hints for evaluation; shebang/modeline hints remain available.

## Reproduction checklist

1. Run `just test` and `just build` from the repository root.
2. Verify `sha256sum model.bin` matches `9b50eb529e578a259cf497811494cad9f69279f920ca4e7fba22ea8540009804`.
3. Run `just eval` against `.fintax-data/val`, `.fintax-data/blind`, and `training/probes.py`.
4. Confirm reported accuracy, calibration (ECE), and probe results match the tables above.
5. If retraining the model, refit the per-region temperature constants with `python3 training/fit_calibration.py`, update `src/confidence.blood`, regenerate `src/model_data.blood` via `just gen-model`, and update this card.
