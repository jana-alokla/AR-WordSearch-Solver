# T3.2 — Similar letters and evaluation

Adds an optional `FeatureLetterReader` (same interface as `LetterReader`) and a standalone evaluation CLI. No changes to T1, T2 or T3.1. No learned classifier or OCR engine.

## Method

Normalize each cell once using T3.1. Compare NCC baseline against NCC minus two soft geometric penalties: 0.05 times the capped absolute hole-count difference, and 0.08 times the capped absolute log aspect-ratio difference. Compare each template before pooling the best score per letter. These manually selected weights are experimental; scores are not probabilities. Holes are internal contours of thresholded normalized glyphs; tiny holes are ignored. Aspect ratio is width/height of the original component bounding box. Unknown cells remain `?`.

## Reproduction

```
python -m unittest discover -s tests -v
python -m ar_wordsearch.letter_evaluation --images examples/example_1.png examples/example_2.jpg --out experiments/t3/evaluation
```

Ground truth in `experiments/t3_ground_truth/` was manually transcribed from the supplied upright example grids, not copied from predicted matrices. It is evaluation-only, not used to recognize letters. Use a matching independently labeled upright image and its same-stem `.txt` file for additional tests. A grid-detection failure or shape mismatch aborts the evaluation rather than silently excluding a sample. Orientation and live evaluation are pending.

Output: summary.csv, errors.csv, changes.csv, readings.json, baseline_confusion.csv/png, features_confusion.csv/png. Confusion rows are actual A–Z, columns predicted A–Z plus ?. CSV cell positions are one-based; JSON positions are zero-based. Matching time excludes shared glyph normalization and T2; summary includes normalization separately.

## Local reference result (supplied digital examples, OpenCV 4.13.0)

- Baseline 100/100 and 137/144, total 237/244 (97.13%).
- Features 99/100 and 139/144, total 238/244 (97.54%). Top-three coverage 244/244 for both on these examples only.
- 46 unit tests passed on reconstructed T1–T3.2 files.
- Baseline mistakes: Y→V (three cells), F→P, V→M, D→O (two cells). Geometric scoring corrects two Y→V cases, F→P and V→M, but introduces three D→O mistakes. This is a trade-off, not a general accuracy guarantee. Keep baseline as default until independent validation. Hole count cannot distinguish D/O reliably because both typically have one hole. Inspect errors.csv and changes.csv for actual cases.
- The supplied examples are not independent validation: they were used to inspect baseline errors. No performance guarantee on new printed grids. Live rotated images require orientation handling and correctly aligned ground truth later.

## AI log entry to review and append to AI_LOG.md

AI assistant helped implement geometric feature extraction, optional template-score penalties, manual reference transcription, evaluation exports and six unit tests. Proposed hand-chosen weights were tested without replacing baseline; gains and regressions are retained. Team must review and understand code, verify truth labels and reproduce results, and document its final decision to accept or reject the experimental reader.
