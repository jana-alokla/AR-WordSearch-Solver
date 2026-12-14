# T3.1 — Upright letter reader (baseline)

Extract this patch at the repository root, after T1 and T2.1–T2.4. No existing files are replaced and no additional libraries are required.

## Run

```powershell
python -m unittest discover -s tests -v
python -m ar_wordsearch.letter_debug --templates-only --no-gui --out experiments/t3/templates
python -m ar_wordsearch.letter_debug --source examples/example_1.png --no-gui --out experiments/t3/letter_recognition/example_1
python -m ar_wordsearch.letter_debug --source examples/example_2.jpg --no-gui --out experiments/t3/letter_recognition/example_2
```

Remove `--no-gui` to display the template sheet or the warped image and predictions. Press any key to close. The debug runner accepts still images only. Each output directory is overwritten on a subsequent successful run; use separate directories for experiments.

## Method

- Use T2 `CellMap.crop(row, col)`; zero-based indexing, clean square-cell warp.
- Remove a 6% border, Otsu inverse threshold, select a plausible central connected component. Reject blank/low-contrast or implausible cells.
- Crop the component, preserve aspect ratio, fit within 32x32 and center on a 40x40 canvas. White ink on black. Resampling yields intermediate edge values.
- Generate 26 x 4 Hershey fonts x 3 stroke thicknesses = 312 templates using OpenCV. No training, OCR engine, or downloaded font/model.
- Compare centered images using vectorized normalized cross-correlation (NCC), mathematically equivalent to `cv2.matchTemplate` with `TM_CCOEFF_NORMED` on equal-size images. For each distinct letter use the maximum score across its templates, then rank letters.
- Confidence = (NCC+1)/2; not a calibrated probability. Return top three distinct candidates for valid cells, `?` with zero confidence and an empty candidate tuple for rejected crops.

## Interface

`LetterReader().read_grid(cmap)` returns a tuple of rows of `LetterReading(letter, confidence, candidates)` with `Candidate(letter, score)` items. It does not modify T2 geometry or rotate the grid. `reading.json` holds all the scores and candidates. No search or final orientation decision is implemented yet.

## Verification

Reconstructed T1/T2 from the previously supplied ZIP patches and ran 40 unit tests successfully (34 existing + 6 new). The two original digital examples were read with correct dimensions and no unknown cells. Preliminary manual comparison to the visible letters: example 1 100/100, example 2 137/144 (95.14%); seven errors: Y->V three times, D->O twice, F->P once, V->M once. These are exploratory example results, not a held-out evaluation. Template self-match tests check implementation, not generalization. Real camera performance and GUI are not verified in the Linux headless test environment. The full pipeline's median FPS is not measured here.

## Remaining T3 work

Ground-truth evaluation and confusion matrix, at least five actual error analyses, compare additional geometric features (holes/aspect ratio), exact search in eight directions, repeated/crossing/palindrome words, four-way orientation using found-word counts, cautious tolerant search, and final evaluation on new printed grids and T1 snapshots. Do not treat confidence as calibrated or assume a high score establishes a correct letter.

## AI log entry to adapt and append to AI_LOG.md

AI assistance: initial template generator, component normalization, vectorized NCC reader, debug exports and unit tests. Accepted as a baseline after local verification; no learned classifiers or OCR packages used. Review thresholds and code personally; the student should record their actual changes, accepted/rejected suggestions, and test results. No claims of final T3 completion.
