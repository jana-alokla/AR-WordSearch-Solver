# T3.5 — Tolerant word search

Additive module; no existing project files are replaced. Uses the existing exact engine and selected orientation readings. No training or external OCR.

## Policy

Exact search always has priority per word. Only if no exact occurrence exists, test straight paths in eight directions. A mismatch requires a rank-2 or rank-3 candidate for the expected letter, top-1 similarity <= 0.90, candidate similarity >= 0.80, and score gap <= 0.03. Unknown cells cannot be substituted. Allow one substitution for words of length >= 4 and up to two for words of length >= 6. Short words remain exact-only. If multiple physical tolerant paths qualify, reject as ambiguous rather than guessing. Reverse paths of the same physical occurrence are deduplicated. Do not mutate OCR readings. Output status `exact`, `uncertain`, `not_found`, or `ambiguous` and record each proposed substitution. These deterministic thresholds were chosen for a conservative initial policy using the observed EDGE scores; they are not calibrated probabilities and are not independently validated. A false positive is still possible.

## Run on saved orientation outputs

```powershell
python -m ar_wordsearch.tolerant_search --readings experiments/t3/orientation/example_2/rot_90/readings.json --words words.txt --out experiments/t3/tolerant_search/example_2/rot_90
```

The saved-readings mode does not rerun detection and does not provide frame-space centers. Unresolved orientation is rejected.

## Full still-image pipeline

```powershell
python -m ar_wordsearch.tolerant_search --source examples/example_2.jpg --rotate-input 90 --words words.txt --out experiments/t3/tolerant_integrated/example_2/rot_90
```

Full mode reruns detection and orientation, then stores frame-space centers (relative to the rotated test input if applicable). Search timing excludes recognition and orientation. Both modes produce `tolerant_results.json`.

## Local verification (OpenCV 4.13.0, NumPy 2.3.5)

71/71 unit tests passed (61 previous + 10 new). End-to-end still-image check on both examples and four input rotations: 62 exact occurrences of requested present words, 2 recovered uncertain occurrences (EDGE at 90 and 270 degrees in example 2, cell (7,7), O->D), all 8 ROBOT cases rejected. Total present words found 64/64 including uncertain; no false positives observed on these specific examples. This is not held-out evaluation or real-time camera evidence.
