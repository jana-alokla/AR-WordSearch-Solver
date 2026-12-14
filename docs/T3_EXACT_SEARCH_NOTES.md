# T3 — Exact word search (implemented before orientation)

The T2 cell map and the T3 hole-only reader provide a matrix of uppercase letters. The search itself is independent of OpenCV: it checks every starting cell and each of the eight constant (dr, dc) directions. A candidate path is accepted only when every character matches exactly. Unknown cells (`?`) do not match. Endpoints are checked before reading cells. Overlaps are allowed and all distinct occurrences are returned. Reverse duplicates for palindromes are removed. Duplicate entries in the word file are deduplicated, preserving order.

Coordinates use zero-based `(row, col)` and direction is `(delta_row, delta_col)`. Each result has a `found` flag and a `matches` list, with start, direction, and every cell in each path. A one-letter word uses `(0,0)` direction. Results describe matches in the **recognized matrix**, not certainty about the real image.

## Run

```powershell
python -m unittest discover -s tests -v
python -m ar_wordsearch.word_search --source examples/example_1.png --words words.txt --out experiments/t3/exact_search/example_1
python -m ar_wordsearch.word_search --source examples/example_2.jpg --words words.txt --out experiments/t3/exact_search/example_2
```

Alternatively `--matrix experiments/t3_ground_truth/example_1.txt` isolates the search from the letter reader. Use a separate `--out` directory for each experiment. The CLI writes `matrix.txt` and `exact_results.json`. Timing measures search only. `--source` currently accepts still images only; it assumes an upright rectified grid. Orientation, tolerant search, live tracking, and AR overlay are outside this patch.

## Validation

On the reconstructed earlier project patches (OpenCV 4.13.0), 54 tests passed, including 8 new exact-search tests. Both supplied upright images returned eight of nine requested words, with ROBOT absent; compare against the provided ground truth to confirm. Independent tests on the user's current checkout remain required.
