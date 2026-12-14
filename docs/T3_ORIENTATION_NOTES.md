# T3.3 — Orientation Detection

## Scope
Additive module: `ar_wordsearch/orientation.py`, seven unittest methods in `tests/test_orientation.py`. No changes to T1, T2, the letter readers or the exact search engine. Requires the previously installed T3.4 exact-search patch. Classical CV only.

## Algorithm
1. Run existing T2 `inspect_cells` once on the input frame.
2. Rotate the clean final square-cell warp clockwise by 0, 90, 180, and 270 degrees using exact pixel permutations (no interpolation).
3. Rebuild the cell map for each rotation. Rectangular grids swap dimensions at 90/270 degrees. Cell centers in the input frame are preserved. If R maps old warp pixels to rotated pixels, H_new = R @ H and H_new_inverse = H_inverse @ inverse(R). Pixel coordinates are x,y; cell indices are zero-based row,col.
4. Re-read the glyphs with `FeatureLetterReader(hole_weight=.05, aspect_weight=0.)` for each orientation and use the existing eight-direction `search_words` engine.
5. Count distinct requested words found exactly (not total occurrences). Choose the largest count. Mean similarity confidence and then smallest angle provide a deterministic provisional ordering on ties. A tie or zero words always sets `resolved=False`; downstream AR should not treat that orientation as confirmed.
6. Return selected readings (including top-three candidates), exact matches, all trials, and geometry. No tolerant search here.

## CLI (PowerShell)
From repository root, with the venv activated:

```powershell
python -m unittest discover -s tests -v
python -m ar_wordsearch.orientation --source examples/example_1.png --words words.txt --out experiments/t3/orientation/example_1/rot_0
python -m ar_wordsearch.orientation --source examples/example_2.jpg --words words.txt --rotate-input 90 --out experiments/t3/orientation/example_2/rot_90
```

For full input rotation validation (8 runs):

```powershell
foreach ($image in @('example_1.png','example_2.jpg')) {
    $name = [System.IO.Path]::GetFileNameWithoutExtension($image)
    foreach ($angle in @(0,90,180,270)) {
        python -m ar_wordsearch.orientation --source "examples/$image" --words words.txt --rotate-input $angle --out "experiments/t3/orientation/$name/rot_$angle"
        if ($LASTEXITCODE -ne 0) { throw "Orientation run failed: $image $angle" }
    }
}
```

`--rotate-input` rotates the full input frame before T2, for reproducible tests. For actual photos omit it. Selected angle is the clockwise correction relative to the detected warp, not necessarily a physical camera pose. Frame centers are relative to the frame actually processed (including synthetic input rotation, if enabled).

## Outputs
- `orientation_results.json`: trial scores, selected angle, resolved flag, tie reason, timings, homographies, exact matches and their original warp cell indices / input-frame center coordinates.
- `matrix.txt`: selected letter grid.
- `readings.json`: selected top-three candidates and similarity confidence for each cell, for T3.5.
- `warp_000.png`, `warp_090.png`, `warp_180.png`, `warp_270.png`: clean rotated images.

## Local validation (reconstructed repository, OpenCV 4.13.0)
61 tests passed (54 old + 7 new). In the test that rotates an already rectified warp, both examples retained all 8 present words at every angle. Separate full-image rotation experiments before T2 resolved all eight orientations correctly: example 1 found 8/9 at every angle; example 2 found 8/9 at 0 and 180, 7/9 at 90 and 270 (EDGE missed). ROBOT was absent and rejected throughout. These are local results, not a guarantee on other photos or on the user's Windows environment.

The four-way recognition pass is an initialization/recovery operation, not proof of final real-time FPS. Tracking and AR integration are still pending. Similarity confidence is not a calibrated probability.

## AI_LOG suggestion
Record that AI helped draft the rotation module, geometry mapping and tests; the student should review the formulas, execute the tests locally, and record the observed results and limitations. Do not claim the full-image runs or final frame-rate test were performed on the student device until verified.
