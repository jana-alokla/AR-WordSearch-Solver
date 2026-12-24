# T5.4 - Current frame cell visibility

## Runtime contract

[LiveSolver](../ar_wordsearch/live_solver.py) computes visibility immediately
after rectifying the current BGR frame. A read-only boolean grid travels
with the `LiveFrameResult` as `occluded_cells`. True means covered. Rows
and columns follow the same clockwise correction as `canonical_paths`.
The grid is cleared on entry to each frame and remains available during
temporary recognition quality rejection when the pose is still trusted.
The display status is `invalid_result`, `clear` or `foreground`.

The application requests grid detection on every frame, with a CLAHE retry
if the normal detector finds no corners. It retains valid tracking during
a missed detection. Optical flow uses local contrast centered around
mid-gray with a 31 x 31 mean and 15 x 15 tracking patches. The tracker uses
consecutive frames for motion. Occlusion needs only the current warp.
A detected pose within 0.75 pixels of the tracked corners confirms the
track without selecting a new set of features.

## Fast movement

The solver runs scheduled detection before optical flow. Matching grid
dimensions and cyclically aligned corners give Lucas-Kanade a starting
position on the current grid. If detection misses the outline, the tracker
estimates translation at several rotations from consecutive reduced frames
using phase correlation. These estimates only guide the search. Flow must
pass the round-trip, inlier, spatial coverage and projection checks before
the app can reuse a solution. During motion greater than a quarter cell
per frame the tracker follows the print and delays border corrections.
Tracking loss still suppresses projection until a valid solution returns.

## How a cell is classified

[detect_occluded_cells](../ar_wordsearch/occlusion.py) resamples the board to
32 pixels per cell. It estimates the paper chroma from this image, excluding
the darkest fifth of sampled pixels. A combined absolute Cr and Cb difference
of at least 23 levels followed by a 5 x 5 opening supplies the color mask.
Adaptive Gaussian thresholding (31 pixels, offset 10) separates ink and
background. A second threshold with offset 20 checks long strokes and
solid fill to avoid treating motion streaks as pens. The outer four pixels
are ignored for color, missing-letter and junction checks.
For long dark marks only, the detector trims the outer third of the outermost
cells before finding connected components. This separates a bowed printed
border from an object crossing into the grid. A thin dark object entirely
inside that margin can be missed.
A cell is covered when any of the following hold.

- Colored area covers at least 2.5% of the cell.
- At least 2% is part of an ink component spanning a full cell or a
  thick mark at an internal junction.
- Ink coverage inside the three-pixel inset is below 0.9% or above 46%.

These thresholds assume a printed letter in each cell. Large shadows,
reflections that remove print, colored paper and strong curvature can
still cause errors. Very small marks, a pen aligned with a letter, or a
pale object partly covering a letter may go undetected. The geometry is
a single planar homography.

## Reading and drawing

On eligible frames the app reads letters using CLAHE and replaces covered
readings with unknowns before letter voting and puzzle checks. Voting still
uses five eligible observations. The committed matrix retains established
letters through unreliable reads. Live puzzle changes require distributed
differences in reliable letters on three separate eligible reads. The
older fingerprint API is retained for offline T4 benchmarks.

Each protected render starts on transparent BGRA. Coverage of every path
is clipped before color blending. The projected layer is also clipped to
the measured cell boundaries before compositing, so smoothing and linear
interpolation cannot paint over a covered cell.

```python
from ar_wordsearch.overlay import CanonicalOverlayRenderer
from ar_wordsearch.pose_smoothing import DisplayPoseSmoother
from ar_wordsearch.projection import project_and_composite, project_occluded_cells

renderer = CanonicalOverlayRenderer()
smoother = DisplayPoseSmoother()
for frame in frames:
    raw = solver.process_frame(frame)
    layer = renderer.render(raw)
    display = project_and_composite(
        frame, layer, smoother.update(raw), blocked_pixels=project_occluded_cells(raw)
    )
```

## Verification

Run `python -B -m unittest tests.test_occlusion tests.test_live_solver tests.test_application -v`.
The tests cover stationary hands and pens, shadows, gradients, mild bends,
a rotated board, repeated coverage across a full voting window, projected
boundaries and immediate restoration. Prior pixel-level metrics from the
reference-based implementation at commit `511c750` describe a different
output and do not measure this detector.

Run `python -m ar_wordsearch --source 0` for a camera check. Use **M** to
inspect covered cells, **O** to compare display protection and **P** to
save the original frame, display and current cell indices. The protected
display starts automatically and recovers after tracking returns.
