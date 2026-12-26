# T5.4 - Current frame visibility for OCR and drawing

## Runtime contract

[LiveSolver](../ar_wordsearch/live_solver.py) computes visibility immediately
after rectifying the current BGR frame. A read-only boolean grid travels
with the `LiveFrameResult` as `occluded_cells`. True excludes the cell from OCR
voting. The read-only `occluded_pixels` mask maps the detected object inside
the board for display. A clear board needs no pixel buffer. Rows
and columns follow the same clockwise correction as `canonical_paths`.
The grid is cleared on entry to each frame and remains available during
temporary recognition quality rejection when the pose is still trusted.
The display status is `invalid_result`, `clear` or `foreground`.

The application requests full detection during acquisition and every fourth
frame in TRACK. Full detection retries with CLAHE when necessary. Between
checks the current outline at up to 320 pixels wide seeds flow. Failed flow
triggers full detection on the same frame. The app retains valid tracking during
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
using phase correlation. Large movements are compensated before measuring
residual flow at half resolution. Strong directional blur differences trigger
averaging on the sharper tracking input. The original frame still supplies
the board warp, reads and mask. These estimates only guide the search. Flow must
pass the round-trip, inlier, spatial coverage and projection checks before
the app can reuse a solution. During motion greater than a quarter cell
per frame the tracker follows the print and delays border corrections.
Tracking loss still suppresses projection until a valid solution returns.

## How a cell is classified

[detect_occlusion](../ar_wordsearch/occlusion.py) resamples the board to
32 pixels per cell. It estimates paper chroma from the current image, excluding
the darkest fifth of sampled pixels. If the estimated Cr minus Cb exceeds
that of the brightest quarter by at least 18 levels, the brighter sample
supplies the paper color. This limits bias from a large hand. A combined
absolute Cr and Cb difference of at least 23 levels followed by a 5 x 5
opening detects strongly colored objects.

For shaded fingers, the detector also looks for regions warmer than the
bright paper sample by at least 7 levels in Cr minus Cb and 2 in Cr.
The local 5 x 5 peak brightness must be more than 12 levels below the
bright sample median to reject ink on tinted paper. A 5 x 5 closing and
11 x 11 opening retain broad areas. For each connected region, the detector
checks for an abrupt color change across a quarter cell and for gaps in
the printed strokes. A gradual warm tint over visible letters is treated as
lighting. Strongly saturated marks are preserved even in those regions.
The remaining regions are merged with the color mask and small gaps are
closed. Enclosed holes smaller than one cell are filled to keep highlights
off pale nails.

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
- At least 2% belongs to a long ink component or a thick junction mark
  with luminance below half the local maximum.
- Ink coverage inside the three-pixel inset is below 0.9% or above 46%.

These thresholds assume a printed letter in each cell. Large shadows,
reflections that remove print, colored paper and strong curvature can
still cause errors. Very small marks, a pen aligned with a letter, or a
pale object partly covering a letter may go undetected. The geometry is
a single planar homography.

## Reading and drawing

After the initial vote, the app requests a new read every four frames as
quality permits. Suspected replacements request verification immediately
on the next eligible frame. The app uses CLAHE and replaces covered
readings with unknowns before letter voting and puzzle checks. Voting still
uses five eligible observations. The committed matrix retains established
letters through unreliable reads. Live puzzle changes require distributed
differences in reliable letters on three separate eligible reads. The
older fingerprint API is retained for offline T4 benchmarks.

The foreground mask follows color regions and dark strokes. An opening along
the fitted pen axis separates attached letter strokes. A one-sample dilation
covers uncertain edges. A blank interior or solid fill without a usable
outline can still suppress a whole cell. Each protected render starts on
transparent BGRA. Every path is clipped before color blending and again
after projection using the measured pose. The application caps display
smoothing offsets at 1.5 pixels. The projection only warps the board region.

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
inspect the foreground in red, **O** to compare display protection and **P** to
save the original frame, display and current cell indices. The protected
display starts automatically and recovers after tracking returns.
