# T5.3 — Adaptive display pose smoothing

## API and ownership

Use one `DisplayPoseSmoother(PoseSmoothingConfig())` per solver stream.
Call `update(raw, timestamp=seconds)` with each original [T4 result](T5_HANDOFF.md).
The timestamp is optional and defaults to `perf_counter()`. For recordings
or synthetic sequences, pass finite seconds from one consistent clock.

```python
raw = solver.process_frame(frame)
overlay = renderer.render(raw)
display_result = smoother.update(raw)
display = project_and_composite(frame, overlay, display_result)
```

Only [T5.2 projection](T5_2_NOTES.md) consumes the display copy.
[T5.1 rendering](T5_1_NOTES.md) uses the raw result. The copy replaces
both homographies. All other fields, including tracker diagnostics,
`board_corners_xy`, paths and revisions, retain their original raw meanings.
Never pass the display copy back to tracking, recognition or quality gating.

## Algorithm and provisional defaults

Project the four canonical pixel centers at the board extremes in order
`(0,0), (w-1,0), (w-1,h-1), (0,h-1)` through the raw board-to-frame map.
The homography already includes orientation. Detector corner order is irrelevant.

Let `d` be the largest Euclidean distance from a raw corner to its previous
display position. Estimate projected pitch `p` by averaging the four raw
edge lengths divided by the corresponding column or row count.

| Configuration | Default | Meaning |
|---|---:|---|
| `min_alpha` | 0.20 | Minimum weight on the current measurement |
| `bypass_motion_cells` | 0.125 | At one eighth of a cell, use raw geometry immediately |
| `max_displacement_px` | 2.5 | Maximum allowed offset from any current raw corner |
| `max_gap_seconds` | 0.25 | Largest interval that retains history |

For `0 < d < p * bypass_motion_cells`, use one common weight for all corners.

```text
r = d / (p * bypass_motion_cells)
alpha = min_alpha + (1 - min_alpha) * r²
alpha = max(alpha, 1 - 0.99 * max_displacement_px / d)
display = alpha * raw + (1 - alpha) * previous_display
```

The 1% reserve allows for the float32 corner fit. OpenCV reconstructs the
display homography from the four correspondences. The final corner offsets
are checked again. A failed or excessive fit falls back to the current
validated raw pose. Zero motion and motion at or above the bypass threshold
use raw corners directly. All settings must be finite and positive, and
`min_alpha` cannot exceed 1.

### Validation and reset

- Both raw and fitted forward maps are normalized by their largest absolute
  entry. The four affine denominator values must have one sign and magnitude
  above `1e-10`. Require a convex projected quad of at least 1 px² and matrix
  condition number at most `1e12`. Recompute the inverse from the forward
  map and check its product against identity within `1e-7`. Canonical sides
  must match the grid and span 2–4096 pixels.
- Invalid geometry, tracking or trust loss, unresolved orientation and
  suspected or confirmed replacement clear corner history and return both
  display maps as `None`. T5.2 then shows the clean frame. Duplicate and
  out-of-order IDs behave the same way while retaining the highest seen ID.
- First valid frames, puzzle generation changes, orientation changes, new
  board or frame dimensions, backward time and excessive elapsed time start
  from raw geometry. `reset()` also forgets the frame ID. Ordinary motion,
  revision changes and temporary quality rejection alone preserve history.

## Synthetic evaluation

Windows, Python 3.12.10, OpenCV 4.14.0 and NumPy 2.5.5. Each sequence used
300 frames at timestamps `i/30` seconds, a 1280 × 720 frame and a 10-row,
12-column board with 48 px cells. The initial projected corners were
(340, 110), (905, 130), (925, 600), (320, 585). Independently add Gaussian
noise with standard deviation 0.8 px per coordinate using NumPy
`default_rng`, seed 53 for stationary and 54 for moving. The fixtures
`SCENE`, `moving_scene(i)` and `observation(i, corners)` are in
[the tests](../tests/test_pose_smoothing.py).

The moving sequence rotates and scales the initial quad about its mean,
then translates it. Each oscillation is a sine starting at phase zero.
Translation amplitudes are 100 px horizontally and 40 px vertically with
periods of 150 and 100 frames. Rotation amplitude is 8° over 120 frames.
Scale varies by ±8% over 180 frames.

| Measurement (px) | Stationary raw | Stationary display | Moving raw | Moving display |
|---|---:|---:|---:|---:|
| RMS error against true corners | 1.134 | 0.471 | 1.129 | 1.258 |
| RMS frame-to-frame displacement | 1.594 | 0.358 | 4.344 | 4.376 |
| Largest display offset from raw | — | 1.845 | — | 1.981 |

RMS uses squared Euclidean distances over all four corners and all frames
(299 adjacent pairs for displacement). Stationary error fell **58.45%**
and frame-to-frame displacement fell **77.54%**. During motion RMS error
increased **11.45%** due to lag. In a separate noiseless step test, an
(80, −35) px translation followed by a 15° rotation around (640, 360)
both reached the current raw pose on the first frame, within 0.0001 px.

The provisional bypass threshold favors responsiveness. A separate
comparison of the EMA equations used 360 frames for each combination of
pitches (20, 32, 48, 64, 96 px), horizontal speeds (0, 0.02, 0.05, 0.10,
0.20 cells/frame) and Gaussian coordinate noise (0.4, 0.8, 1.2 px standard
deviation, seed 42). Thresholds of 0.10, 0.125, 0.15, 0.20 and 0.25 cells
showed a tradeoff between stationary noise and motion lag. For the moving
sequence above, a 0.20-cell threshold gave 1.856 px RMS error.

### Isolated update timing

Prebuilt inputs, one 300-frame warm-up pass per sequence and five timed
passes with a reset between passes. Each distribution contains 1,500
`perf_counter_ns` measurements of `update` only.

| Sequence | Median (ms) | P90 (ms) |
|---|---:|---:|
| Stationary | 0.371 | 0.474 |
| Moving | 0.252 | 0.408 |

These measurements exclude capture, solving, rendering, warping and
display. The filter cannot correct systematic tracker drift or grid
detection errors. Its response depends on update rate. Real-camera
improvement and integrated FPS remain unmeasured.

## Verification

- `python -B -m unittest tests.test_pose_smoothing -v` passed all 17 tests.
- `python -B -m unittest discover -s tests -v` completed with 333 passes,
  one failure and zero errors out of 334 tests. The initial run was stopped
  for excessive runtime. The completed rerun used `OPENBLAS_NUM_THREADS=1`
  for that process only. The sole failure reproduced the supplied baseline
  in `test_tracking.TestPlanarGridTracker.test_arbitrary_in_plane_rotation_and_scaling`
  with 5.22795 px maximum corner error against a 3.5 px limit.
- A headless check ran the example below on both repository examples with
  simulated capture, keys and window calls. It verified the mode label,
  toggling, clean frames before trust, and cleanup on Q, Esc and window
  closure. Physical camera verification remains outstanding.

## Manual camera A/B test

Run this block from the repository root in PowerShell. Camera 0 requests
1280 × 720. Check the printed frame dimensions. Start with CLAHE and
sharpness threshold 100, then adjust for camera focus and lighting.
Press **S** to toggle smoothing and clear its history. Compare stationary
jitter, slow translation, quick rotation and loss/reacquisition. The label
indicates the selected mode. **Q**, **Esc** or closing the window exits.
The example saves no images or video.

```powershell
@'
import cv2

from ar_wordsearch.live_solver import LiveSolver, LiveSolverConfig
from ar_wordsearch.overlay import CanonicalOverlayRenderer
from ar_wordsearch.pose_smoothing import DisplayPoseSmoother
from ar_wordsearch.projection import project_and_composite
from ar_wordsearch.word_search import load_words

lighting = "clahe"  # Choose for this camera and its lighting.
solver = LiveSolver(
    load_words("words.txt"),
    config=LiveSolverConfig(
        sharpness_threshold=100,
        detection_interval_frames=6,
        track_recognition_interval_frames=12,
        lighting_strategy=lighting,
    ),
)
renderer = CanonicalOverlayRenderer()
smoother = DisplayPoseSmoother()
enabled = True
window = "T5.3 smoothing"
capture = cv2.VideoCapture(0)
try:
    if not capture.isOpened():
        raise RuntimeError("Cannot open camera 0")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    first = True
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError("Camera read failed")
        if first:
            print("Actual frame size", frame.shape[1], "x", frame.shape[0])
            first = False
        raw = solver.process_frame(frame)
        overlay = renderer.render(raw)
        pose = smoother.update(raw) if enabled else raw
        display = project_and_composite(frame, overlay, pose)
        label = "Smoothing ON" if enabled else "Smoothing OFF"
        for color, thickness in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
            cv2.putText(display, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, thickness, cv2.LINE_AA)
        cv2.imshow(window, display)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("s"), ord("S")):
            enabled = not enabled
            smoother.reset()
        try:
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break  # The window was already destroyed.
finally:
    capture.release()
    cv2.destroyAllWindows()
'@ | .\.venv_cv\Scripts\python.exe -B -
```
