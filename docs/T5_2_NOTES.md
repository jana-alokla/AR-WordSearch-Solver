# T5.2 — Perspective projection and compositing

## Public API

```python
from ar_wordsearch.projection import project_and_composite

result = solver.process_frame(frame)
overlay = renderer.render(result)
display = project_and_composite(frame, overlay, result, mirror=False)
```

Use the original BGR frame, its [T4 result](T5_HANDOFF.md) and the
[T5.1 overlay](T5_1_NOTES.md) for that result. The function returns an
independent `uint8` BGR image with the frame's dimensions. It keeps no
projected data. The caller must pair the inputs correctly because a BGRA
array alone carries no puzzle generation or revision.

## Projection and blending

- Each call uses the current `board_to_frame_homography` directly. It
  already accounts for orientation. `cv2.warpPerspective` maps all four
  channels together with linear interpolation and a transparent zero
  border. The output size is the actual frame width and height.
- The matrix is normalized by its largest absolute coefficient before
  checking numerical rank and the projective denominator. The denominator
  is affine in board coordinates. Its values at the four pixel-center
  corners must all exceed `1e-10` or all be below `-1e-10`. This excludes
  crossings and near-zero denominators anywhere on the board, permits
  either homogeneous sign and allows off-screen corners.
- OpenCV can sample source pixel (0, 0) where the inverse mapping reaches
  infinity outside the projected board. For a perspective warp with a
  nontransparent origin, a temporary transparent top and left border and
  matching coordinate offset prevent a spurious stripe.
- For projected alpha byte `A`, blend as
  `warped_bgr + frame_bgr * (255 - A) / 255`. Color is already premultiplied.
  OpenCV rounds the scaled background and adds the integer color with
  saturation. This matches rounding the sum, since the divisor 255 cannot
  produce a half-integer from an integer numerator. Blending is limited to
  the bounding rectangle of nonzero alpha. Optional horizontal mirroring
  applies last, including on clean frames.

## Invalid inputs and trust

Malformed or empty image arrays raise `ValueError`. The frame must be
three-channel BGR and the optional overlay four-channel BGRA, both `uint8`.
For a drawable result, a color byte greater than its alpha also raises
`ValueError`. A nonboolean mirror option raises `TypeError`.

A missing overlay, invalid tracking, untrusted results, unresolved or invalid
orientation, or suspected or confirmed replacement yields a clean frame.
The same fallback applies to missing or inconsistent dimensions and missing,
nonfinite, singular or unsafe mappings. All five canonical dimensions must
be present and agree with the overlay. The result's image dimensions must
match the actual frame. A temporary recognition-quality rejection alone
does not hide trusted content.

## Verification and performance

Windows, Python 3.12.10, OpenCV 4.14.0 and NumPy 2.5.5 in `.venv_cv`.

- All 18 projection tests passed, including comparison with a floating-point
  reference for every pair of background and alpha bytes.
- Full suite of 317 tests had 316 passes, one failure and zero errors. The
  existing `test_tracking.TestPlanarGridTracker.test_arbitrary_in_plane_rotation_and_scaling`
  reproduced the baseline 5.22795 px maximum corner error against a 3.5 px limit.
- The example below ran headlessly with simulated camera and window calls
  using both repository examples. It showed clean frames before trust and
  changed pixels after trust. Simulated Q, Esc and window closure reached
  cleanup. Physical camera alignment and readability remain unverified.

### Isolated projection and compositing at 1280 × 720

Inputs were prepared outside the timed calls. Each case used a seeded
synthetic BGR frame, a cached T5.1 overlay at 64 px per cell with seven
exact paths and one uncertain path, and a perspective mapping to frame
corners (350, 64), (915, 85), (964, 662), (309, 625) in clockwise order.
After 20 warm-up calls, 101 calls per case were timed with
`perf_counter_ns` and summarized with NumPy percentiles. Timings include
validation, warp, output copy and blending with mirroring off.

| Board | Overlay pixels | Median (ms) | P90 (ms) |
|---|---|---:|---:|
| 10 × 10 | 640 × 640 | 4.715 | 5.014 |
| 12 × 12 | 768 × 768 | 5.283 | 5.796 |
| 16 × 16 | 1024 × 1024 | 6.550 | 7.335 |

These local measurements exclude capture, solving, canonical rendering and
display. Integrated camera FPS is unmeasured. Projection follows the current
planar estimate directly, so tracking jitter is visible and foreground
objects do not mask the overlay.

## Manual camera validation

Paste this block into PowerShell from the repository root. It requests
1280 × 720 on camera 0 and prints the actual dimensions. Start with CLAHE
and a sharpness threshold of 100. Tune them for the camera, lighting, focus
and distance. Supported lighting strategies are `clahe`, `none`,
`background` and `adaptive`. The example saves no images or video.

```powershell
@'
import cv2

from ar_wordsearch.live_solver import LiveSolver, LiveSolverConfig
from ar_wordsearch.overlay import CanonicalOverlayRenderer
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
window = "T5.2 projection"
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
        result = solver.process_frame(frame)
        overlay = renderer.render(result)
        display = project_and_composite(frame, overlay, result, mirror=False)
        cv2.imshow(window, display)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
            break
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

Check that strokes follow the letters during translation, tilt and rotation.
Move the board out of view to check that tracking loss clears the display,
then reacquire it. Repeat with `mirror=True` to check alignment after flipping.
Press Q or Esc, or close the window to exit.
