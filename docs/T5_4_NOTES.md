# T5.4 — Classical occlusion-aware AR rendering

A fixed view of a clear board lets us compare the same printed locations as
the camera moves. This detects visible changes in appearance. It cannot
infer depth or recover what was hidden at enrollment.

## Contract

Use one `BoardOcclusionDetector(OcclusionConfig())` per solver stream.
Feed every original, unmirrored BGR frame and its **raw** [LiveFrameResult](T5_HANDOFF.md)
in order, including invalid frames and frames with protection switched off.
An image array cannot prove its own provenance. Keep any annotated image
and the [display pose](T5_3_NOTES.md) out of both detector calls.

- `capture_reference(frame, raw_result) -> bool` is the only enrollment
  operation. The operator must first uncover the entire board. All four
  canonical corners must be in frame and the current quality result, when
  supplied, must allow recognition. A failed view or quality check leaves
  a still-compatible reference intact. A successful capture replaces it.
- `update(frame, raw_result) -> OcclusionResult` returns the status and
  current camera-space mask. It never learns from incoming objects.
- `reference_available` reports whether a reference is stored. `reset()`
  forgets it. Reset when switching streams. The detector stores one Y
  image, its local-contrast image, one edge map and two three-channel bounds
  at up to 384 × 384, at most 1,327,104 pixel bytes. It also stores up to
  220 float32 feature locations and their surrounding paper levels
  (2,640 bytes). It stores no camera frames or projected masks.
- `apply_occlusion(frame, ar_display, mask)` returns a fresh BGR image.
  Pass the unmirrored [T5.2 output](T5_2_NOTES.md). A missing mask returns
  a clean camera copy. A zero mask preserves AR. Mirror only the final
  image. Malformed image inputs raise `ValueError`.

| Status | Mask | Meaning |
|---|---|---|
| `clear` | All zero | Valid comparison without detected foreground |
| `foreground` | Binary | Restore original camera pixels at 255 |
| `invalid_result` | None | Missing trust, invalid geometry or replacement |
| `no_reference` | None | Valid result awaiting explicit enrollment |
| `insufficient_view` | None | Less than 25% of the comparison grid visible |
| `excessive_change` | None | More than 60% of valid samples masked |

The last two conditions withhold protected AR for that frame and retain
the fixed reference while tracking and trust hold. Tracking or trust loss,
suspected or confirmed replacement, unresolved or changed orientation,
invalid geometry, puzzle generation changes or changed canonical rows,
columns or cell size discard it. Returning to the old context cannot recover
it. Pose changes, word revisions and temporary quality rejection alone
preserve it. The detector never writes to the overlay cache or solver.

## Comparison and projection

1. Reuse T5.3's internal `_board_corners` and `_pose` validation on the raw
   forward map, including dimension consistency, denominator, conditioning
   and convexity checks. Match the actual frame size. Reject an edge below
   16 camera pixels or quad area divided by longest edge below 16 px to
   exclude tiny or nearly collapsed views. The forward map already
   includes orientation. Scale it to map the extreme comparison pixel
   centers to the extreme canonical centers. Limit the long side to 384
   pixels without upsampling and round the short side proportionally.
2. Sample BGR with linear inverse-map warping. For clipped boards warp an
   all-255 support plane identically with a zero border. Only 255 samples
   participate in exposure estimation and foreground evidence. Exclude
   invalid samples again after morphology.
3. Convert to OpenCV 8-bit YCrCb. Subtract the median visible current-minus-
   reference Y difference from current Y with saturation only if its
   magnitude is at most 40. Larger offsets can indicate a major foreground
   change. Estimate registration from the original rectified luminance,
   which retains the highlight levels used for texture normalization.
   Apply the global exposure offset to the sampled paper levels before
   calculating local residual offsets. The stored reference stays fixed.
4. For each channel measure distance outside its reference 3 × 3 local
   minimum-to-maximum interval. This allows one comparison pixel of
   displacement near print. Flag Y residual above 48 or either chroma
   residual above 22. These provisional `luminance_threshold` and
   `chroma_threshold` defaults tolerate moderate neutral shadows while
   retaining color changes on similarly bright surfaces. Both accept
   integers from 1 through 255.
5. Also check for disappearing print. At enrollment mark pixels where
   the 3 × 3 luminance range (morphological gradient) exceeds 80. For each
   such edge, require a fully visible 7 × 7 current neighborhood with a
   luminance range below 24. This wider window tolerates small edge shifts.
   At least six missing edge pixels in a 5 × 5 patch make its center a
   seed (mean of 0/255 samples above 60). Use the original Y values for
   these ranges to avoid clipping from exposure correction.
6. Grow only near those seeds, up to half a comparison cell horizontally
   and vertically, rounded down and capped at 16 px. Within this distance
   accept seeds or pixels with any compensated channel residual above 6.
   Require a fully visible 3 × 3 local luminance range below 48 so growth
   can approach a boundary while avoiding surviving print. Union this
   evidence with the original appearance mask. Without seeds there is no
   extra growth. The public appearance thresholds still control step 4.
7. Open with a 3 × 3 cross to remove small edge fragments. Close with a
   9 × 9 square to bridge gaps over dark print, then dilate once with
   the cross for boundary coverage. This can hide some adjacent stroke.
   Remove isolated components that span less than one cell width and have
   an area below 0.6 times the squared enrollment radius, unless at least
   three pixels show a strong chroma change or new darkness away from
   printed edges.
8. Warp the binary mask back with nearest-neighbor sampling and the same
   raw map. A zero top and left border with the coordinate offset corrected
   protects against OpenCV sampling the origin at projective infinity.
   Copy original pixels over the display wherever the mask is 255. For
   optional intermediate mask bytes `m`, round
   `(m * frame + (255 - m) * ar_display) / 255` per channel.

## Synthetic evaluation

Windows, Python 3.12.10, OpenCV 4.14.0, NumPy 2.5.5. The deterministic
[fixtures](../tests/test_occlusion.py) use 1280 × 720 frames, a 10 × 12
board with 48 px cells, and a 384 × 320 comparison grid. Enroll the
`SCENE` view with `observation(0)`. Test `scene(observation(1, TILT), kind)`.
The fixture projects independent opaque labels to the camera before
painting foreground pixels. The tilted board spans 310,211 camera pixels.
Coverage divides true foreground by board area. Precision and recall
divide intersection by predicted and true area respectively. IoU divides
intersection by union. Scores use the entire camera mask including spill.

### Registration correction for moving and mildly curved paper

The original appearance comparison can mistake displaced printed letters
for foreground and cut holes into otherwise valid AR strokes. The
detector stores up to 220 Shi–Tomasi points from the clear reference
and tracks them with Lucas–Kanade optical flow. Subtract a 21 × 21
local mean from both luminance images. In bright neighborhoods, interpolate
from the centered luminance to contrast-normalized detail as the local
maximum rises from 220 to 246. Limit the amplification in flat regions with
a minimum denominator of 32 levels. This normalization applies to feature
matching. Keep only the successful forward/backward
matches with a round-trip error below 0.7 comparison pixels, patch
error below 22, and displacement at most 18 comparison pixels or 1.15
times the enrollment radius, whichever is smaller. Require 12 reliable
matches. Skip the correction when fewer than six matches indicate motion
above 0.75 pixels and fewer than six indicate a luminance change of at
least 12 levels.

Fit a current-to-reference homography with RANSAC and a 1.3 pixel
threshold. If fewer than half the matches agree, the fit is invalid,
or its projected corner displacement exceeds 1.5 times the allowed
displacement, use the median translation. On a 12 × 16 control grid,
replace the global displacement with a local median from the nearest
eight matches where at least six are within 55 comparison pixels and
the median spread is below 5.5 pixels. Require agreement with the
global estimate within one maximum displacement and cap the
final displacement magnitude. At the same matches, compare the brightest
paper level in an 11 × 11 neighborhood. Interpolate the median local
difference when nearby levels agree within 14 levels of median absolute
deviation and the median correction is at most 85 levels in magnitude.
Use that correction in the luminance comparison and exclude samples
outside the aligned reference. The correction is local to the occlusion
comparison.

The following comparisons ran before and after the first registration change
on the same deterministic scene and truth masks. The percentage is the
area falsely masked on a clear board divided by the true board area.

| Clear-board condition | Before | After |
|---|---:|---:|
| Camera-space pose offset (4, −4) px | 12.434% | 0% |
| Camera-space pose offset (8, −8) px | 54.970% | 0% |
| One corner offset (12, −12) px | 26.507% | 0% |
| Smooth local print displacement, amplitude 6 canonical px | 7.201% | 0% |
| Smooth local print displacement, amplitude 9 canonical px | 21.246% | 0.078% |
| Smooth local print displacement, amplitude 12 canonical px | 28.780% | 1.043% |

With an (8, −8) px pose offset, weak-object mask IoU increased from 0.046
to 0.912 and dark-pen IoU from 0.040 to 0.816. With local print displacement
of 9 canonical px, the weak-object and pen IoUs were 0.895 and 0.768,
respectively. The original occlusion tests pass alongside the three new
registration regression tests. Strong deformation can still exceed the
bounded alignment range, and the final geometric overlay remains dependent
on T4's planar board model.

An additional headless check fitted each repository example image inside
a 1280 × 720 frame, enrolled after the real LiveSolver trusted its eight
word paths, and deliberately shifted the supplied display geometry by
(4, −4) and (8, −8) camera pixels. In example 1, the masked fractions
of visible stroke pixels went from 34.69% and 45.49% to 0%. In example 2
they went from 50.51% and 66.72% to 0%. Both revised masks reported
`clear`. These are controlled example-image and synthetic tests.

All 90 focused T5 tests passed. Full discovery ran 371 tests with
370 passes and the same pre-T5 tracking failure documented below.

### Combined deformation and uneven illumination

The local-contrast flow and paper-level correction were evaluated with a
smooth brightness gradient applied before projecting the deformed test
page. A gradient of 65 levels darkens the brightest paper pixels by up to
65 gray levels. The original registration correction served as the
baseline in this comparison.

| Clear-board condition | First registration | With illumination correction |
|---|---:|---:|
| 9 canonical px of local displacement and a 65-level gradient | 28.09% | 0.035% |
| 15 canonical px of local displacement and a 40-level gradient | 17.82% | 0.47% |
| 20 canonical px of local displacement and a 40-level gradient | Excessive change | 4.46% |

At 9 canonical pixels and a 65-level gradient, recall was 99.3% on
the weak rectangle, 99.8% on the rounded strip, and 90.0% on the
dark pen. IoU was 0.896, 0.794 and 0.772, respectively. All 90 T5 tests
passed, including the combined deformation and illumination case.
Severe shading or bends can still produce false masks. These figures
come from controlled synthetic scenes.

### Local reflection

A smooth white reflection was blended into the deformed page before
projection. At 9 canonical pixels of local displacement and 70% peak
reflection opacity, false masking fell from 4.479% to 0.280%. The dark
pen, pale ellipse, and rounded strip retained 93.0%, 99.6%, and 99.8%
recall. The respective IoUs were 0.684, 0.953, and 0.880. At 15 canonical
pixels of local displacement, false masking fell from 7.763% to 0.764%.
The synthetic regression checks both the uncovered grid and the three
objects. Saturated reflections that erase printed detail can still
prevent reliable matching.

The connected-component filter reduced the remaining 0.280% false mask
to 0% in the 9-pixel reflection case. The composite preserved every stroke
pixel in the uncovered frame. An additional test preserved the full
ground-truth coverage of a short dark pen and a compact colored mark.
Very small neutral objects with weak differences near printed ink are
still difficult to distinguish from registration residuals.

### Strong illumination across the page

On the deformed page with nine canonical pixels of displacement, a
uniform white blend at 70% opacity reduced the print contrast across the
frame. Using the original luminance for highlight-aware registration
reduced false masking from 19.063% to 0.678%. The dark pen retained
95.4% recall. At 85% white blend, false masking fell from 26.059%
to 1.231%. All 93 focused T5 tests passed. The experiment retains some
print contrast. If a lamp washes out the letters completely, move it
to the side or soften the light, then capture a new clear reference
after the exposure settles.

### Before and after adding missing-edge evidence

The original reference, projection and restoration tests passed before
the change. A smooth object can fall inside the paper's appearance bounds
and leave only isolated changes on the ink, many removed by opening.
This reproduced the reported symptom synthetically. The physical cause
remains unconfirmed. Both versions ran on the same fixtures at 48/22.
Each pair below shows **original → revised**.

| Object | Coverage | Precision | Recall | IoU |
|---|---:|---:|---:|---:|
| Weak rectangle | 2.613% | 0.97211 → 0.91185 | 0.03010 → 0.99914 | 0.03007 → 0.91114 |
| Noisy rounded strip | 3.650% | 1.00000 → 0.93358 | 0.03665 → 0.99558 | 0.03665 → 0.92973 |
| Paper-like gray ellipse | 14.876% | 0.99915 → 0.98158 | 0.07645 → 0.99428 | 0.07645 → 0.97607 |
| Dark diagonal pen | 2.385% | 0.84971 → 0.85282 | 0.88715 → 0.92959 | 0.76682 → 0.80107 |
| Strong rectangle | 2.613% | 0.92019 → 0.92019 | 0.99975 → 0.99975 | 0.91998 → 0.91998 |
| Colored ellipse | 14.876% | 0.97143 → 0.96860 | 1.00000 → 1.00000 | 0.97143 → 0.96860 |
| Large ellipse | 41.636% | 0.98539 → 0.98539 | 0.99998 → 0.99998 | 0.98537 → 0.98537 |

The weak rectangle and rounded strip use BGR (175, 192, 218) over
(220, 220, 220) paper. The strip adds Gaussian channel noise with
standard deviation 5 and seed 54. The gray ellipse uses (210, 210, 210).

The 82.947% dark occluder triggered `excessive_change`. With no mask
returned, precision, recall and IoU are undefined for that case.

### False positives on clear boards

Offsets shift the supplied quad by (d, −d) camera pixels while the image
stays fixed. Brightness changes use saturating BGR addition. Percentages
divide all flagged camera pixels by true visible board area. Both versions
produced the same counts in these cases.

| Condition | Flagged pixels | Area |
|---|---:|---:|
| Unchanged or clean perspective change | 0 | 0% |
| Global −40 or +32 levels | 0 | 0% |
| Local −38 shadow | 0 | 0% |
| Partially off-screen, tilted 490 px left | 0 of 215,077 | 0% |
| d = 1, with or without +32 | 16 | 0.00516% |
| d = 2 | 595 | 0.19180% |
| d = 3 | 12,316 | 3.97020% |
| d = 4 | 38,573 | 12.43444% |

### Compositing correctness

At the TILT pose, count pixels inside true foreground where the T5.2
output differs from the original camera image. Compare how many remain
altered after masking. For the weak rectangle this fell from 1,243 to 0
of 1,290. For the noisy rounded strip it fell from 1,425 to 26 of 1,549.
The gray ellipse clipped only the end of the word and still leaked 57
of 76 pixels, down from 76. High overall recall cannot guarantee coverage
at a specific boundary.

With a 3 px horizontal move, T5.3 smoothing and the T5.1 CATS overlay,
the rectangle covered 1,096 altered stroke pixels. All 1,096 returned
to their exact camera values. Dilation and boundary sampling also hid
80 uncovered stroke pixels. All 3,591 stroke pixels outside the mask
remained unchanged. The soft-mask test checks all 256 weights separately.

A headless run of LiveSolver on each repository example used a synthetic
47 × 123 px rectangle centered on the middle changed pixel in scan order.
Its BGR value was the local per-channel 90th percentile minus (45, 28, 2).
Across three successive frames, residual stroke pixels on the object
fell from 4,006 to 0 of 4,100 on example 1 and from 1,127 to 85 of 1,216
on example 2. Both returned to `clear` after removal. A separate run
of the camera block with simulated capture, keys and window calls checked
enrollment, toggles, the initial clean view and cleanup for Q, Esc and
window closure.

### Isolated update latency

Both implementations ran in the same process, alternating call order on
each pair of identical prebuilt inputs. OpenCV reported 20 threads.
Each cell gives median / P90 milliseconds for 201 `perf_counter_ns`
measurements after 20 warm-ups per case per version. Timings cover
`update` through camera mask creation. They exclude enrollment, capture,
solving, overlay rendering, display pose, T5.2, restoration and window I/O.

| Input | Original ms | Revised ms |
|---|---:|---:|
| Clean | 4.778 / 5.529 | 5.225 / 6.030 |
| Moderate shadow | 4.358 / 5.122 | 4.587 / 5.547 |
| Weak rectangle | 7.254 / 8.362 | 8.154 / 9.333 |
| Noisy rounded strip | 5.690 / 6.582 | 6.432 / 7.627 |
| Dark pen | 5.680 / 6.572 | 6.514 / 7.575 |
| Gray ellipse | 5.600 / 6.883 | 6.501 / 7.710 |

### Verification

The original 14 tests passed before the change. All 18 targeted tests
passed afterward. Full discovery with `OPENBLAS_NUM_THREADS=1` for that
process ran 352 tests with 351 passes, one failure and zero errors.
The sole failure matched the supplied baseline in
`test_tracking.TestPlanarGridTracker.test_arbitrary_in_plane_rotation_and_scaling`.
Maximum corner error was 5.22795 px against the existing 3.5 px limit.

### Limitations

These are synthetic occlusions. A perfectly paper-colored rectangle
(BGR 220, 220, 220) gave only 22.75% recall, up from 6.17%. A smooth
object covering blank paper can lack any reliable seeds. Highly textured
objects can retain enough contrast to defeat the missing-edge test.
The detector can overmask nearby surfaces, especially with severe blur.
Gaussian blur with sigma 3.5 camera pixels produced 0.033% false positives
in both versions. At sigma 5 the rate rose from 1.49% to 6.68%.
Strong shadows, glare, curled paper and registration drift can cause
errors. Re-enroll after lasting lighting changes. Physical finger coverage,
camera alignment and integrated frame rate remain unverified.

## Manual camera A/B test

From the repository root, paste this whole block in PowerShell. Camera 0
requests 1280 × 720 and prints the actual dimensions. Start with sharpness
100 and CLAHE. Keep the whole board steady, sharp and **unobstructed**.
Wait for `no_reference` and press **B**. A rejected capture prints a
message. Wait for a stable, clear view and retry. No images or video are saved.

```powershell
@'
import cv2

from ar_wordsearch.live_solver import LiveSolver, LiveSolverConfig
from ar_wordsearch.occlusion import BoardOcclusionDetector, apply_occlusion
from ar_wordsearch.overlay import CanonicalOverlayRenderer
from ar_wordsearch.pose_smoothing import DisplayPoseSmoother
from ar_wordsearch.projection import project_and_composite
from ar_wordsearch.word_search import load_words

solver = LiveSolver(load_words("words.txt"), config=LiveSolverConfig(
    sharpness_threshold=100, lighting_strategy="clahe",
))
renderer = CanonicalOverlayRenderer()
smoother = DisplayPoseSmoother()
detector = BoardOcclusionDetector()
protect = smooth = True
show_mask = False
window = "T5.4 occlusion"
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
            print("Actual size", frame.shape[1], "x", frame.shape[0])
            first = False
        raw = solver.process_frame(frame)
        finding = detector.update(frame, raw)
        overlay = renderer.render(raw)
        pose = smoother.update(raw) if smooth else raw
        ar = project_and_composite(frame, overlay, pose, mirror=False)
        display = apply_occlusion(frame, ar, finding.mask) if protect else ar
        if show_mask and finding.mask is not None:
            display[finding.mask != 0] = (0, 0, 255)
        label = "Ref " + ("ready" if detector.reference_available else "none")
        label += " | " + finding.status
        label += " | " + ("Protected" if protect else "UNPROTECTED")
        label += " | " + ("Smooth" if smooth else "Raw")
        if show_mask:
            label += " | Mask"
        for color, thickness in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
            cv2.putText(display, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, thickness, cv2.LINE_AA)
        cv2.imshow(window, display)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("b"), ord("B")):
            saved = detector.capture_reference(frame, raw)
            print("Reference captured" if saved else "Capture rejected")
        elif key in (ord("o"), ord("O")):
            protect = not protect
        elif key in (ord("s"), ord("S")):
            smooth = not smooth
            smoother.reset()
        elif key in (ord("m"), ord("M")):
            show_mask = not show_mask
        try:
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
finally:
    capture.release()
    cv2.destroyAllWindows()
'@ | .\.venv_cv\Scripts\python.exe -B -
```

- Move a hand, then a pen, across highlighted words. Hold each still,
  move it again and remove it. Compare protected and unprotected views
  with **O**. Protection starts on. The unprotected view bypasses only
  the final mask and keeps tracking and reference invalidation active.
- Use **M** to mark detected pixels red. Turn it off to inspect the actual
  restored pixels. Toggle **S** to compare raw and smoothed projection
  during translation, rotation and tilt. Try different brightness levels.
- Move the board out of view until tracking fails. After reacquisition,
  protected AR should stay hidden until **B** captures a new clear board.
  Exit with **Q**, **Esc** or window closure.
