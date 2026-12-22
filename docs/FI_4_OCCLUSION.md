# FI.4 occlusion robustness

## Diagnosis

The application passes the same original unmirrored BGR image and raw result to B and the per-frame detector. Display smoothing affects word projection alone. Enrollment and comparison both validate the orientation, generation, canonical dimensions and raw board-to-frame map, scale the same extreme pixel centers to at most 384 pixels per axis and rectify with linear inverse sampling. Both use YCrCb. Only comparison applies the existing bounded global luminance correction. There is no recognition preprocessing or painted image in the reference. Protection restores camera pixels before optional mirroring and the HUD.

The geometry can still differ by several comparison pixels between enrollment and the next rectification. A fixed 3 by 3 reference range tolerates about a pixel. An uncovered letter can then appear to disappear at one location and appear at another. The structural test grows evidence around clusters of missing edges. Opening removes small noise but closing bridges gaps and final dilation thickens the result.

One FI.3 trace on an unobstructed 12 by 12 Duplex board illustrates the effect. Counts are comparison pixels out of 147,456, before projection.

| Perturbation | Direct residual | With structural evidence | Opened | Closed | Dilated |
|---|---:|---:|---:|---:|---:|
| 3 px offset | 12,179 | 12,179 | 1,722 | 1,967 | 3,487 |
| 5 px offset | 20,705 | 24,623 | 20,676 | 33,523 | 42,606 |
| 8 px offset | 24,090 | 35,835 | 33,188 | 47,380 | 58,449 |
| Gaussian sigma 5 | 9,767 | 18,304 | 12,617 | 22,855 | 25,775 |

## Correction and safeguards

B stores up to 120 Shi-Tomasi points on the fixed luminance reference. Minimum spacing is half a cell at comparison scale. On fully visible boards, pyramidal Lucas-Kanade tracks those points from the reference into the current raw rectification. RANSAC estimates a residual homography R. For reference point p, raw comparison-to-camera map H and homogeneous coordinates, the matching camera pixel is proportional to H R p. Sample the original camera frame with this composed map and project the resulting binary mask with the same map. No correction is sent back to tracking, recognition, display pose, replacement detection or reference storage.

The fit needs at least 12 inliers, a strict majority of all enrolled points within one comparison pixel, and support in all four quadrants. RMS motion must exceed the one-pixel local tolerance. A correction above a quarter cell at any corner or projecting a corner outside the frame is rejected. These are new registration checks only. Insufficient texture or confidence and partial views retain the raw comparison. Existing color limits, mask validity rules, conservative missing-mask fallback, manual capture and immediate invalidation are preserved.

A dark pen can match the underlying ink, leaving a narrow strip of direct evidence that opening removes. Before closing, restore direct residual pixels on sharp current boundaries near a surviving core, using the existing 7 by 7 neighborhood and edge contrast criterion. This cannot generate a component from an empty opening. Restoring diffuse evidence too increased blur artifacts. A trial with conservative interpolated mask edges cost precision and still leaked on a thin pen. The final implementation retains nearest-neighbor mask projection. No blanket threshold increase, mask suppression or automatic reference update was used.

## Reproduction and measurement

Run from the repository root in PowerShell.

```powershell
.\.venv_cv\Scripts\python.exe -B -m unittest tests.test_occlusion_registration tests.test_occlusion tests.test_application tests.test_diagnostics tests.test_live_geometry -q
.\.venv_cv\Scripts\python.exe -B -m unittest discover -s tests -q
```

The paired comparison used the starting FI.3 detector in memory and FI.4 on identical images. See tests/test_occlusion_registration.py for seeded generation, visibility checks and crossing measurements. Three independent 40 px pitch grids use 8x10 Simplex, 12x12 Duplex and 13x9 Triplex with 2, 6 and 4 px borders respectively. Each enrolls an unobstructed front view. Transform ground truth and foreground labels independently of the reported map. At 1280x720, use angles 0 through 90 degrees in 15-degree steps and 32 px perspective offsets. Perturbed views add corner errors (4,-3), (2,3), (-3,2), (-2,-3) in camera pixels to the reported geometry only.

False area is the nonzero camera mask count divided by projected board pixels. Frequency counts any nonempty mask. Missing masks are separate. Leakage is visible protected stroke pixels divided by all original stroke pixels crossing labeled objects. Uncovered suppression is restored stroke pixels outside the object divided by original stroke pixels outside it. Precision and recall use the independent camera labels. Percentages are means of frame ratios.

| Uncovered test | FI.3 frequency | FI.4 frequency | Mean area before / after | Uncovered suppression before / after |
|---|---:|---:|---:|---:|
| Stationary image with intermittent mapping jitter | 18/36 | 0/36 | 4.780% / 0% | 6.403% / 0% |
| Exact rotation and perspective | 0/21 | 0/21 | 0% / 0% | 0% / 0% |
| Perturbed rotation and perspective | 21/21 | 0/21 | 3.942% / 0% | 1.357% / 0% |
| Focus proxy, Gaussian sigma 0 to 4 and back | 7/27 | 7/27 | 1.907% / 1.907% | 1.467% / 1.467% |

For horizontal estimate errors of 0, 0.5, 1, 1.5, 2, 3, 4, 5, 6 and 8 camera pixels, mean false areas were 0, 0, 0, 0, 0.285, 5.111, 17.558, 27.806, 36.756 and 42.399 percent in FI.3. All were zero in FI.4 for these fixtures. This is not a universal eight-pixel tolerance.

Both versions gave mean false areas of 0, 0, 1.187, 14.789 and 28.673 percent at Gaussian sigma 1 through 5. Global and half-frame darkening by 30 or 45 intensity levels produced no masks. At minus 55 the half-frame shadow produced 12.325 percent mean false area and the global change withheld all three masks as excessive. These are synthetic defocus and illumination proxies. No autofocus mechanism was measured.

| Synthetic object, 21 views each | Precision before / after | Recall before / after | Leakage before / after | Uncovered suppression before / after |
|---|---:|---:|---:|---:|
| Colored finger, perturbed | 62.157 / 94.030 | 99.995 / 99.999 | 0 / 0 | 2.304 / 0.766 |
| Dark pen, perturbed | 29.758 / 81.453 | 97.256 / 98.800 | 3.536 / 0.027 | 2.099 / 0.810 |
| Pale finger, perturbed | 62.537 / 95.377 | 99.116 / 99.259 | 0.261 / 0.015 | 2.062 / 0.619 |
| Colored finger, exact | 94.183 / 94.024 | 99.997 / 99.999 | 0 / 0 | 0.749 / 0.751 |
| Dark pen, exact | 82.492 / 81.422 | 97.405 / 98.793 | 4.678 / 0.026 | 0.652 / 0.790 |
| Pale finger, exact | 95.530 / 95.374 | 99.006 / 99.256 | 0.128 / 0.011 | 0.586 / 0.609 |

All entries in the object table are percentages. Better coverage of narrow boundaries slightly reduced precision on perfectly registered images. The 294 paired detector calls per version included the translation, blur, lighting, focus, jitter and rotation cases above. Median and P95 detector time rose from 8.10 and 14.56 ms to 9.84 and 19.96 ms in this run.

## Integrated replay and limits

The FI.3 padded example replay (20 initial frames, one explicit capture, 30 clockwise steps of 3 degrees) kept trusted results on all frames. Uncovered masks fell from 18/30 to 0/30, with mean area 0.367% to 0% and worst area 1.887% to 0%. A separate raw projection check found suppressed stroke pixels on 12/30 versus 0/30 frames, averaging 0.134% versus 0% of the stroke. Solver plus Display.render time, including smoothing, protection and HUD, measured 48.66 / 98.49 ms median / P95 before and 40.92 / 84.50 ms after. The unchanged solver alone varied from 34.64 to 28.42 ms median. Timing variation and less mask projection on clear frames limit interpretation. These timings exclude acquisition, resizing and GUI and do not establish an FPS improvement.

Both versions lost trust on blank input, regained it on restored frame 13 after ten blanks, and required manual reference recapture. Both produced seven exact paths and one uncertain EDGE on the padded view. After 24 stationary native-resolution frames per repository example, matrices matched and both versions reported eight exact words and ROBOT absent. Targeted tests passed 50/50 and full discovery passed 400/400.

The physical user report included material corrections of 8.20, 7.61 and 4.16 camera pixels. Those are corrections to tracking, not direct measurements of reference misregistration. FI.4 does not repair tracking drift, lens distortion, large pose errors, severe blur, local illumination differences or replacement suspicion. A texture-poor board or an object obscuring an entire quadrant can prevent a fit. The original comparison then remains in use. The generated objects do not substitute for physical testing.

A targeted follow-up would correlate the four raw LK and detection corners, accepted reanchors, comparison-space residual corner vectors, inlier coverage and false mask area on the same uncovered camera frames. Check whether jumps are synchronized with a rim switch or persist between reanchors before changing FI.3. Test defocus separately with a fixed camera and fixed exposure.

For a physical check, verify the first decoded size, hold the board still until trusted, uncover it and press B. Toggle M on the uncovered sheet. Record any letter or border masks before and during a slow quarter turn and tilt. Cross highlighted letters with a finger and a thin pen, then remove them. Check protection, recovery and the last material reanchor with D. Quit with Q for timings.

```powershell
.\.venv_cv\Scripts\python.exe -B -m ar_wordsearch --source 0 --words words.txt --width 1280 --height 720 --debug --profile
```
