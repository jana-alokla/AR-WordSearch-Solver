# FI.4.1 — Real-world occlusion diagnostics

FI.4 reduced synthetic artifacts. The operator reported severe uncovered masks on eligible frame 19784 and UNSTABLE_MOTION frame 22858 despite trusted results. The 4.03 px and 3.35 px material reanchors are camera-space observations. They do not establish the drift inside the detector. This phase collects evidence without changing the detector's decisions.

## Capture on Windows

From the repository root in PowerShell, run

```powershell
.\.venv_cv\Scripts\python.exe -B -m ar_wordsearch --source 0 --words .\words.txt --width 1280 --height 720 --debug --profile --diagnostic-capture
```

1. Check the actual input dimensions in the console. Keep personal details outside the camera view. Leave protection on. With a clear stationary board and B ready, press **B** once and check for successful enrollment.
2. Press **M** to see magenta foreground. Press **C** for a clear control frame. Slowly rotate and tilt the unobstructed board. Press **Space** to freeze an artifact, check the frame ID, then **C** to save that frozen frame and resume. Direct C also works. A live key can arrive after the artifact has passed.
3. Try to capture eligible and unstable-motion failures, a clear frame at similar tilt, and a real finger crossing a stroke using the same reference. If the detector loses its reference, capture a new one with B and treat that as a separate comparison. C never refreshes the reference.
4. Check the printed folder for each save. Press **Q** to exit. Saving synchronously may delay the next frame. Avoid using intervals spanning a save for performance measurements.

Only the explicit launch flag enables C. Debug and profiling alone never enable saving. The program retains one current comparison and the enrolled view in memory. It writes only on C. No comparison means no bundle. Output goes to `diagnostic_captures/frame_<id>_<unique suffix>/` under the repository root. This directory is Git-ignored. Files contain full, unredacted camera pixels and remain local until you move or remove them. Check for the final metadata.json before using a bundle.

## Offline verification

To verify the newest complete bundle in PowerShell, run

```powershell
$bundle = Get-ChildItem .\diagnostic_captures\*\metadata.json -File | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
.\.venv_cv\Scripts\python.exe -B -m ar_wordsearch.occlusion_capture $bundle.DirectoryName
```

For a particular capture, replace `$bundle.DirectoryName` with its quoted folder path. Replay reads lossless reference and camera PNGs, the detector configuration, grid shape, visibility flag and original comparison map. It rebuilds reference features and bounds, reruns registration, compensation, morphology and projection, then compares every available binary stage and the status. The saved fitted transform and masks are never inputs to inference. A match prints `"match": true` and exits 0. A mismatch prints differing pixel counts and exits 1. Missing inputs or unreadable PNGs are errors. Use the same code and OpenCV environment when possible. Optical flow and fitted transforms may differ across builds. Replay does not rerun tracking, recognition or HUD rendering.

## Reading a bundle

- **camera.png** is the original unpainted BGR input. **reference.png** is the exact rectified BGR image used at the successful B request. **composite.png** is the native camera-space AR result after the protection decision, before magenta marking, mirroring, HUD and GUI resizing.
- **before_registration.png** and **after_registration.png** are the raw warp and the actual comparison view. Rejection retains the original warp. **delta_y.png** stores signed current minus reference luminance plus 255 as uint16. **compensated_ycrcb.png** and **residual_ycrcb.png** store exact three-channel arrays. Read with OpenCV IMREAD_UNCHANGED and split channels in Y, Cr, Cb order. Conventional color viewers show false colors. Residuals are excursions beyond the local reference bounds. The applied Y shift is subtracted.
- Binary PNGs show valid support, reference_edges, missing_edges, structural_seeds, strong residuals, before_open, opened, restored, closed, dilated, canonical_mask and camera_mask. Percentages use the whole image of each stage. The excessive_change safeguard uses visible support and produces no camera mask. An insufficient view stops before the warp, leaving only valid support. Missing masks are never replaced with clear masks.
- **metadata.json** includes frame and reference IDs, age in processed frames, generation, revision, grid, orientation, dimensions, raw and display homographies, solver status, quality, trust, reanchor history, comparison maps, registration decision, exposure offsets, mask percentages and timing. Registration errors and displacements are comparison pixels. Quadrant IDs 0–3 mean upper left, upper right, lower left and lower right. Correspondence order aligns source, target, inlier flags and errors. A skipped partial view has attempted=false. A within_one_pixel rejection is normal for negligible drift. Estimates are available only when fitting reached a finite transform.
- Registration time includes any corrected warp. Foreground time covers compensation through canonical masking. Both are included in occlusion_ms. Solver timings are separate. FPS describes prior loop intervals. Save time is excluded from that frame's timings.

Compare the two warps against the reference, inspect residuals and missing edges, then check whether opening, boundary restoration or closing changes the affected area. Compare similar poses with and without a finger. A single capture cannot establish why focus, motion, lighting or registration changed. No physical-camera validation was performed during implementation.
