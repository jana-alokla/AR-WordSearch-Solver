# AI Assistance Log

## T1 — Video Pipeline & Preprocessing
- **Assistance used:** ChatGPT helped explain the course requirements, design the T1 module structure, and draft the source code, unit tests, experiments, and this file.
- **Tools and algorithms in delivered code:** Python, NumPy, OpenCV traditional CV functions (Gaussian/median/bilateral filtering, thresholding, CLAHE, synthetic noise, PSNR). No pre-trained OCR, classification model, kNN, SVM, machine learning, or deep learning.
- **Accepted/rejected suggestions:** To be completed by students after code review and tests on their actual devices. Do not claim items were rejected unless you genuinely rejected them.
- **Human verification:** Tests and example-image experiments must be run by the team. Live webcam performance and FPS must be measured on their own machine.

Keep adding an entry for each future task T2–T5. The university requires that every student understand all submitted code.

## T1 — CLAHE and Blur Detection Extension
- **Assistance used:** ChatGPT helped integrate the existing CLAHE option into the live keyboard controls, add Laplacian-variance blur indication, and extend controlled T1 experiments.
- **Classical methods:** OpenCV CLAHE, Laplacian variance, horizontal motion-blur convolution, Otsu and Adaptive Threshold. These are deterministic image-processing methods; no trained model or OCR engine is used.
- **Student verification required:** Calibrate `--blur-threshold` on the team's actual camera and, after T2, on the rectified grid region. Review `illumination_comparison.csv` and `blur_detection_calibration.csv`; do not claim blur score or white-pixel ratio is letter-recognition accuracy.

## T3 — Final Integration

- **Assistance used:** Codex inspected the existing pipeline, implemented the still-image Python API and CLI, and added versioned JSON output, stage timings, and integration tests.
- **Integrated methods:** Existing T1 and T2 functions, four-way template recognition, rotation selection by exact word evidence, candidate-constrained tolerant search, and projection through the corrected inverse homography.
- **Verification:** 86 tests passed on the current checkout. The eight full-image rotation cases matched the regression baseline of 62 exact words and two tolerant recoveries, with `ROBOT` absent in every case. The team should review the code and reproduce the results. Live camera performance and new scenes need separate validation.

## T3 — Final Visual Audit

- **Assistance used:** Codex added a standalone diagnostic renderer, checked the eight overlays against the printed letters, and tested the effect of fixing grid corners on the reported coordinate differences.
- **Verification:** The 86 existing tests and one renderer test passed. The audit reproduced two uncertain `EDGE` matches and eight `ROBOT` rejections. See [the final visual audit](docs/T3_FINAL_VISUAL_AUDIT.md) for the coordinate measurements and artifact paths.

## T4.6.2 — Live Recognition Stability and Reanchoring

- **Assistance used:** Codex measured the supplied live diagnostic CSV, compared the T3 still-image and T4 streaming source paths, added a one-shot same-frame comparison on `S`, separated detector reanchor corrections from physical motion in the quality gate, and added a temporal committed-matrix hysteresis layer before cached search.
- **Classical methods:** Existing OpenCV geometry, optical flow tracking, T3 template recognition and candidate evidence remain in use. Matrix corrections require multiple independent, reliable eligible readings; unknown or weak readings preserve established letters. No ML, DL, or ready-made OCR was introduced.
- **Verification:** 67 focused temporal/live tests and all 264 repository tests passed. On `examples/example_1.png`, the one-off T3/live comparison measured 10x10 grids at 104 px/cell, equivalent refined corners (maximum aligned error about 2.6e-12 px), and zero letter-matrix mismatches with both unmodified and CLAHE recognition inputs; T3 selected 0 degrees and found eight exact words. These clean synthetic/example-image results do not establish improvement on the live camera; manually retest and review same-frame JSON reports before claiming a camera improvement.

## T4.7.2 — Cleanup, Evidence, and Review

- **Assistance used:** Codex archived historical T4 outputs to a local sibling archive with a source/destination/hash manifest, retained the curated synthetic and live-camera evidence, reviewed the T4 modules, and updated the live diagnostic's window label and result type annotations.
- **Verification:** The full repository suite passed all 267 tests before and after cleanup. The retained latest live-camera run recorded 19.61 median complete-loop FPS at 1280×720, a 16.61% full-detection ratio over its marked stable interval, and 929/930 successful tracking updates. It found seven of eight physically present words; `ROBOT` was intentionally absent from the printed puzzle and correctly rejected, while `EDGE` was missed.
- **Evidence limits:** Geometry, lighting, occlusion, temporal, and puzzle-replacement benchmarks are synthetic. Physical paper replacement was not tested. Similar-letter recognition errors remain, and the retained live-run metrics do not capture all effective CLI settings or hardware details.

## T4.7.3 — Public LiveSolver Handoff

- **Assistance used:** Codex exposed canonical dimensions, tracking validity, puzzle generation, and a monotonic overlay-result revision in `LiveFrameResult`; added lifecycle and public-consumer contract tests; and documented the T5 boundary and coordinate conventions in `docs/T5_HANDOFF.md`.
- **Revision contract:** The revision changes when the trusted overlay snapshot, canonical grid/orientation, generation, or tracking validity changes. It excludes per-frame homography motion so T5 can reproject cached canonical paths with current geometry each frame. Untrusted result snapshots must be hidden; quality rejection alone preserves previously trusted cached results.
- **T5 boundary:** T4 supplies 2D homographies and canonical exact/uncertain word paths. T5 still owns rendering, camera/display integration, 3D pose or camera calibration, smoothing, occlusion-aware overlays, and the application entry point. Physical replacement remains unvalidated.

## T4.7.4 — Final Documentation and Deliverable Preparation

- **Assistance history:** AI-assisted iterations implemented the headless `LiveSolver`, LK/forward-backward/RANSAC tracking, motion and sharpness gating, temporal voting and committed-matrix hysteresis, result caching, replacement verification, and the public T5 handoff. Their source, tests, and retained evidence are linked from [the T4 technical report](docs/T4_REPORT.md) and [the T5 handoff](docs/T5_HANDOFF.md).
- **Accepted and revised:** The team retained the modular classical-CV design and the five-frame per-cell vote/commit pipeline. Initial sharpness settings remain provisional; the recorded final camera retest explicitly used 100, while the implementation's default remains 3000. Documentation was revised to separate synthetic results from live-camera observations, to report the non-monotonic distance/tilt results, and to describe the actual 306-frame suspicion spans in the earlier run versus same-frame suspicion resolution in the later run without claiming a controlled A/B result.
- **Rejected claims and scope:** Do not claim physical puzzle replacement validation, a universal readable-cell threshold, arbitrary-scene occlusion/lighting robustness, or T5 integrated performance. Physical replacement was not tested because no second printed puzzle was available. No itemized rejected runtime-design proposal is preserved in the prior AI log; this entry records only verifiable implementation and reporting decisions rather than inventing a transcript.
- **Verification and human review:** The complete automated suite passed 270 tests. The retained final camera record is a 1280×720 run with 19.61 median diagnostic-loop FPS and 929/930 successful tracking updates; synthetic benchmark results and limitations are summarized in the report. Student review of the algorithms, camera settings/hardware, live evidence, and final report claims remains required before submission. The team PDF, demo recording, and T5 application integration remain team-wide deliverables.

## T4.8 — Independent Review and Conservative Refactoring

- **Assistance used:** Codex completed an independent read-only audit, then simplified repeated replacement-confirmation resets, reused quality and matrix-commit snapshots during live-result diagnostics, consolidated live diagnostic replacement-field extraction while preserving CSV column names/order, and avoided duplicate rolling-median calculations. StateMachine now rejects a config of the wrong type at construction.
- **Verification:** The full regression suite passed 271 tests. Snapshot, live-solver, and benchmark CLI help paths were checked. No T1–T3 implementation was modified; no experiment evidence was rewritten. The retained real-camera measurements above remain pre-refactoring and have not been revalidated after these changes.
- **Compatibility:** T5 `LiveFrameResult` fields, homography conventions, canonical paths, validity/trust behavior, puzzle generation, and result revision logic were not changed. The live diagnostic's CSV field names and order remain unchanged.

## T4 R1 — Correctness and regression characterization

- Codex traced the runtime lifecycle and checked the retained camera CSV. Frame 402 showed a stale suspicion message after same-frame clearance. The review also found that the LOST timer counted time before loss.
- R1 guards replacement reference retries with the original trusted letters, retries unresolved orientation after at least 12 processed frames on eligible input, starts LOST timing at loss, and corrects final messages, nested geometry and rejected-reading handling. Focused failures also reproduced future-ID interference and missing reacquisition accounting after dimension changes.
- All 280 tests passed, including nine new tests. A synthetic swap used shifted canonical pixels with the real reader and detector. A 25-frame headless comparison matched the original 96 CSV columns, non-timing values, timing keys and JSON structure. Historical camera measurements predate R1. Physical replacement and post-R1 camera performance remain unverified.

## T4 R2 through R5 - Runtime simplification

- Codex consolidated solver resets and scheduling, published rotated geometry directly, shared optical-flow checks and replacement evidence, and passed committed readings directly to the cache. The eight runtime modules fell from 5,470 to 4,174 lines. Lighting and calibration stayed unchanged.
- All 281 tests passed, including a new rotated tracking test. Comparisons against the post-R1 backup matched 117 frames and all four orientations on a rectangular geometry fixture. A separate 25-frame headless run matched the 96 CSV columns, non-timing values, stage keys and summary structure.
- Historical camera measurements predate these changes. Camera performance and physical puzzle replacement remain unverified after the redesign.

## FI.1 - Final application integration

- Codex integrated VideoSource, LiveSolver and the five T5 display modules in the package entry point. The original T1 CLI remains available as ar_wordsearch.preprocessing_preview. Updated README usage and HUD controls.
- Smoothing and protection start enabled. The application uses the handoff sharpness setting of 100. B captures a clear raw reference. Missing masks suppress protected paths. The combined viewport is mirrored before the HUD.
- Added seven headless application tests. An existing HUD bounds test caught overlapping key hints. Shortening the pause label fixed it. The final unittest discovery run passed 375/375 in 49.806 seconds.
- A 40-frame run on examples/example_2.jpg with simulated keys and window calls reached trusted TRACK with eight paths. The mask status went from no_reference to clear after B. Physical camera behavior, GUI operation and real-time performance remain unverified.

## FI.2 - Diagnostic instrumentation and reference feedback

- Codex shared the read-only reference assessment with capture and update. The boolean capture API and existing invalidation gates remain in place. The normal HUD gives readiness guidance. Debug reports quality, last material reanchor, last B outcome, reference loss and the latest generation transition with raw dimensions.
- Instrumented all four generation changes at their original decision points. Chose a 120-interval rolling median, omitted pause gaps and retained instantaneous FPS in debug. Optional --profile reports bounded per-stage medians on exit. The first decoded frame supplies the actual input resolution.
- Rejected automatic or delayed B capture, retaining invalid references, changing thresholds or cadence, geometry corrections and performance optimizations for this phase. Missing masks still suppress protected overlays.
- Added 14 tests. Targeted tests passed 87/87 in 41.779 seconds. Full discovery passed 389/389 in 61.250 seconds. Two characterization fixtures explicitly reproduced unresolved defects with 27,080 false pixels on an uncovered 3-degree rotation and a scheduled generation change at 57 degrees on the same rectangular puzzle.
- A simulated 1280x720 application run reported successful B capture, insufficient motion history on recapture and manual reset with generation 1 to 2. Physical camera resolution, GUI operation and live performance remain unverified. See docs/FI_2_DIAGNOSTICS.md.

## FI.3 - Geometric stabilization

- Codex aligned eligible scheduled detections to current LK corners by cyclic order and maximum displacement. The provisional warp keeps that order and rejects individual subpixel jumps across the rim when coarse measurements already agree. Search, recovery, replacement logic, thresholds, occlusion and reference handling are unchanged. Always preferring the outer contour was rejected after it lost a word.
- Sorted matched points before RANSAC and restored the original mask order. Reordering 52 observations reproduced the historical 5.228 px error. The same 32 permutations now give 1.755 px under the unchanged 3.5 px limit. A different texture stress set had a higher worst error, documented in docs/FI_3_GEOMETRY.md.
- The uncovered 3-degree replay fell from 27,080 false foreground pixels to zero. Mean projected false area over 30 rotation frames fell from 5.040% to 0.367%. Four generated boards retained trust on 120/120 frames versus 84/120. All native example matrices and word statuses were unchanged. The example's 95th percentile processing latency increased.
- Updated the FI.2 defect fixtures to require clean registration and continuous identity. Added independent material correction, nested contour, point permutation and moving board coverage. Targeted tests passed 112/112 in 65.902 seconds. Full discovery passed 393/393 in 69.944 seconds. No camera or unseen evaluation set was tested.

## FI.4 - Occlusion robustness

- Codex confirmed shared raw capture and comparison geometry and reproduced intermittent masks after manual enrollment. Added bounded, spatially supported LK/RANSAC alignment inside the detector. Comparison and mask projection use the same local map. There is no solver feedback, reference adaptation, threshold relaxation or lifecycle change.
- A thin pen crossing print lost strong residuals during opening. Restored nearby sharp boundary evidence only. Rejected blanket interpolation expansion and diffuse evidence recovery because of lower precision and added blur artifacts.
- Padded rotation false masks fell from 18/30 to 0/30. Generated perturbed pen recall rose from 97.256% to 98.800% and leakage fell from 3.536% to 0.027%. Exact-view pen precision fell slightly. Severe blur and local shadows remain unresolved. Detector latency increased on the generated workload.
- Added seven tests. Targeted tests passed 50/50 in 25.454 seconds and full discovery passed 400/400 in 72.126 seconds. Native example matrices and word statuses were unchanged. No physical-camera validation performed. See docs/FI_4_OCCLUSION.md for measurements, limits and a geometry follow-up.

## FI.4.1 - Real-world occlusion diagnostics

- Codex added opt-in --diagnostic-capture and C for a single local comparison bundle. The live detector exposes the actual reference, processing stages, registration decisions, timing and masks. The composite is saved before debug markings. The output directory is Git-ignored.
- Reused FI.4 enrollment and comparison functions for offline replay. Rejected continuous recording, reprocessing on keypress, replay from the saved fitted transform, and any threshold or policy adjustment. The operator's frames 19784 and 22858 motivate evidence collection but do not establish the cause.
- Seven new tests include separate-process replay of a rotated solver example with zero differing mask pixels and detection of a deliberate one-pixel discrepancy. Targeted tests passed 54/54 in 20.583 seconds. Full discovery passed 407/407 in 107.950 seconds. No physical-camera validation performed. See docs/FI_4_1_OCCLUSION_DIAGNOSTICS.md.
