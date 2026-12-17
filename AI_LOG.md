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
