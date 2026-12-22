# AR Word Search Solver

The application uses classical computer vision to track a printed puzzle, recognize its letters and project word paths onto the live image.

## 1. Install

Use Python 3.11 or 3.12 and VS Code. In the project directory:

**Windows PowerShell:**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `.venv\Scripts\python.exe` instead of `python`, or use Command Prompt with `.venv\Scripts\activate.bat`.

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check installation:

```bash
python -c "import cv2, numpy; print('OpenCV', cv2.__version__, 'NumPy', numpy.__version__)"
```

## 2. Run the AR solver

```powershell
python -m ar_wordsearch --source 0 --words words.txt
python -m ar_wordsearch --source 0 --words words.txt --width 1280 --height 720 --mirror --debug
python -m ar_wordsearch --source examples/example_1.png --words words.txt
```

Use a camera index, video file, still image or image directory. The defaults request camera 0 at 1280×720 and read `words.txt`. Check the first frame size printed at startup. Hold the full grid steady until the HUD reports trusted results. **Uncover the entire board and press B** to enable drawing with protection on. Wait for Reference Ready. If capture fails, check focus and framing, then retry. Only the operator can verify the board is clear.

| Key | Action |
| --- | --- |
| Q / Esc | Quit |
| R | Clear solver and display history, including the reference. Keep selected modes. |
| B | Capture or replace the reference from the displayed original frame |
| S | Toggle display smoothing (initially on) |
| O | Toggle protection (initially on). Off allows drawing over foreground objects. |
| M | Highlight detected foreground in magenta |
| D | Toggle frame, quality, reference, generation, reanchor and instantaneous FPS diagnostics |
| Space | Pause. Press Space again to resume, or use another control to act and resume. |

Protection hides all paths whenever the detector cannot supply a mask. Tracking loss, untrusted results or a changed puzzle invalidate the reference. Press B again once trusted. A rejected recognition sample can retain trusted paths and a valid reference. Mirroring flips the completed camera view and leaves the HUD readable.

- `--blur-threshold` sets the board sharpness gate (100 initially, calibrate for your camera).
- `--display-width` caps the final window image width (1280 by default, height capped at 760). Use 0 for native size.
- `--image-hold-sec` sets directory dwell time (2 seconds). Stills repeat and directories cycle. Use `--max-frames N` to bound a `--no-gui` run. Headless runs have no keyboard reference capture.
- The HUD shows median FPS over the last 120 complete loop intervals. Pauses are excluded. Still images do not establish camera performance.
- Add `--profile` to print per-stage medians on exit. See [FI.2 diagnostics](docs/FI_2_DIAGNOSTICS.md) for the camera procedure, reference messages and known rotation defects.

### Original T1 preprocessing preview

```bash
python -m ar_wordsearch.preprocessing_preview --source examples/example_1.png --words words.txt
python -m ar_wordsearch.preprocessing_preview --source examples/example_2.jpg --words words.txt
python -m ar_wordsearch.preprocessing_preview --source 0 --words words.txt
```

For a live camera, the application requests 1280x720 by default. Verify the actual capture resolution on your machine; the camera driver may return a different size.

#### Preview controls

- **Q / Esc:** quit
- **Space:** pause/resume
- **S:** save original, binary, preview, and metadata JSON under `snapshots/`
- **F:** cycle None / Gaussian / Median / Bilateral filters
- **T:** switch Otsu / Adaptive threshold
- **C:** toggle CLAHE on/off while running
- **D:** show/hide the binary preview
- **R:** reset FPS samples

Start with CLAHE enabled:

```bash
python -m ar_wordsearch.preprocessing_preview --source 0 --clahe --words words.txt
```

## 3. CLAHE — uneven illumination

CLAHE (Contrast Limited Adaptive Histogram Equalization) improves local contrast. It is a classical, non-trained image-processing method. In this code it is applied to grayscale before denoising and thresholding. The original grayscale image is retained separately.

Recommended experiment:

```bash
python -m ar_wordsearch.preprocessing_preview --source examples/example_2.jpg --clahe
```

Compare the output with CLAHE off. Press **C** to toggle it without restarting. CLAHE can also amplify noise, so compare both the binary images and T3 letter-recognition accuracy.

## 4. Blur indication — Motion Blur

The program calculates the **variance of the Laplacian** on the original grayscale frame. Lower values often indicate weaker edges and possible blur. The default warning threshold is 100, but it is only a starting value: calibrate it for the camera, resolution, distance, focus, and (in T2/T4) preferably the rectified grid region.

```bash
python -m ar_wordsearch.preprocessing_preview --source 0 --blur-threshold 100
```

The HUD reports `Blur score` and `SHARP` / `BLUR`. This is a heuristic warning, not a deblurring algorithm and not a universal blur classifier. In T4, a BLUR frame should not be used to make a new letter decision; wait for a sharper/stable frame and use temporal voting.

## 5. T1 controlled experiments

```bash
python -m ar_wordsearch.benchmark --images examples/example_1.png examples/example_2.jpg --out experiments/t1
```

The command generates:

- `filter_comparison.csv`: 32 filter measurements across two images and four synthetic degradations (Gaussian noise, salt-and-pepper, horizontal motion blur, uneven-light gradient).
- `illumination_comparison.csv`: CLAHE OFF/ON x Otsu/Adaptive results for both uneven-light images, including processing time and white/black pixel ratios.
- `blur_detection_calibration.csv`: Laplacian-variance scores for increasing horizontal motion-blur kernel sizes, to help calibrate the warning threshold.
- PNGs showing corrupted inputs, filter outputs, CLAHE outputs, threshold outputs, and blur-strength examples.

**Metric limitations:** PSNR compares a synthetic degraded image with its original clean image; it does not measure readability. White-pixel ratio is descriptive only. The blur score is a heuristic. Use the T3 evaluation CLI for letter accuracy and confusion matrices.

## 6. Unit tests

```bash
python -m unittest discover -s tests -v
```

Headless smoke test:

```bash
python -m ar_wordsearch --source examples/example_1.png --no-gui --max-frames 1
```

## 7. T1 checklist

- [ ] Verify the camera actually captures 1280x720 (or record the actual resolution).
- [ ] Record median live FPS; still-image FPS is not evidence of live performance.
- [ ] Check all keyboard controls and snapshot metadata.
- [ ] Compare Gaussian / Median / Bilateral filtering using CSV time and PSNR.
- [ ] Compare Otsu / Adaptive with uneven illumination, with CLAHE OFF and ON.
- [ ] Calibrate the Laplacian-variance blur threshold using sharp and blurred camera frames.
- [ ] Save about 10 snapshots under different rotations, distances, and lighting.
- [ ] Use T3 to evaluate how preprocessing changes letter-recognition accuracy.

## 8. Roadmap

- **T2:** grid frame detection, corners, homography, unknown row/column count, cell map and neighbors.
- **T3:** multi-font template matching, top-3 candidates, confidence, four rotations, exact/tolerant word search.
- **T4:** tracking, state machine, blur/stability gating, temporal voting, occlusion and lighting robustness, and the separate streaming solver diagnostic described below.
- **T5:** AR overlay, inverse homography projection, occlusion-aware drawing, final integration.

## 9. Run the T3 still-image solver

```bash
python -m ar_wordsearch.solver --source examples/example_2.jpg --words words.txt --out experiments/t3/integration/example_2
python -m ar_wordsearch.solver_visual_debug --source examples/example_2.jpg --words words.txt --rotate-input 90 --out experiments/t3/visual_validation/example_2/rot_90
```

The diagnostic command saves `overlay.png` and `solver_result.json`. See the [T3 integration notes](docs/T3_INTEGRATION_NOTES.md) for the result schema and the [final visual audit](docs/T3_FINAL_VISUAL_AUDIT.md) for all eight overlays and the coordinate checks.

## 10. T4 live solver, benchmarks, and handoff

The AR application and the separate T4 diagnostic share the streaming solver. It processes each frame through `LiveSolver`, tracks with Lucas–Kanade/RANSAC, gates recognition on board stability and sharpness, votes over five eligible observations, and caches canonical word-search paths. It does not save camera images or videos.

Replacement checks compare per-cell fingerprints with a two-pixel search in normalized fingerprint space and compare fresh eligible letter readings against the fixed trusted consensus matrix. Appearance changes alone cannot confirm a replacement: widespread, high-confidence letter changes must also persist across distinct observations. Unknown, low-confidence, stale, and reused observations do not count as changed letters. Replacement behavior has been tested synthetically only; a second physical puzzle was unavailable.

For a live-camera diagnostic on Windows, request the validated 1280×720 capture mode and use a unique temporary output directory so existing evidence is not overwritten:

```powershell
$liveOut = Join-Path $env:TEMP ("ar-word-search-t4-live-" + [guid]::NewGuid().ToString("N"))
.\.venv\Scripts\python.exe -B -m ar_wordsearch.live_solver_debug --source 0 --words words.txt --width 1280 --height 720 --sharpness-threshold 100 --out $liveOut
```

The validated 100 sharpness threshold was used in the final retained camera retest; it is a camera-specific starting point, not the code default or a portable calibration. The default configuration uses CLAHE, a six-frame full-detection interval, 12-frame recognition interval while tracking, five-observation voting, and replacement checks every 30 frames. Confirm the camera's actual resolution and calibrate sharpness before comparing results.

`--source` accepts a camera index (`0`), video, image, or image folder. The diagnostic writes `live_solver_metrics.csv` and `summary.json` to `--out`. Use **M** to mark/unmark a stable-scene measurement interval, **R** to reset the solver, **S** to run a one-off same-frame T3 snapshot versus current live-geometry recognition comparison, and **Q**, **Esc**, or the window close button to exit. The optional **S** report is JSON under `snapshot_comparisons/`; it does not save the camera frame, but runs the complete still-image solver once and adds its latency to that loop. Metrics include recognition matrices/coverage, actual input dimensions, per-frame processing and complete-loop latency, detection ratio, tracking loss/reacquisition, replacement diagnostics, and reanchor/canonical-correspondence details. Pending replacement suspicions prioritize a fresh eligible read; blurry or unstable frames do not trigger verification.

Supported calibration and cadence options (defaults shown):

- `--detection-interval` (default `6`), `--lock-confirmations` (default `2`), and `--lost-timeout-seconds` (default `2.0`).
- `--sharpness-threshold` (provisional; default `3000`), `--stable-confirmations` (default `3`), `--max-mean-corner-displacement-px` (default `1.5`), `--max-corner-displacement-px` (default `3.0`), and `--sharp-frame-confirmations` (default `2`).
- `--lock-corner-tolerance-px` (default `5`), `--reanchor-corner-tolerance-px` (default `12`), `--recognition-interval` (default `1`), `--track-recognition-interval` (default `12`), `--replacement-check-interval` (default `30`), and `--replacement-verification-interval` (default `6`).
- `--reanchor-quality-reset-px` (default `3`): detector corrections larger than this reset geometric stability history, not blur checks.
- `--min-voting-agreement` (default `0.60`), `--matrix-correction-confirmations` (default `3`), `--matrix-min-letter-confidence` (default `0.65`), `--matrix-min-letter-margin` (default `0.05`), and `--lighting-strategy` (`none`, `clahe`, `background`, or `adaptive`; default `clahe`).
- `--width`, `--height`, `--words`, and `--out` configure the capture request and input/output paths. Camera drivers may return dimensions different from the requested size; the actual dimensions are recorded.

### T4 benchmark reproduction and retained results

Run the synthetic studies from the repository root. These PowerShell commands create fresh output directories under the system temporary directory; they do not overwrite retained evidence:

```powershell
$runRoot = Join-Path $env:TEMP ("ar-word-search-t4-" + [guid]::NewGuid().ToString("N"))
.\.venv\Scripts\python.exe -B -m ar_wordsearch.geometry_benchmark --mode all --out (Join-Path $runRoot "geometry")
.\.venv\Scripts\python.exe -B -m ar_wordsearch.robustness_benchmark --mode all --out (Join-Path $runRoot "robustness")
```

These runs produce consolidated summaries, per-mode summaries, result CSVs, and generated images. The per-mode summaries duplicate sections of the consolidated summaries; generated images are local outputs except for the small curated report set. All benchmark results are synthetic, not camera validation. The synthetic distance sweep's minimum accepted source-cell pitch was about 24 px for the tested examples, using the benchmark's letter-accuracy, grid-dimensions, and orientation criteria; it is not a universal or real-camera readability threshold.

The retained real-camera `final_retest` was recorded at 1280×720 over 1,100 frames: median complete-loop throughput was 19.61 FPS; the marked 644-frame stable interval had a 16.61% full-detection ratio; tracking updates succeeded 929/930 times; and the run recorded one consensus search and 43 cache hits. One replacement suspicion resolved in the same frame; no physical replacement was confirmed or tested. `words.txt` requests nine words: eight are physically present and `ROBOT` is intentionally absent. The run found seven of the eight present words, missed `EDGE`, and correctly rejected `ROBOT`. Similar-letter recognition errors remain. The saved metrics do not record every effective CLI setting or the camera hardware, so preserve those details separately for future comparisons. The earlier `final_validation` run is retained as comparison evidence.

The benchmark's tracking, occlusion, lighting, temporal, and replacement scenarios are synthetic. Integrated live-camera tracking metrics are real-camera observations, not ground-truth geometric accuracy. Do not present synthetic replacement results as physical replacement validation.

Run the complete test suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

For parser help, use `.\.venv\Scripts\python.exe -B -m ar_wordsearch.live_solver_debug --source 0 --help`. The earlier T3 frozen-snapshot diagnostic remains available through its legacy `--camera` interface.

The T4 technical reference, source-level algorithm details, measurements, limitations, and deliverable checklist are in [docs/T4_REPORT.md](docs/T4_REPORT.md). For the public `LiveFrameResult` contract, canonical coordinate and homography semantics, and T5 integration example, see [docs/T5_HANDOFF.md](docs/T5_HANDOFF.md).

## Project integrity

No machine learning, deep learning, trained classifier, or ready-made OCR is used. Review and understand every function, and keep `AI_LOG.md` up to date.
