# Real-Time AR Word Search Solver — T1 Starter + Robust Preprocessing

This package currently implements **T1 only**. It captures images/video/webcam frames, applies classical preprocessing, measures timing/FPS, saves snapshots, and runs repeatable synthetic-degradation experiments. Grid detection, letter recognition, word search, tracking, and AR projection are later tasks (T2–T5).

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

## 2. Run T1

```bash
python -m ar_wordsearch --source examples/example_1.png --words words.txt
python -m ar_wordsearch --source examples/example_2.jpg --words words.txt
python -m ar_wordsearch --source 0 --words words.txt
```

For a live camera, the application requests 1280x720 by default. Verify the actual capture resolution on your machine; the camera driver may return a different size.

### Keyboard controls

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
python -m ar_wordsearch --source 0 --clahe --words words.txt
```

## 3. CLAHE — uneven illumination

CLAHE (Contrast Limited Adaptive Histogram Equalization) improves local contrast. It is a classical, non-trained image-processing method. In this code it is applied to grayscale before denoising and thresholding. The original grayscale image is retained separately.

Recommended experiment:

```bash
python -m ar_wordsearch --source examples/example_2.jpg --clahe
```

Compare the output with CLAHE off. Press **C** to toggle it without restarting. CLAHE can also amplify noise, so it must be evaluated with the resulting binary image and later with T3 letter-recognition accuracy.

## 4. Blur indication — Motion Blur

The program calculates the **variance of the Laplacian** on the original grayscale frame. Lower values often indicate weaker edges and possible blur. The default warning threshold is 100, but it is only a starting value: calibrate it for the camera, resolution, distance, focus, and (in T2/T4) preferably the rectified grid region.

```bash
python -m ar_wordsearch --source 0 --blur-threshold 100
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

**Metric limitations:** PSNR compares a synthetic degraded image with its original clean image; it does not measure readability. White-pixel ratio is descriptive only. The blur score is a heuristic. Actual letter accuracy and a confusion matrix are evaluated in T3 after the template-based letter reader exists.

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
- [ ] After T3 exists, evaluate how preprocessing changes letter recognition accuracy.

## 8. Roadmap

- **T2:** grid frame detection, corners, homography, unknown row/column count, cell map and neighbors.
- **T3:** multi-font template matching, top-3 candidates, confidence, four rotations, exact/tolerant word search.
- **T4:** tracking, state machine, blur/stability gating, temporal voting, occlusion and lighting robustness.
- **T5:** AR overlay, inverse homography projection, occlusion-aware drawing, final integration.

## Project integrity

No machine learning, deep learning, trained classifier, or ready-made OCR is used. Review and understand every function, and keep `AI_LOG.md` up to date.
