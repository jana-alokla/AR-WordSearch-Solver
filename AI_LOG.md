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
