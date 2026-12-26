# AI Assistance Log

## Learning and development approach

Our team studied the university Computer Vision lectures, reviewed the algorithms and their mathematical foundations, and used relevant code examples from the course materials as a starting point. We provided these examples and project requirements to ChatGPT, which helped generate, adapt, integrate and debug the Python implementation and prepare tests. We studied the resulting code to understand how the algorithms work and why they were selected.

## Assistance by task

- **T1 — Preprocessing:** Implementing and comparing filters, thresholding, CLAHE and Laplacian-based blur detection.
- **T2 — Grid Detection:** Implementing contour detection, quadrilateral selection, homography, projection profiles and dynamic cell mapping.
- **T3 — Recognition and Search:** Implementing template matching, geometric letter features, orientation selection and exact and tolerant word search.
- **T4 — Tracking:** Implementing Shi–Tomasi, Lucas–Kanade optical flow, forward–backward validation, RANSAC, temporal voting, caching and puzzle replacement checks.
- **T5 — AR Visualization:** Implementing overlay rendering, inverse homography, alpha blending, adaptive smoothing, current-frame occlusion detection, HUD and final integration, including printed word-list reading.

## Accepted and revised suggestions

The classical computer vision approach was retained. Reference-based occlusion detection was replaced by current-frame analysis after alignment-related problems. No trained models, machine learning, deep learning or ready-made OCR engines are used in the running application.