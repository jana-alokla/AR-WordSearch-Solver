# T1 robustness experiment — sample run

These sample values were generated in the ChatGPT execution environment from the two supplied example images. Processing times are machine-dependent and must be re-measured on the team's laptop.

## Uneven illumination: example_2.jpg

| CLAHE | Threshold | White-pixel ratio | Median threshold time (ms) |
|---|---|---:|---:|
| OFF | Otsu | 0.3309 | 0.390 |
| OFF | Adaptive | 0.9430 | 6.028 |
| ON | Otsu | 0.3285 | 0.426 |
| ON | Adaptive | 0.8834 | 5.463 |

The pixel ratios describe the binary image only; they do not prove that characters are read correctly. Visual inspection shows that CLAHE can also enhance texture/noise in the surrounding wooden background. Once T2 detects the puzzle frame, rerun enhancement on the grid ROI rather than the entire camera frame. Actual letter accuracy must be measured in T3.

## Blur-score calibration

With a provisional threshold of 100, the supplied `example_2.jpg` has a Laplacian-variance score of 384.58 without synthetic blur, 115.08 at kernel size 7, and 97.46 at kernel size 9. Thus kernel size 9 and stronger are flagged for this image.

The supplied `example_1.png` remains above 100 even at kernel size 15 (score 320.22). This demonstrates why 100 is only a starting value and not a universal threshold. Calibrate using the actual camera and, after T2, the rectified word-grid region.

## Interpretation

- CLAHE is a contrast enhancement option, not a guaranteed improvement. Compare the actual grid and later T3 recognition accuracy.
- Laplacian variance is a sharpness heuristic, not a deblurring algorithm.
- Motion blur is not repaired by the Gaussian/Median/Bilateral denoising filters in a reliable way. T1 measures the effect; T4 should avoid making new letter decisions on blurred frames and use stable frames/temporal voting.
