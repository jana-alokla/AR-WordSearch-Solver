# FI.3 geometric stabilization

## Scope and method

Only the live geometric path changes. Initial search and reacquisition still use the highest layout score and the screen-relative corner order. On a scheduled detection the current optical-flow prediction already includes physical motion. For a candidate Q in camera pixels and tracked corners P, compute

```text
distance(Q, k) = max over i of || Q[(i + k) mod 4] - P[i] ||₂
```

Among candidates passing the existing layout gate, take the smallest distance within the existing reanchor tolerance. Earlier score ranking breaks ties. Four cyclic shifts preserve winding. Reversing the sequence would mirror the grid. If no match qualifies, keep the independent score winner for the existing validation and recovery paths.

Keep that physical order throughout the provisional warp, dimension inference, final square-cell warp and tracker initialization. This avoids an artificial axis swap before the dimension comparison. A true incompatible dimension change still reaches the original invalidation logic. There is no puzzle identity inference across a lost track.

A subpixel corner search can move from one side of a thick rim to the other. If a coarse corner is within the existing material correction distance of its prediction but refinement alone exceeds it, keep that measured coarse corner. Validate the resulting quadrilateral and fall back to the full coarse quad if necessary. No tracked coordinate is substituted for a measurement. Motion quality still uses the pre-correction LK corners. Genuine material corrections still reset quality history.

RANSAC draws samples by index. Sort paired observations by previous (x, y) before estimation and undo the permutation on the returned inlier mask. This preserves the tracker feature sequence and makes sampling repeatable for the same distinct coordinate pairs. The model, thresholds, cadence, occlusion logic, reference policy and puzzle replacement logic are unchanged.

## Reproduction

Run in PowerShell from the project root.

```powershell
.\.venv_cv\Scripts\python.exe -B -m unittest tests.test_live_geometry tests.test_diagnostics tests.test_grid_detection tests.test_perspective tests.test_grid_size tests.test_tracking tests.test_live_solver tests.test_occlusion tests.test_application -q
.\.venv_cv\Scripts\python.exe -B -m unittest discover -s tests -q
```

The comparison used the starting FI.2 detection and tracker methods and the final methods in memory on this machine. The tests contain the fixture generators and numerical checks. The following tables describe one paired run, without camera acquisition or GUI. Timings are descriptive and vary with system load.

- Use the application sharpness setting of 100, default solver cadence, and timestamps at 1/30 s intervals. Process 20 stationary frames and explicitly capture the last unobstructed view. Use 30 more frames at 3-degree clockwise increments around (640, 360).
- For the repository image use the 1280 by 720 padded image from example_frame in test_diagnostics. Rotate without additional perspective or scale. Measure corner displacement from the exact rotation of the initial estimate. This measures correspondence error, not absolute ground truth.
- For the independent fixtures use printed_grid and move in test_live_geometry. Generate uniform random uppercase letters at 40 px pitch. Request the first four letters of each row. Over the sweep reduce scale linearly from 1 to 0.88 and increase the perspective offsets to 16 px. Compute absolute corner error from the known border centerline. The ink contour can legitimately differ from that centerline by several pixels.
- For canonical registration, map initial canonical cell centers into the first image, apply known image motion, and map back through the current raw frame-to-board homography. Average Euclidean errors across cells, then frames. Foreground percentage is the projected nonzero mask count divided by projected reference polygon area. Missing masks are excluded and coverage is reported separately.
- Time process_frame and Display.render together with smoothing, projection, protection and HUD enabled. Stop before final resizing and GUI. After rotation, show ten blank frames and then the original image until trust returns. The regression test also exercises loss after a single blank frame.

## Measurements

### Repository rotation

| Metric | FI.2 | FI.3 |
| --- | ---: | ---: |
| 3-degree false foreground pixels | 27,080 | 0 |
| First maximum corner correction, px | 9.52 | 2.21 |
| Largest accepted correction, px | 9.52 | 2.78 |
| Accepted scheduled corrections | 2 | 5 |
| Mean corner correspondence error, camera px | 3.185 | 1.841 |
| Mean canonical registration error, board px | 1.802 | 1.174 |
| Mean false foreground area | 5.040% | 0.367% |
| Worst false foreground area | 23.466% | 1.887% |
| Trusted frames with masks | 30/30 | 30/30 |
| Solver plus display median, ms | 52.72 | 50.22 |
| Solver plus display P95, ms | 82.84 | 104.82 |

The higher tail latency coincided with more successful reanchors. This small sample does not isolate a timing cause. The unchanged quality gate still reported unstable motion during rotation. At the padded scale the initial solution retained seven exact words, one uncertain EDGE and absent ROBOT in both runs. At native resolution both repository images produced identical before/after matrices, eight exact words and absent ROBOT after 24 stationary frames.

### Independently generated boards

Entries show FI.2 / FI.3. Errors include only trusted frames with reference masks. Absolute corner and canonical errors are in camera and board pixels respectively.

| Grid, border px, seed | Trusted frames | Mean corner error | Mean canonical error | Median processing ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8x10, 2, 53 | 18 / 30 | 0.925 / 0.893 | 0.117 / 0.146 | 52.63 / 47.44 | 86.83 / 86.46 |
| 12x12, 6, 94 | 30 / 30 | 3.874 / 3.834 | 0.248 / 0.207 | 33.75 / 31.90 | 93.40 / 95.64 |
| 11x9, 4, 107 | 18 / 30 | 2.570 / 2.426 | 0.216 / 0.274 | 39.90 / 27.75 | 81.56 / 92.46 |
| 10x13, 8, 183 | 18 / 30 | 4.843 / 4.714 | 0.206 / 0.272 | 45.07 / 30.92 | 92.12 / 101.10 |

For an equal window, mean canonical errors on the first 18 frames were 0.117 / 0.119, 0.143 / 0.135, 0.216 / 0.217 and 0.206 / 0.205 px. The principal improvement on rectangles is continuity. Correct published dimensions, stable orientation and trusted results each rose from 84/120 to 120/120 frames. The three rectangular generation changes disappeared. Mean false foreground rounded to 0.000% on usable frames in both versions. All 453 initial letters and 41 requested row words were recovered in both versions. After blank input all five sequences lost trust and regained it on the 13th restored frame in both versions.

### Rotation and scale portability

The existing 17-degree, 1.04 scale test retains its strict 3.5 px maximum. On OpenCV 4.14.0 the original result was 3.210 px, independent of one versus eight OpenCV threads and optimized dispatch on/off. Reordering the same 52 valid pairs (original order plus NumPy permutation seeds 1 through 31) yielded 27/32 below the limit and reproduced the historical 5.228 px error. Stable ordering produced 1.755 px for all 32. The original failing machine was unavailable.

A separate stress check used textured_frame seeds 100 through 131 with the same motion and tracker settings. Both versions returned 30 valid tracks. The number below 3.5 px rose from 28 to 29 of 32, but the median maximum error over valid tracks increased from 1.419 to 1.642 px and the worst from 5.768 to 7.960 px. Stable ordering does not guarantee a better consensus on different features. OpenCV differences that change the observations can still affect tracking.

## Limits and camera check

The tests use generated layouts and one print style. They cannot establish accuracy on unseen evaluation sheets, severe blur, extreme foreshortening or a physical camera. The initial border still depends on independent ranking. A missing candidate or inaccurate flow prediction can still lead to an incorrect correction. Selecting the outer contour unconditionally was rejected because it lost a word in the padded replay.

```powershell
.\.venv_cv\Scripts\python.exe -B -m ar_wordsearch --source 0 --words words.txt --width 1280 --height 720 --debug --profile
```

Check the actual resolution. Capture with B on a clear trusted board. Use M on an uncovered puzzle, rotate slowly through 90 degrees, translate and tilt, then check a real finger crossing. Compare a square and a rectangular sheet. Record masks, alignment, quality, generation triggers and material reanchor displacements. The debug strip retains the last material correction only. Remove and return the board to check suppression and manual recapture. Quit with Q for timings. Physical performance acceptance is separate.
