# T4 Technical Report

> This report records the original T4 experiments. The integrated app now
> uses current-frame cell visibility, local contrast for optical flow, a
> 15 x 15 tracking window and letter-only replacement checks. See
> [the current pipeline](T5_4_NOTES.md) for the updated behavior.

## Scope and evidence

T4 adds a headless streaming solver around the existing T1–T3 pipeline. It maintains a detected planar puzzle through camera motion, decides when a frame is suitable for recognition, stabilizes per-cell letters over time, caches exact/tolerant word-search results, and detects likely puzzle replacement. T4 exposes canonical paths and current 2D homographies for the next integration stage; it does not draw the final AR overlay.

The report uses implementation details from `ar_wordsearch/` and the retained summaries and CSVs under `experiments/t4/`. Evidence is labeled as synthetic benchmark, automated test, or real-camera observation. Synthetic accuracy and success criteria are not physical-camera guarantees.

## Architecture and lifecycle

`LiveSolver` receives one BGR frame at a time and coordinates T2 detection/rectification, T3 orientation and letter recognition/search, and T4 tracking and temporal components. Capture, display, and drawing remain outside the solver. A configurable scheduled full detection can correct or reinitialize tracking; otherwise sparse optical flow updates the current frame-to-board transform.

The five states in [`state_machine.py`](../ar_wordsearch/state_machine.py) are:

| State | Responsibility and transitions |
|---|---|
| `SEARCH` | Run full grid detection. A valid candidate enters `LOCK`. |
| `LOCK` | Confirm stable detected geometry. With the integrated default of two lock confirmations, proceed to `READ`; invalid or dimension-changing candidates return to `SEARCH`. |
| `READ` | Maintain a valid board track, wait for sharp/stable observations, resolve orientation, collect temporal votes, and search only after consensus and commit. Trusted recognition enters `TRACK`. |
| `TRACK` | Continue optical-flow tracking and scheduled detection/reanchoring; perform periodic recognition and replacement checks. Tracking failure enters `LOST`; confirmed replacement returns to `READ` while retaining usable board geometry, when possible. |
| `LOST` | Invalidate stale track geometry and results while attempting detection-based reacquisition. A candidate returns to `LOCK`; after the configured lost timeout (default 2.0 s), return to `SEARCH`. |

`LiveSolverConfig` defaults to detection every 6 frames, two lock confirmations, recognition every frame in `READ` and every 12 frames in `TRACK`, and replacement checks every 30 frames. Pending verification can request a separate reading every 6 frames. Scheduled readings can also verify a suspicion. State and frame quality gate these operations.

R1 retries an unresolved or failed four-rotation orientation search on the next ready `READ` frame at least 12 processed frames after the last attempt. This limits the cost of four recognition and search trials while allowing recovery from a transient tie or failure. The interval matches the default tracking recognition interval and stays fixed even when ordinary recognition is configured more frequently. A resolved orientation stays fixed until its context is cleared. The LOST timeout starts on the frame that loses tracking.

During tracking, the quality gate still receives a rectified board every frame. Frames without a scheduled read or replacement check skip cell construction. For a tracker homography `H` from frame to board and a corrective rotation `R` in board pixels, the published transforms are `R @ H` and `H_inv @ R_inv`. A quarter turn swaps rows and columns. The rotation uses the same pixel centers as the T3 cell map.

## Planar tracking

[`tracking.py`](../ar_wordsearch/tracking.py) implements sparse pyramidal Lucas–Kanade (LK) tracking using OpenCV. Initialization finds up to 400 Shi–Tomasi corners inside the detected board and distributes them over a canonical 4×4 board grid, allowing at most 40 selected points per bin. It requires at least 16 initial features and checks that features occupy at least four bins and span at least 35% of each canonical axis.

For each update, LK maps points from the previous gray frame to the current frame and back. A point is kept only when both status flags are valid, it remains in frame bounds, and its forward-backward error

`e_fb = ||p_previous - LK_backward(LK_forward(p_previous))||`

is at most 1.5 px. At least 12 such tracks are required. OpenCV RANSAC estimates a previous-to-current homography from these points, using a 3 px reprojection threshold, 2,000-iteration cap, and 0.995 confidence. The update also requires at least 8 inliers, an inlier ratio of at least 0.5, sufficient spatial distribution, median reprojection error no greater than 2 px, and 90th-percentile error no greater than 5 px. Projected board geometry must remain convex, above 100 px², and within an area ratio of 0.25–4.0 relative to the preceding board.

If `H_(t-1 -> t)` is the accepted motion homography and `H_(t-1 -> board)` is the previous frame-to-board mapping, the current mapping is composed as:

`H_(t -> board) = H_(t-1 -> board) · inverse(H_(t-1 -> t))`

The inverse maps canonical board pixels to the current frame. The tracker publishes no old corners or transforms after an invalid update; the integrated solver invalidates results on tracking loss and begins detection-based reacquisition.

### Feature replenishment and scheduled reanchoring

When retained features fall below 65% of `max_features` (260 at the default), new Shi–Tomasi candidates are detected inside the current board while suppressing areas around existing points. A candidate is retained only if backward/forward LK validates it and its current position agrees with the accepted motion homography within the 3 px RANSAC reprojection threshold. Selection again distributes features across canonical bins.

The integrated solver requests full detection every 6 frames by default. A scheduled detection can reanchor the tracker only if row/column counts still match and maximum detected-to-tracked corner displacement is no more than 12 px. A rejected or failed scheduled reanchor leaves a valid tracker in place. A material accepted correction over 3 px resets temporal geometry history so the correction is not mistaken for physical motion.

## Temporal quality gate

[`temporal.py`](../ar_wordsearch/temporal.py) measures four corner displacements between consecutive frames and from a stability-run anchor. For each set it computes mean and maximum Euclidean displacement. When grid rows and columns are known, an estimated source-cell pitch is calculated from opposing edge lengths; displacements are also normalized by this pitch.

The default per-step limits are 1.5 px mean and 3 px maximum, or 0.05 and 0.10 cell pitch respectively. Cumulative limits from the anchor are 2 px mean and 3 px maximum, or 0.05 and 0.08 cell pitch. Three stable confirmations are required by the default `TemporalConfig`. A failed motion check resets the stability run and moves its anchor to current corners.

Sharpness is the variance of the Laplacian on a board-only, preferably consistently sized rectified ROI. It is considered sharp at or above the configured threshold. The code default is 3000, explicitly provisional; the recorded final camera retest used a CLI sharpness threshold of 100. Laplacian variance depends on sensor, focus, ROI scale, interpolation, and noise, so that value is not portable. Recognition eligibility requires valid tracking, valid board image, stable motion, and sharpness. A sharpness rejection prevents a new reading; it does not itself mean optical-flow tracking failed.

## Voting and committed letters

[`temporal_voting.py`](../ar_wordsearch/temporal_voting.py) keeps a five-observation sliding window per cell. Only distinct, increasing frame IDs with recognition-eligible quality and matching puzzle generation, dimensions, orientation, and canonical geometry are admitted. A cell publishes a winner only when the five-frame window is full, the top letter is not tied, and its count is at least 60% of the entire window. Unknown or absent readings stay in the denominator rather than inflating agreement. Candidate similarity scores are retained as evidence, not calibrated probabilities.

The temporal matrix committer adds hysteresis after voting. It initializes from the first consensus matrix, then changes an established letter only after three reliable raw readings for the same replacement letter. A reliable reading must have confidence at least 0.65 and a top-vs-next-candidate margin of at least 0.05. Unreliable reads preserve an existing committed letter; an unresolved `?` can be filled from a reliable consensus cell. These defaults control acceptance, not recognition-model calibration.

## Search-result cache

The committer passes its matrix and supporting readings directly to the cache. A miss freezes the candidate evidence and computes result groups and paths once. A hit reuses those values even if candidate scores change. The optional `matrix_commit_result.cache_input` view reconstructs per-cell diagnostics only when requested.

[`result_cache.py`](../ar_wordsearch/result_cache.py) runs exact search followed by conservative candidate-constrained tolerant search when a complete committed consensus is available. The context includes puzzle generation, rows, columns, orientation, canonical cell identity, normalized word list, and search policy; the matrix is checked separately. The camera pose and homography are intentionally not part of the key, so ordinary frame motion reuses canonical results. A context or committed-matrix change invalidates/recomputes; an unchanged matrix/context produces a cache hit.

Results distinguish `exact`, `uncertain`, `not_found`, and `ambiguous`. Only exact and uncertain matches produce canonical word paths. Tracking loss, replacement suspicion, confirmed replacement, reset, and geometry/context changes withhold or invalidate stale output. Temporary image-quality rejection can leave an already trusted cached result available.

## Puzzle replacement

[`puzzle_replacement.py`](../ar_wordsearch/puzzle_replacement.py) stores a reference only from a trusted, stable canonical board. It crops cell interiors, resizes them to 28×28 grayscale fingerprints, normalizes mean/contrast, and compares current cells with normalized cross-correlation. The default comparison searches small translations up to 2 px. Similarity below 0.78 counts as a changed appearance cell.

Appearance alone is not enough to confirm a new puzzle. The defaults require at least 65% comparable cells, at least 8 changed cells and 35% of comparable cells, and distributed changes across at least 3 of 4 quadrants. Fresh letter observations are compared to the trusted consensus matrix; the default confidence and margin are 0.65 and 0.05. Persistent distributed appearance change plus changed letter content must be observed across three distinct eligible confirmations. A suspected replacement with matching trusted letter content is treated as unchanged. Low-confidence, unknown, stale, and reused letter observations do not count as new content evidence.

If the first fingerprint capture fails, R1 retains the original trusted matrix. Subsequent scheduled, eligible readings must match that matrix before entering the vote window and retrying capture. The existing detector defaults require reliable comparisons for at least 50% of all cells and at most 10% differences among comparable letters. Insufficient or conflicting evidence leaves the reference pending. A successful reference remains fixed until invalidation.

A suspicion withholds cached word output and prioritizes a fresh eligible reading. Verification can use the current scheduled reading without a second recognition call. The final message reflects any same-frame clearance. Confirmation advances puzzle generation, clears old search/voting/letter state, and resolves orientation and reads the new board again. The R1 synthetic swap test shifts canonical cell pixels by one column while keeping geometry fixed. The real reader and detector evaluate the changed board. Physical paper replacement remains untested.

## Lighting and geometric robustness

[`lighting.py`](../ar_wordsearch/lighting.py) offers `none`, CLAHE, broad-Gaussian-background normalization, and adaptive thresholding as recognition-input alternatives. The default integrated strategy is CLAHE. The benchmark compares these classical operations without changing the existing T1/T3 runtime defaults.

The geometry benchmark renders boards with known homographies and tests rotations, projected source-cell pitch, horizontal/vertical perspective tilt, and frame sequences. Its acceptance criterion is letter accuracy of at least 0.95, exact grid dimensions, and resolved orientation. The robustness benchmark overlays deterministic synthetic hand/pen masks, generates brightness, contrast, gradient, and shadow changes, and tests temporal behavior. These are controlled synthetic inputs, not camera recordings.

## Public T5 integration boundary

T5 should consume [`LiveSolver`](../ar_wordsearch/live_solver.py) and `LiveFrameResult`; a complete field/type table, initialization example, cell-center projection, revision behavior, and validity contract are documented in [`T5_HANDOFF.md`](T5_HANDOFF.md). Important invariants:

- Paths use zero-based canonical `(row, col)`; points and homography inputs/outputs use `(x, y)` pixels.
- Canonical cell `(row, col)` center at cell size `s` is `(col*s + (s-1)/2, row*s + (s-1)/2)`.
- `frame_to_board_homography` maps frame to rectified/canonical board; `board_to_frame_homography` maps board pixels to the current frame.
- Canonical dimensions are populated only when current geometry and orientation are resolved. Word paths are usable only when `results_trusted` is true.
- `result_revision` changes when canonical overlay data or validity changes, but not for ordinary pose-only movement. Cache canonical paths by revision and project them with the current inverse homography every frame. Hide overlay content whenever results are untrusted.

T4 does not provide a 3D pose, camera calibration, depth, pose smoothing, occlusion-aware drawing, display integration, or the final application entry point. Those are T5 responsibilities.

## Experimental results

### Standalone live tracker — real camera

Source: [standalone tracking summary](../experiments/t4/tracking_debug/run_20261215_231200_794500/tracking_summary.json) and its [metrics CSV](../experiments/t4/tracking_debug/run_20261215_231200_794500/tracking_metrics.csv).

| Measurement | Recorded result |
|---|---:|
| Camera frame size | 1280×720 |
| Processed frames | 1,946 |
| Tracking updates | 1,627 successful, 2 failures |
| Detection attempts / successes | 644 / 255 (33.08% of all frames) |
| Median tracker processing time | 11.83 ms |
| Median capture-to-display-submit loop | 22.45 ms (44.54 FPS) |
| Reacquisition | 1 event; 171.98 ms |
| Ground-truth corner error | Not available |

This diagnostic's displayed-loop timing ends at `cv2.imshow` submission and excludes `waitKey`, vsync, and physical display presentation. It did not mark a stable measurement interval. Its internal RANSAC reprojection error is not ground-truth tracking accuracy.

### Synthetic geometry and tracking

The geometry benchmark includes generated ground-truth corners and homographies. The sequence results below summarize both example boards; error is the maximum reported corner error across each sequence, and drift is the maximum absolute change in corner error from the sequence's initial estimate.

| Synthetic sequence | Successful updates | Max corner error | Max accumulated drift |
|---|---:|---:|---:|
| Gradual in-plane rotation (0–30°) | 12/12 | 1.94 px | 0.113 px |
| Increasing/decreasing scale | 16/16 | 3.92 px | 2.292 px |
| Gradual horizontal tilt | 20/20 | 3.07 px | 0.215 px |
| Gradual vertical tilt | 20/20 | 3.08 px | 0.170 px |

These are short synthetic sequences over the benchmark's tested scenes. They do not establish drift bounds for long-running live use.

### Rotation, distance, and tilt — synthetic

Rotation tested both examples at 25 angles from 0° through 360° in 15° increments (32 px projected cell pitch). All **50/50** cases met the benchmark's acceptance criterion (letter accuracy ≥0.95, correct dimensions, resolved orientation). Across angles, corner error varied; at several angles the mean-corner error rose above 5 px even though letter/dimension/orientation acceptance still passed.

Distance results below show each example at the tested pitch. “Accepted” uses the benchmark's combined letter/dimension/orientation criterion.

| Source-cell pitch | Example 1 | Example 2 |
|---:|---|---|
| 8 px | Fail: grid not detected | Fail: grid not detected |
| 10 px | Fail: grid not detected | Fail: grid not detected |
| 12 px | Fail: grid not detected | Fail: 0.792 letter accuracy |
| 16 px | Fail: 0.880 accuracy, 0.625 word completeness | Fail: 0.778 accuracy, 0.625 completeness |
| 20 px | Fail: 0.910 accuracy, 0.750 completeness | Fail: 0.917 accuracy, 0.750 completeness |
| 24 px | Pass: 0.980 accuracy, all 8 words | Pass: 0.958 accuracy, all 8 words |
| 32 px | Pass: 0.990 accuracy, all 8 words | Pass: 0.951 accuracy, all 8 words |
| 40 px | Pass: 0.990 accuracy, 7/8 words | Fail: 0.944 accuracy, all 8 words |

The smallest tested pitch accepted for both examples was about 24 px. The 40 px example-2 result demonstrates that acceptance is not monotonic in distance/pitch: a larger rendered board can still fail letter accuracy. This is a threshold for these synthetic scenes and acceptance rules, not a universal minimum readable print size.

Tilt limits are also non-monotonic. The first value is the greatest angle passing continuously from 0° in the tested 5° sweep; the second is the highest isolated passing value anywhere in that sweep. This distinction prevents a single non-consecutive pass from being presented as a stable limit.

| Example | Horizontal: continuous / isolated pass | Vertical: continuous / isolated pass |
|---|---:|---:|
| Example 1 | 60° / 60° | 55° / 55° |
| Example 2 | 35° / 60° | 5° / 55° |

Example 2 failed at 40° horizontal yet passed again from 45° to 60°; vertically it failed at 10° and passed again from 15° through 55°. The benchmark tested each angle independently on synthetic scenes; neither “isolated” value should be treated as a physical camera limit.

### Occlusion and lighting — synthetic

The occlusion benchmark evaluates eight-frame sequences with hand/pen-like masks, contiguous/distributed patterns, and static/moving occluders. Each cell below reports a selected representative condition for each example.

| Synthetic condition | Example 1 tracking | Example 2 tracking |
|---|---:|---:|
| 25% contiguous static hand | 8/8; median corner error 2.534 px | 8/8; median corner error 3.073 px |
| 25% contiguous moving hand with board motion | 8/8; median error 2.580 px | 8/8; median error 3.109 px |
| 35% contiguous static hand | 8/8 | 8/8 |
| 35% distributed moving pen-like mask | 5/8; one reacquisition | 8/8 |

Not every 35% configuration fails: the distributed moving pen-like condition is a deliberately difficult synthetic pattern, while contiguous static-hand conditions retained all eight updates. This is not a tested “maximum occlusion” guarantee.

The lighting table compares the full-solver baseline and CLAHE on two synthetic examples; accuracy and word completeness are means across the two.

| Condition | Baseline accuracy / word completeness | CLAHE accuracy / word completeness |
|---|---:|---:|
| Clean | 0.983 / 1.000 | 0.990 / 1.000 |
| Brightness shift | 0.983 / 1.000 | 0.986 / 1.000 |
| Reduced contrast | 0.983 / 1.000 | 0.986 / 1.000 |
| Gradient | 0.972 / 1.000 | 0.983 / 1.000 |
| Shadow | 0.979 / 0.938 | 0.990 / 1.000 |
| Combined | 0.993 / 1.000 | 0.990 / 1.000 |

Each method detected both synthetic grids in these cases. Small differences across only two examples do not establish CLAHE as universally superior.

### Temporal voting, caching, and replacement

In the retained temporal compatibility scenarios, each clean, 25%-occlusion, and shadow sequence for both examples yielded three accepted voting observations from four recognition-eligible frames and reached consensus readiness. Under the synthetic motion-blur condition, neither example produced an eligible frame or voting consensus. These scenarios exercise quality gating; they are not character-level camera accuracy tests.

| Evidence | Outcome |
|---|---|
| Final integrated camera retest | 1 exact consensus search, 1 cache miss, 43 cache hits |
| Earlier `final_validation` camera run | 1 exact search, 1 cache miss, 60 cache hits |
| Unit/integration suite | Includes deterministic cache context, matrix-change, invalidation, and reuse tests |
| Synthetic replacement/occlusion scenarios | Stable board, 25% occlusion, and shadow did not confirm replacement; physical replacement was not tested |

The older `final_validation` metrics CSV recorded 306 frames with replacement suspicion, in four observed spans of 30, 30, 30, and 216 frames, and no confirmed replacement. That run predates the final same-frame verification result and does not contain the newer dedicated verification counters. In the later `final_retest`, the summary records one suspicion episode, one resolution, one verification check, zero separate verification-recognition calls, and zero-frame (same-frame) resolution. The later CSV contains no end-of-frame suspected state because the suspicion cleared within that frame. These are observations from two different-length runs, not a controlled A/B experiment or proof that verification alone caused the difference. Genuine physical replacement was not tested.

### Final integrated LiveSolver — real camera

These retained measurements predate the conservative refactor and R1 through R5. They have not been revalidated on a camera after the changes.

Source: [final retest summary](../experiments/t4/live_solver/final_retest/summary.json), [per-frame metrics](../experiments/t4/live_solver/final_retest/live_solver_metrics.csv), and the earlier [final validation summary](../experiments/t4/live_solver/final_validation/summary.json).

| Measurement | Final retest |
|---|---:|
| Actual camera resolution | 1280×720 |
| Recorded frames | 1,100 |
| Median complete-loop FPS | 19.61 |
| Complete-loop latency | p50 51.00 ms; p90 119.07 ms |
| Marked stable interval | 644 frames |
| Full detections in stable interval | 107/644 = 16.61% |
| Full-detection ratio over all frames | 195/1,100 = 17.73% |
| Tracking updates | 929/930 successful; 1 failure |
| Consensus/cache | 1 search, 1 miss, 43 hits |
| Replacement suspicion | 1 episode; resolved in the same frame; no confirmation |
| Words | 7/8 physically present found; `EDGE` missed; absent `ROBOT` rejected |

The earlier `final_validation` run recorded 2,297 frames, 21.64 median complete-loop FPS, a 511-frame stable interval with 85 detections (16.63%), and 980/981 successful tracking updates. The metrics are device- and run-specific; they do not establish T5 integrated rendering performance.

## Limitations and error analysis

- **Recognition:** Similar-looking letters can still be confused. The latest camera run found seven of eight present words and missed `EDGE`; the absent requested word `ROBOT` was correctly rejected. A trusted cache stabilizes prior committed results but does not make the underlying recognition infallible.
- **Quality rejection versus tracking loss:** Blur or motion gating can reject a frame for new recognition while the optical-flow track remains valid and prior cached results remain trusted. Actual tracking loss is a separate tracker failure; it invalidates stale geometry/results and requires reacquisition.
- **Drift and reanchoring:** RANSAC's inlier/reprojection checks validate local fit, not ground-truth board pose. The standalone camera run has no ground-truth corners. Scheduled detector reanchoring is bounded by correspondence and displacement thresholds, and material corrections restart temporal stability; gradual accumulated error or an unavailable/rejected detector correction remains possible.
- **Synthetic geometry is not monotonic:** Example 2 failed at a tested 40 px source pitch after passing at 32 px. Tilt sweeps likewise include isolated higher-angle passes after failures. These outcomes depend on scene content, rendered scale, detector thresholds, letter accuracy, and the benchmark acceptance rule.
- **Occlusion and illumination:** Synthetic masks and image transformations approximate selected conditions. They do not establish performance under arbitrary hands, glare, print variation, shadows, camera auto-exposure, or motion blur.
- **Replacement:** Replacement evidence is synthetic only. No second printed puzzle was available, so genuine physical paper replacement was not tested.
- **Configuration traceability:** Historical live summaries preserve actual resolution and headline metrics, but omit some effective CLI settings and camera hardware details. Record hardware, driver, all flags, lighting, focus, and scene conditions in future runs.
- **T5 performance:** The 19.61 FPS figure is for the T4 diagnostic loop, not the final projected/rendered T5 application. Final integrated T5 performance has not been measured.

## T4 deliverable checklist

| T4 contribution | Status |
|---|---|
| Five-state streaming lifecycle and loss/reacquisition handling | Implemented and covered by tests |
| Sparse planar tracking with LK forward-backward checks, RANSAC, distribution checks, and replenishment | Implemented; synthetic sequences and a real-camera diagnostic recorded |
| Motion/sharpness recognition gating | Implemented; automated tests, synthetic temporal cases, and real-camera observation recorded |
| Five-frame per-cell voting, committed-letter hysteresis, and cached exact/tolerant results | Implemented and tested; one-search/multiple-cache-hit live measurements retained |
| Synthetic rotation, distance, tilt, occlusion, lighting, tracking, and replacement evidence | Reproducible benchmark source and curated summaries/CSVs retained |
| Integrated live-camera metrics and evidence limits | Retained for `final_validation` and `final_retest`; not universal performance claims |
| Public T5 frame-result and coordinate contract | Documented in [`T5_HANDOFF.md`](T5_HANDOFF.md) |
| Complete regression suite | 271 tests passed before R1, 280 after R1 and 281 after R2 through R5 |
| Physical puzzle replacement and arbitrary-scene camera validation | Not completed; physical replacement was not available/tested |
| T5 overlay drawing, smoothing, occlusion-aware rendering, and application entry point | Team-wide remaining implementation |
| Final team PDF/report assembly and live demo recording | Team-wide remaining deliverables; this Markdown report is a technical contribution, not the final PDF or recording |

## Reproduction and validation

From the repository root on Windows PowerShell, install dependencies as described in the README, then run tests:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Run synthetic benchmarks into a new temporary directory so the retained evidence is not overwritten:

```powershell
$runRoot = Join-Path $env:TEMP ("ar-word-search-t4-" + [guid]::NewGuid().ToString("N"))
.\.venv\Scripts\python.exe -B -m ar_wordsearch.geometry_benchmark --mode all --out (Join-Path $runRoot "geometry")
.\.venv\Scripts\python.exe -B -m ar_wordsearch.robustness_benchmark --mode all --out (Join-Path $runRoot "robustness")
```

For a live-camera retest using the recorded 1280×720 request and 100 sharpness threshold, use a unique output path:

```powershell
$liveOut = Join-Path $env:TEMP ("ar-word-search-t4-live-" + [guid]::NewGuid().ToString("N"))
.\.venv\Scripts\python.exe -B -m ar_wordsearch.live_solver_debug --source 0 --words words.txt --width 1280 --height 720 --sharpness-threshold 100 --out $liveOut
```

These commands reproduce procedures, not the same physical camera, scene, hardware, or exact live measurements. The camera driver may return a different resolution.
