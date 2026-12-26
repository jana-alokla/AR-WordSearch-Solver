# T5 Handoff: LiveSolver Public Interface

## Status and architecture

T4 provides a headless, per-frame coordinator. `LiveSolver` combines grid detection and rectification (T2), letter recognition, orientation resolution and exact/tolerant word search (T3), and T4 tracking, quality gating, temporal voting, committed-matrix caching, and puzzle-replacement verification. It does not own camera capture or a GUI.

The integrated app checks the grid every frame. In TRACK it runs full
detection and schedules OCR every four frames. Between full validations
it checks the current outline and optical flow. Visibility updates every
frame. The standalone diagnostic below retains its original cadence.
`LiveFrameResult.occluded_cells` is a read-only boolean grid in canonical
orientation. It is refreshed independently of the solution revision.
See [T5.4](T5_4_NOTES.md) for visibility, projection and voting.

## Imports, setup, and validated starting settings

```python
import cv2
import numpy as np

from ar_wordsearch.live_solver import LiveSolver, LiveSolverConfig
from ar_wordsearch.perspective import transform_points
from ar_wordsearch.word_search import load_words
```

Construct one solver per active puzzle/camera stream. The validated real-camera run requested 1280×720 and used a sharpness threshold of 100. Start with the existing cadence and lighting defaults (`detection_interval_frames=6`, `track_recognition_interval_frames=12`, `lighting_strategy="clahe"`); confirm the camera's *actual* resolution and calibrate sharpness for the camera, focus, distance, and lighting. The captured run did not record every effective setting or the camera hardware, so these are starting settings, not a complete reproducibility record or a performance guarantee.

```python
solver = LiveSolver(
    load_words("words.txt"),
    config=LiveSolverConfig(
        sharpness_threshold=100,
        detection_interval_frames=6,
        track_recognition_interval_frames=12,
        lighting_strategy="clahe",
    ),
)
```

`LiveSolver.process_frame(frame, *, frame_id=None, timestamp=None)` accepts a nonempty `uint8` BGR frame and returns a `LiveFrameResult`. If supplied, frame IDs must be unique and increasing; timestamps must be finite and nondecreasing. Omitting them uses the solver's increasing frame IDs and a monotonic clock. `reset()` invalidates the current puzzle results and begins a new puzzle generation; subsequent frame IDs continue increasing. `metrics_snapshot()` returns a fresh `dict[str, Any]` with cumulative counters and current metrics.

## Minimal frame-processing consumer

This example intentionally does not draw an overlay. It keeps canonical paths only while results are trusted, rebuilds that canonical path cache only when `result_revision` changes, and reprojects the cached cell centers with the **current frame's** homography on every frame.

```python
capture = cv2.VideoCapture(0)
if not capture.isOpened():
    raise RuntimeError("Could not open camera 0")

capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cached_revision = None
canonical_paths = ()
try:
    while True:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("Camera frame read failed")

        result = solver.process_frame(frame)
        geometry_available = (
            result.canonical_rows is not None
            and result.canonical_cols is not None
            and result.canonical_cell_size_px is not None
            and result.board_to_frame_homography is not None
        )
        if not result.tracking_valid or not result.results_trusted or not geometry_available:
            canonical_paths = ()
            cached_revision = None
            continue

        if result.result_revision != cached_revision:
            canonical_paths = result.canonical_paths
            cached_revision = result.result_revision

        projected_paths = []
        size = result.canonical_cell_size_px
        for path in canonical_paths:
            centers_xy = np.asarray([
                (
                    col * size + (size - 1) / 2,
                    row * size + (size - 1) / 2,
                )
                for row, col in path.cells
            ], dtype=np.float64)
            frame_centers_xy = transform_points(
                centers_xy, result.board_to_frame_homography,
            )
            projected_paths.append((path, frame_centers_xy))

        exact_words = tuple(
            item.word for item in result.search_results if item.status == "exact"
        )
        uncertain_words = tuple(
            item.word for item in result.search_results if item.status == "uncertain"
        )
        missing_words = tuple(
            item.word for item in result.search_results if item.status == "not_found"
        )
        # T5 can draw projected_paths and use the word lists as needed.
        processing_ms = result.metrics["processing_time_ms"]
finally:
    capture.release()
```

If `results_trusted` becomes false, clear or hide all result-derived overlay content immediately. Do not retain old paths as visible/trusted. If geometry fields or the homography are `None`, do not project. Tracking validity alone does not mean canonical orientation or trusted word results are available.

## Coordinate and validity contract

- Input frames are BGR `uint8`; frame points and `board_corners_xy` use `(x, y)` pixel coordinates.
- Canonical word paths and `SearchResult` cell coordinates use zero-based `(row, col)`, with row increasing downward and column increasing rightward.
- The canonical board is the orientation-corrected, square-cell grid. Its pixel width is `canonical_cols * canonical_cell_size_px`; its height is `canonical_rows * canonical_cell_size_px`.
- For a cell `(row, col)` and cell size `s`, its canonical pixel center is `(col*s + (s-1)/2, row*s + (s-1)/2)`. This matches T2 cell-map pixel-center semantics, including even cell sizes.
- `frame_to_board_homography` maps frame `(x, y)` pixels to the current rectified board `(x, y)` pixels. `board_to_frame_homography` maps those board pixels back to the current frame; they are inverses up to numerical precision. They are `None` when tracking is invalid. If `orientation_resolved` is true, these homographies use the canonical orientation. Before orientation is resolved (for example after replacement), they may describe the detected but not yet canonical rectified board; T5 must not project canonical word paths unless the canonical dimension fields are present and `results_trusted` is true. Use the current `board_to_frame_homography` every frame to account for tracked camera/board motion; do not cache projected frame coordinates with the canonical paths.
- `orientation_angle` is the clockwise corrective rotation selected from the rectified grid. The homographies and dimensions in a `LiveFrameResult` use that same canonical orientation.
- `tracking_valid` reports the tracker's current tracking validity. Canonical geometry is available only when tracking is valid, orientation is resolved, and the canonical map can be formed; otherwise all five canonical dimension fields are `None`. Homographies remain `None` while tracking is invalid; when tracking is valid but orientation is unresolved, they refer only to the noncanonical rectified board and must not be used with canonical word paths.
- Word results are usable only when `results_trusted` is true. In untrusted results, `cache_result` and `recognized_matrix` are `None`, and `canonical_paths`/`search_results` are empty. `committed_matrix` may still contain the last matrix while untrusted; consumers must gate it on `results_trusted`.
- A temporary quality rejection while tracking an already trusted board does not by itself invalidate its cached word results. The solver may keep `results_trusted` true and retain paths while declining a new recognition observation. Replacement suspicion withholds results; confirmed replacement invalidates them and clears canonical orientation; tracking loss clears geometry and results. Results become usable again only after a new trusted result is produced.

`board_corners_xy` and `feature_points_xy` are in frame coordinates. Board corner ordering is not the canonical path coordinate system; use the homography and canonical dimensions rather than assuming corner indices correspond to a particular canonical corner.

## Words and path access

`search_results` contains one `SearchResult` per requested word. Its `status` is `exact`, `uncertain`, `not_found`, or `ambiguous`. Exact matches are in `exact_matches`; uncertain alternatives are in `tolerant_matches`, with candidate substitutions. `canonical_paths` is the convenient drawable-path collection: each `CanonicalWordPath` has a `word`, `status` (`exact` or `uncertain`), `start`, `direction`, `cells`, and `substitutions`. Exact and uncertain paths both use canonical `(row, col)` cells. Missing and ambiguous words have no drawable path.

The committed trusted letter grid is `recognized_matrix`; `committed_matrix` is the temporal committer's current value and should also be treated as valid only when `results_trusted` is true. `consensus_matrix` is the current temporal vote, not necessarily the committed/trusted matrix.

## Overlay revision semantics

`result_revision` is a monotonically increasing, solver-lifetime integer. Compare it with the previous frame result:

- A different revision means the canonical result snapshot changed and T5 should rebuild its cached canonical overlay data.
- The signature includes puzzle generation, tracking validity, canonical rows/columns/cell size/orientation, trust/invalidation state, committed and recognized matrices, and search results/paths.
- It advances for initial result publication, changed committed/drawable results, canonical geometry changes, tracking-validity changes or loss, confirmed replacement, explicit reset, and restoration of trusted results.
- It deliberately excludes the changing frame homography and ordinary pose updates. Reproject cached canonical data using the latest homography every frame without rebuilding the canonical paths.
- `reset()` advances the revision and puzzle generation; the next `LiveFrameResult` carries the updated revision. Revision values do not reset when a puzzle is reset.

On any untrusted result, hide or clear the overlay regardless of whether the revision changed. When trusted results are restored, the revision advances, allowing T5 to rebuild.

## Public `LiveFrameResult` fields

The fields below are the dataclass API and types. New fields are appended with defaults to retain compatibility for existing positional construction; solver-produced results populate them explicitly.

| Field | Type |
|---|---|
| `frame_id` | `int` |
| `state` | `SolverState` |
| `status` | `str` |
| `message` | `str` |
| `image_width` | `int` |
| `image_height` | `int` |
| `board_corners_xy` | `np.ndarray \| None` |
| `feature_points_xy` | `np.ndarray` |
| `tracking_result` | `TrackingResult \| None` |
| `quality_result` | `FrameQualityResult \| None` |
| `voting_result` | `TemporalVotingResult \| None` |
| `matrix_commit_result` | `TemporalMatrixCommitResult \| None` |
| `raw_letter_readings` | `tuple[tuple[LetterReading, ...], ...] \| None` |
| `raw_letter_matrix` | `tuple[str, ...] \| None` |
| `consensus_matrix` | `tuple[str, ...] \| None` |
| `committed_matrix` | `tuple[str, ...] \| None` |
| `cache_result` | `CacheResult \| None` |
| `replacement_result` | `PuzzleReplacementResult \| None` |
| `replacement_status` | `str` |
| `replacement_suspected` | `bool` |
| `replacement_confirmed` | `bool` |
| `orientation_resolved` | `bool` |
| `orientation_angle` | `int \| None` |
| `orientation_reason` | `str \| None` |
| `recognized_matrix` | `tuple[str, ...] \| None` |
| `canonical_paths` | `tuple[CanonicalWordPath, ...]` |
| `search_results` | `tuple[SearchResult, ...]` |
| `results_trusted` | `bool` |
| `frame_to_board_homography` | `np.ndarray \| None` |
| `board_to_frame_homography` | `np.ndarray \| None` |
| `detection_attempted` | `bool` |
| `detection_succeeded` | `bool \| None` |
| `reanchor_accepted` | `bool \| None` |
| `stage_timings_ms` | `dict[str, float]` |
| `metrics` | `dict[str, Any]` |
| `puzzle_generation` | `int` |
| `tracking_valid` | `bool` |
| `canonical_rows` | `int \| None` |
| `canonical_cols` | `int \| None` |
| `canonical_cell_size_px` | `int \| None` |
| `canonical_board_width_px` | `int \| None` |
| `canonical_board_height_px` | `int \| None` |
| `result_revision` | `int` |
| `occluded_cells` | `np.ndarray \| None` |
| `occluded_pixels` | `np.ndarray \| None` |

`puzzle_generation` identifies a puzzle lifecycle and changes on reset, confirmed replacement, and detected grid-size changes. `result_revision` identifies changes in the public overlay snapshot within that lifecycle.

## Performance and limitations

Per-frame timings are available in `stage_timings_ms`; `metrics` contains the cumulative `metrics_snapshot()` values plus current-frame status and quality details. `solver.metrics_snapshot()` can also be called directly. These are CPU processing measurements; T5 should measure capture, display, and rendering costs separately.

The final retained camera retest requested 1280×720 and measured 19.61 median complete-loop FPS, a 16.61% full-detection ratio during its marked stable interval, and 929/930 successful tracking updates. It found seven of eight physically present words, missed `EDGE`, and correctly rejected the intentionally absent `ROBOT`. Similar-letter recognition errors remain. Those values are one camera run, not a hardware-independent target. Replacement was tested synthetically only; genuine physical paper replacement was not tested.

The geometry is planar. The integrated app and its controls are documented in the [README](../README.md).
