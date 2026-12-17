"""T4 streaming diagnostic; retains the earlier T3 snapshot diagnostic."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import cv2
import numpy as np

LIVE_WINDOW_NAME = "AR Word Search - Live Solver Debug"
REPLACEMENT_ROW_FIELDS = (
    ("replacement_changed_cell_count", "changed_cell_count"),
    ("replacement_changed_cell_fraction", "changed_cell_fraction"),
    ("replacement_comparable_cell_count", "comparable_cell_count"),
    ("replacement_comparable_cell_fraction", "comparable_cell_fraction"),
    ("replacement_similarity_min", "similarity_min"),
    ("replacement_similarity_p10", "similarity_p10"),
    ("replacement_similarity_median", "similarity_median"),
    ("replacement_similarity_p90", "similarity_p90"),
    ("replacement_similarity_max", "similarity_max"),
    ("replacement_changed_cells_by_quadrant", "changed_cells_by_quadrant"),
    ("replacement_changed_quadrants", "changed_quadrants"),
    ("replacement_confirmation_count", "consecutive_replacement_confirmations"),
    ("replacement_changed_letter_count", "changed_letter_count"),
    ("replacement_changed_letter_fraction", "changed_letter_fraction"),
    ("replacement_comparable_letter_count", "comparable_letter_count"),
    ("replacement_comparable_letter_fraction", "comparable_letter_fraction"),
    ("replacement_changed_letters_by_quadrant", "changed_letters_by_quadrant"),
    ("replacement_changed_letter_quadrants", "changed_letter_quadrants"),
    ("replacement_content_confirmations", "consecutive_content_confirmations"),
    ("replacement_content_evidence_status", "content_evidence_status"),
    ("replacement_letter_observation_frame_id", "letter_observation_frame_id"),
    ("replacement_reanchor_frame_id", "reanchor_frame_id"),
    ("replacement_reanchor_accepted", "reanchor_accepted"),
    ("replacement_reanchor_max_corner_displacement_px",
     "reanchor_max_corner_displacement_px"),
    ("replacement_canonical_cell_identity", "canonical_cell_identity"),
    ("replacement_canonical_correspondence_valid", "canonical_correspondence_valid"),
)


@dataclass(frozen=True)
class SampleResult:
    directory: Path
    returncode: int
    elapsed_ms: float
    message: str
    overlay: np.ndarray | None = None


def solve_snapshot(frame: np.ndarray, words: Path, directory: Path,
                   timeout: float = 60.0) -> SampleResult:
    """Use the already verified visual-debug CLI on a frozen, unmodified frame."""
    directory.mkdir(parents=True, exist_ok=False)
    source = directory / 'capture.png'
    output = directory / 'result'
    if not cv2.imwrite(str(source), frame):
        raise OSError(f'Cannot save {source}')
    start = time.perf_counter()
    command = [sys.executable, '-B', '-m', 'ar_wordsearch.solver_visual_debug',
               '--source', str(source.resolve()), '--words', str(words.resolve()),
               '--out', str(output.resolve())]
    try:
        proc = subprocess.run(command, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', timeout=timeout,
                              check=False)
        log = proc.stdout + '\n' + proc.stderr
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        log = f'Solver exceeded timeout ({timeout:g} seconds)'
        rc = 124
    except OSError as exc:
        log = f'Cannot launch solver: {exc}'
        rc = 1
    elapsed = (time.perf_counter() - start) * 1000
    (directory / 'solver.log').write_text(log, encoding='utf-8')
    overlay_path = output / 'overlay.png'
    overlay = cv2.imread(str(overlay_path)) if overlay_path.is_file() else None
    result_path = output / 'solver_result.json'
    result_status = None
    valid_json = False
    if result_path.is_file():
        try:
            data = json.loads(result_path.read_text(encoding='utf-8-sig'))
            if isinstance(data, dict):
                valid_json = True
                result_status = data.get('status')
        except (ValueError, OSError):
            pass
    if rc == 0 and overlay is not None and valid_json:
        message = f'Solver output ready (status={result_status or "see JSON"})'
    else:
        if rc == 0:
            rc = 1
        message = f'No complete overlay/JSON (exit={rc}); see solver.log'
    (directory / 'capture_info.json').write_text(json.dumps({
        'width': int(frame.shape[1]), 'height': int(frame.shape[0]),
        'diagnostic_wall_ms': elapsed, 'returncode': rc,
        'solver_status': result_status, 'message': message,
    }, indent=2), encoding='utf-8')
    return SampleResult(directory, rc, elapsed, message, overlay)


def fit_display(image: np.ndarray, max_width: int = 1000,
                max_height: int = 760) -> np.ndarray:
    """Resize only a display copy; saved evidence retains its original pixels."""
    h, w = image.shape[:2]
    scale = min(1., max_width / w, max_height / h)
    if scale == 1.:
        return image.copy()
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def panel(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    view = fit_display(frame)
    # Put status below, not on the input passed to the solver.
    view = cv2.copyMakeBorder(view, 0, 30 * len(lines) + 10, 0, 0,
                              cv2.BORDER_CONSTANT, value=(25, 25, 25))
    for i, line in enumerate(lines):
        cv2.putText(view, line, (12, view.shape[0] - 30 * (len(lines)-i) + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, .58, (240, 240, 240), 1, cv2.LINE_AA)
    return view


def open_camera(index: int, width: int, height: int):
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == 'win32' else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            return cap
        cap.release()
    raise RuntimeError(f'Cannot open camera {index}; close other camera apps or try --camera 1')


def snapshot_main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--words', type=Path, default=Path('words.txt'))
    p.add_argument('--out', type=Path, default=Path('experiments/t3/live_test'))
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--warmup', type=float, default=10., help='Seconds before first automatic capture')
    p.add_argument('--interval', type=float, default=5., help='Seconds after each result before next capture')
    p.add_argument('--samples', type=int, default=5, help='Number of captures; 0 means unlimited')
    p.add_argument('--hold', type=float, default=5., help='Seconds to show the last result before exit')
    p.add_argument('--timeout', type=float, default=60., help='Timeout per solver invocation')
    args = p.parse_args(argv)
    if args.samples < 0 or args.width <= 0 or args.height <= 0 or args.timeout <= 0 or min(args.warmup, args.interval, args.hold) < 0:
        p.error('Invalid camera size, sample count or timing')
    if not args.words.is_file():
        p.error(f'Words file not found: {args.words}')
    run = args.out / ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True, exist_ok=False)
    print(f'Evidence directory: {run}', flush=True)
    try:
        cap = open_camera(args.camera, args.width, args.height)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    preview_name = 'T3 Live Camera - automatic capture'
    result_name = 'T3 Solved Snapshot - frozen image, NOT tracking'
    executor = ThreadPoolExecutor(max_workers=1)
    pending = None
    count = 0
    completed = 0
    next_at = time.monotonic() + args.warmup
    finish_at = None
    status = 'Position the printed grid in view'
    result_view = None
    exit_code = 0
    try:
        cv2.namedWindow(preview_name, cv2.WINDOW_NORMAL)
        cv2.namedWindow(result_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(preview_name, 800, 500)
        cv2.resizeWindow(result_name, 800, 550)
        cv2.moveWindow(preview_name, 10, 40)
        cv2.moveWindow(result_name, 820, 40)
        blank = np.zeros((220, 650, 3), dtype=np.uint8)
        result_view = panel(blank, ['Waiting for first solved snapshot'])
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError('Cannot read camera frame')
            now = time.monotonic()
            if pending is not None and pending.done():
                completed += 1
                try:
                    result = pending.result()
                    status = f'Sample {count}: {result.message}'
                    print(f'{result.directory}: {result.message} | {result.elapsed_ms:.1f} ms diagnostic wall', flush=True)
                    if result.overlay is not None:
                        result_view = panel(result.overlay, [f'Solved snapshot {count} - not a live overlay'])
                    else:
                        result_view = panel(blank, [f'Sample {count}: no overlay; see solver.log'])
                    if result.returncode != 0:
                        exit_code = 1
                except Exception as exc:
                    status = f'Sample {count} failed; see terminal'
                    print(f'{status}: {exc}', file=sys.stderr, flush=True)
                    result_view = panel(blank, [status])
                    exit_code = 1
                pending = None
                next_at = now + args.interval
                if args.samples and completed >= args.samples:
                    finish_at = now + args.hold
            if finish_at is not None and now >= finish_at:
                break
            if pending is not None:
                countdown = 'Solving frozen sample; live preview continues'
            elif finish_at is not None:
                countdown = f'Finished. Closing in {max(0, finish_at-now):.1f}s'
            else:
                countdown = f'Next capture in {max(0, next_at-now):.1f}s | S optional | Q/ESC exit'
            cv2.imshow(preview_name, panel(frame, [f'Camera {frame.shape[1]}x{frame.shape[0]} | samples {completed}/{args.samples or "unlimited"}', countdown, status]))
            cv2.imshow(result_name, result_view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break
            if pending is None and finish_at is None and (now >= next_at or key in (ord('s'), ord('S'))):
                count += 1
                sample_dir = run / f'sample_{count:03d}'
                pending = executor.submit(solve_snapshot, frame.copy(), args.words, sample_dir, args.timeout)
                status = f'Solving sample {count}'
                # Avoid showing an older successful overlay as this sample's result.
                result_view = panel(blank, [status])
    except KeyboardInterrupt:
        print('Stopped by user', flush=True)
    except (RuntimeError, cv2.error) as exc:
        print(f'Camera diagnostic error: {exc}', file=sys.stderr, flush=True)
        exit_code = 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
        # A running solve is allowed to finish so its evidence is not corrupted.
        executor.shutdown(wait=True)
        if pending is not None:
            try:
                result = pending.result()
                print(f'Last sample: {result.directory} | {result.message}', flush=True)
            except Exception as exc:
                print(f'Last sample failed: {exc}', file=sys.stderr, flush=True)
    print(f'Finished. Evidence: {run}', flush=True)
    return exit_code


def _draw_live_frame(frame, result, fps, measurement_active):
    display = frame.copy()
    if result.board_corners_xy is not None:
        corners = np.round(result.board_corners_xy).astype(np.int32)
        cv2.polylines(display, [corners.reshape(-1, 1, 2)], True, (0, 220, 0), 2)
    for x, y in result.feature_points_xy:
        cv2.circle(display, (round(float(x)), round(float(y))), 2, (255, 180, 0), -1)

    metrics = result.metrics
    quality = result.quality_result
    voting = result.voting_result
    quality_line = "quality unavailable"
    if quality is not None:
        rejected = ",".join(reason.name.lower() for reason in quality.rejection_reasons)
        quality_line = (
            f"stable={quality.geometrically_stable} blur={quality.blur_score!s} "
            f"eligible={quality.recognition_eligible}"
        )
        if rejected:
            quality_line += f" rejected={rejected}"
    vote_line = (
        f"votes {voting.accepted_observations}/5 ready={voting.consensus_ready}"
        if voting else "votes 0/5"
    )
    fps_text = f"{fps:.1f}" if fps is not None else "--"
    lines = [
        f"{result.state.name} | {result.status} | FPS {fps_text}",
        result.message,
        quality_line,
        vote_line,
        (
            f"detection {metrics['full_detection_attempts']} "
            f"ratio {metrics['full_detection_ratio']:.1%} | "
            f"recognition {metrics['recognition_calls']} "
            f"orientation {metrics['orientation_resolution_calls']} | "
            f"search exact/tolerant {metrics['consensus_exact_searches']}/"
            f"{metrics['tolerant_search_calls']}"
        ),
        (
            f"replacement {result.replacement_status} "
            f"suspected={result.replacement_suspected} "
            f"generation={metrics['puzzle_generation']}"
        ),
    ]
    replacement = result.replacement_result
    if replacement is not None:
        lines.append(
            "appearance changed/comparable="
            f"{replacement.changed_cell_fraction!s}/"
            f"{replacement.comparable_cell_fraction:.2f} "
            f"sim median={replacement.similarity_median!s} "
            f"letters changed/comparable="
            f"{replacement.changed_letter_fraction!s}/"
            f"{replacement.comparable_letter_fraction:.2f} "
            f"confirm={replacement.consecutive_replacement_confirmations}"
        )
        lines.append(
            f"letter evidence={replacement.content_evidence_status} "
            f"frame={replacement.letter_observation_frame_id} "
            f"changed={replacement.changed_letter_count}/"
            f"{replacement.comparable_letter_count}"
        )
    lines.append(
        f"reanchor frame={metrics['last_reanchor_frame_id']} "
        f"accepted={metrics['last_reanchor_accepted']} "
        f"max-corner-delta={metrics['last_reanchor_max_corner_displacement_px']!s} "
        f"quality-reset={metrics['last_reanchor_quality_reset']} "
        f"canonical={metrics['canonical_correspondence_valid']}"
    )
    lines.append(
        f"motion physical mean/max="
        f"{metrics['physical_corner_motion_mean_px']!s}/"
        f"{metrics['physical_corner_motion_max_px']!s} "
        f"quality confirmations={metrics['quality_confirmation_count']}"
    )
    def first_row(matrix):
        return matrix[0] if matrix else "--"

    lines.append(
        "letters raw/consensus/committed="
        f"{first_row(result.raw_letter_matrix)}/"
        f"{first_row(result.consensus_matrix)}/"
        f"{first_row(result.committed_matrix)} "
        f"coverage={metrics['consensus_coverage']!s}/"
        f"{metrics['committed_coverage']!s}"
    )
    if result.recognized_matrix:
        lines.extend(" ".join(row) for row in result.recognized_matrix[:8])
    else:
        lines.append(f"recognition: {result.status}")
    if result.search_results:
        for label, status in (
            ("found", "exact"), ("uncertain", "uncertain"), ("missing", "not_found"),
        ):
            words = [item.word for item in result.search_results if item.status == status]
            lines.append(f"{label}: {', '.join(words) if words else 'none'}")
    if measurement_active:
        lines.append("M: stable-scene measurement ACTIVE")

    line_height = 18
    panel_height = min(display.shape[0], line_height * len(lines) + 8)
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (display.shape[1], panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, .68, display, .32, 0, display)
    for index, line in enumerate(lines):
        cv2.putText(
            display, line[:150], (8, 17 + line_height * index),
            cv2.FONT_HERSHEY_SIMPLEX, .46, (240, 240, 240), 1, cv2.LINE_AA,
        )
    return display


def compare_same_frame_pipelines(frame, words_path, solver, frame_id):
    """Run one explicit T3 snapshot solve and compare it with live geometry."""
    from .orientation import rotate_cell_map
    from .solver import solve_image

    started = time.perf_counter()
    t3 = solve_image(frame, words_path)
    comparison = {
        "frame_id": frame_id,
        "frame_size_wh": [int(frame.shape[1]), int(frame.shape[0])],
        "t3_status": t3["status"],
        "t3_orientation": t3["orientation"],
        "t3_grid": t3["grid"],
        "t3_matrix": (
            ["".join(row) for row in t3["grid"]["recognized_matrix"]]
            if t3["grid"] and t3["grid"]["recognized_matrix"] else None
        ),
        "t3_refined_corners_xy": (
            t3["transforms"]["refined_corners_image_xy"]
            if t3["transforms"] else None
        ),
        "t3_homography_frame_to_warped": (
            t3["transforms"]["original_to_warped"]
            if t3["transforms"] else None
        ),
        "t3_timings_ms": t3["timings_ms"],
        "t3_word_statuses": [
            {"word": item["word"], "status": item["status"]}
            for item in t3["words"]
        ],
        "live_lighting_strategy": solver.config.lighting_strategy,
        "live_reader": {
            "type": type(solver.reader).__name__,
            "hole_weight": getattr(solver.reader, "hole_weight", None),
            "aspect_weight": getattr(solver.reader, "aspect_weight", None),
        },
        "live_orientation_angle": solver._orientation_angle,
        "live_grid": None,
        "live_tracked_corners_xy": (
            solver.tracker.board_corners_xy.tolist()
            if solver.tracker.board_corners_xy is not None else None
        ),
        "live_homography_frame_to_canonical_board": (
            solver.tracker.frame_to_board_homography.tolist()
            if solver.tracker.frame_to_board_homography is not None else None
        ),
        "live_unmodified_matrix": None,
        "live_configured_lighting_matrix": None,
        "live_matrix_mismatch_vs_t3": None,
        "t3_live_corner_error_px": None,
        "live_geometry_error": None,
    }

    try:
        grid, raw_map, live_map = solver._current_cell_maps(frame)
        if live_map is None:
            angle = (
                t3["orientation"]["selected_cw"]
                if t3["orientation"] and t3["orientation"]["resolved"] else None
            )
            if angle is not None:
                live_map = rotate_cell_map(raw_map, angle)
        if live_map is not None:
            unmodified = solver.reader.read_grid(live_map)
            prepared = solver._prepare_recognition_map(live_map)
            configured = solver.reader.read_grid(prepared)
            unmodified_matrix = tuple(
                "".join(reading.letter for reading in row)
                for row in unmodified
            )
            configured_matrix = tuple(
                "".join(reading.letter for reading in row)
                for row in configured
            )
            comparison.update({
                "live_grid": {
                    "rows": grid.rows,
                    "cols": grid.cols,
                    "cell_size_px": grid.cell_size,
                    "cell_crop_convention":
                        "full square cells; glyph normalization handles margins",
                    "warped_size_wh": [
                        int(grid.warped_grid.shape[1]),
                        int(grid.warped_grid.shape[0]),
                    ],
                    "homography_frame_to_unrotated_board": (
                        grid.homography.tolist() if grid.homography is not None else None
                    ),
                },
                "live_unmodified_matrix": list(unmodified_matrix),
                "live_configured_lighting_matrix": list(configured_matrix),
            })
            t3_matrix = tuple(comparison["t3_matrix"] or ())
            if t3_matrix and len(t3_matrix) == len(configured_matrix) and all(
                len(a) == len(b)
                for a, b in zip(t3_matrix, configured_matrix)
            ):
                comparison["live_matrix_mismatch_vs_t3"] = {
                    "unmodified_cells": sum(
                        a != b for row_a, row_b in zip(t3_matrix, unmodified_matrix)
                        for a, b in zip(row_a, row_b)
                    ),
                    "configured_lighting_cells": sum(
                        a != b for row_a, row_b in zip(t3_matrix, configured_matrix)
                        for a, b in zip(row_a, row_b)
                    ),
                    "total_cells": sum(map(len, t3_matrix)),
                }
    except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        comparison["live_geometry_error"] = f"{type(exc).__name__}: {exc}"

    t3_corners = comparison["t3_refined_corners_xy"]
    live_corners = comparison["live_tracked_corners_xy"]
    if t3_corners is not None and live_corners is not None:
        left = np.asarray(t3_corners, dtype=np.float64).reshape(4, 2)
        right = np.asarray(live_corners, dtype=np.float64).reshape(4, 2)
        candidates = []
        for reverse in (False, True):
            ordered = right[::-1] if reverse else right
            for shift in range(4):
                aligned = np.roll(ordered, shift, axis=0)
                errors = np.linalg.norm(left - aligned, axis=1)
                candidates.append((float(errors.mean()), float(errors.max()), reverse, shift))
        mean_error, max_error, reversed_order, shift = min(candidates)
        comparison["t3_live_corner_error_px"] = {
            "mean": mean_error,
            "max": max_error,
            "alignment_reversed": reversed_order,
            "alignment_shift": shift,
        }
    comparison["diagnostic_elapsed_ms"] = (
        time.perf_counter() - started
    ) * 1000
    return comparison


def live_main(argv=None) -> int:
    from .lighting import LIGHTING_METHODS
    from .live_solver import LiveSolver, LiveSolverConfig
    from .temporal_voting import TemporalMatrixCommitConfig
    from .sources import VideoSource
    from .temporal import TemporalConfig
    from .tracking_debug import _window_is_open

    parser = argparse.ArgumentParser(
        description="Live, headless-testable streaming word-search solver diagnostic",
    )
    parser.add_argument("--source", required=True, help="Camera index, video, image, or folder")
    parser.add_argument("--words", type=Path, default=Path("words.txt"))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--out", type=Path, default=Path("experiments/t4/live_solver"))
    parser.add_argument("--detection-interval", type=int, default=6)
    parser.add_argument("--lock-confirmations", type=int, default=2)
    parser.add_argument("--lost-timeout-seconds", type=float, default=2.0)
    parser.add_argument("--sharpness-threshold", type=float, default=None)
    parser.add_argument("--stable-confirmations", type=int, default=3)
    parser.add_argument("--max-mean-corner-displacement-px", type=float, default=1.5)
    parser.add_argument("--max-corner-displacement-px", type=float, default=3.0)
    parser.add_argument("--sharp-frame-confirmations", type=int, default=2)
    parser.add_argument("--lock-corner-tolerance-px", type=float, default=5.0)
    parser.add_argument("--reanchor-corner-tolerance-px", type=float, default=12.0)
    parser.add_argument("--reanchor-quality-reset-px", type=float, default=3.0)
    parser.add_argument("--recognition-interval", type=int, default=1)
    parser.add_argument("--track-recognition-interval", type=int, default=12)
    parser.add_argument("--replacement-check-interval", type=int, default=30)
    parser.add_argument("--replacement-verification-interval", type=int, default=6)
    parser.add_argument("--min-voting-agreement", type=float, default=.60)
    parser.add_argument("--matrix-correction-confirmations", type=int, default=3)
    parser.add_argument("--matrix-min-letter-confidence", type=float, default=.65)
    parser.add_argument("--matrix-min-letter-margin", type=float, default=.05)
    parser.add_argument("--lighting-strategy", choices=LIGHTING_METHODS, default="clahe")
    args = parser.parse_args(argv)
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive")
    if not args.words.is_file():
        parser.error(f"Words file not found: {args.words}")

    base_temporal = TemporalConfig()
    temporal = replace(
        base_temporal,
        max_mean_corner_displacement_px=args.max_mean_corner_displacement_px,
        max_corner_displacement_px=args.max_corner_displacement_px,
        stable_confirmations=args.stable_confirmations,
        sharpness_threshold=(
            args.sharpness_threshold
            if args.sharpness_threshold is not None
            else base_temporal.sharpness_threshold
        ),
    )
    config = LiveSolverConfig(
        detection_interval_frames=args.detection_interval,
        lock_confirmations=args.lock_confirmations,
        lost_timeout_seconds=args.lost_timeout_seconds,
        lock_corner_tolerance_px=args.lock_corner_tolerance_px,
        reanchor_corner_tolerance_px=args.reanchor_corner_tolerance_px,
        reanchor_quality_reset_px=args.reanchor_quality_reset_px,
        sharpness_threshold=args.sharpness_threshold,
        temporal_config=temporal,
        sharp_frame_confirmations=args.sharp_frame_confirmations,
        recognition_interval_frames=args.recognition_interval,
        track_recognition_interval_frames=args.track_recognition_interval,
        replacement_check_interval_frames=args.replacement_check_interval,
        replacement_verification_interval_frames=(
            args.replacement_verification_interval
        ),
        min_voting_agreement=args.min_voting_agreement,
        matrix_commit_config=TemporalMatrixCommitConfig(
            correction_confirmations=args.matrix_correction_confirmations,
            min_letter_confidence=args.matrix_min_letter_confidence,
            min_letter_margin=args.matrix_min_letter_margin,
        ),
        lighting_strategy=args.lighting_strategy,
    )
    solver = LiveSolver(args.words, config=config)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "live_solver_metrics.csv"
    summary_path = args.out / "summary.json"
    rows = []
    loop_ms_values = []
    processing_ms_values = []
    rolling = deque(maxlen=30)
    resolutions = set()
    stable_active = False
    stable_frames = stable_detections = stable_intervals = 0
    snapshot_comparison_paths = []
    started = time.perf_counter()
    exit_reason = "source_ended"
    frame_id = 0
    window_created = False
    try:
        with VideoSource(args.source, args.width, args.height) as source:
            cv2.namedWindow(LIVE_WINDOW_NAME, cv2.WINDOW_NORMAL)
            window_created = True
            while True:
                loop_started = time.perf_counter()
                capture_started = time.perf_counter()
                ok, frame = source.read()
                capture_ms = (time.perf_counter() - capture_started) * 1000
                if not ok or frame is None:
                    exit_reason = "source_ended"
                    break
                timestamp = time.perf_counter()
                result = solver.process_frame(
                    frame, frame_id=frame_id, timestamp=timestamp,
                )
                frame_id += 1
                resolutions.add((result.image_width, result.image_height))
                processing_ms = result.stage_timings_ms["total_ms"]
                processing_ms_values.append(processing_ms)
                preview_elapsed = (time.perf_counter() - loop_started) * 1000
                rolling.append(preview_elapsed)
                median_loop_ms = statistics.median(rolling) if rolling else None
                fps = (
                    1000 / median_loop_ms
                    if median_loop_ms and median_loop_ms > 0 else None
                )
                cv2.imshow(
                    LIVE_WINDOW_NAME,
                    _draw_live_frame(frame, result, fps, stable_active),
                )
                key = cv2.waitKey(1) & 0xFF
                snapshot_path = None
                snapshot_ms = None
                if key in (ord("s"), ord("S")):
                    comparison = compare_same_frame_pipelines(
                        frame, args.words, solver, result.frame_id,
                    )
                    snapshot_path = (
                        args.out / "snapshot_comparisons"
                        / f"frame_{result.frame_id:06d}.json"
                    )
                    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
                    snapshot_path.write_text(
                        json.dumps(comparison, indent=2, allow_nan=False),
                        encoding="utf-8",
                    )
                    snapshot_ms = comparison["diagnostic_elapsed_ms"]
                    snapshot_comparison_paths.append(str(snapshot_path))
                    print(
                        f"Same-frame T3/live comparison saved: {snapshot_path} "
                        f"({snapshot_ms:.1f} ms)",
                        flush=True,
                    )
                loop_ms = (time.perf_counter() - loop_started) * 1000
                loop_ms_values.append(loop_ms)
                if stable_active:
                    stable_frames += 1
                    stable_detections += int(result.detection_attempted)

                search = result.search_results
                quality = result.quality_result
                voting = result.voting_result
                replacement = result.replacement_result
                metrics = result.metrics
                replacement_fields = {
                    name: getattr(replacement, attribute) if replacement else None
                    for name, attribute in REPLACEMENT_ROW_FIELDS
                }
                rows.append({
                    "frame_id": result.frame_id,
                    "timestamp": timestamp,
                    "state": result.state.name,
                    "status": result.status,
                    "message": result.message,
                    "width": result.image_width,
                    "height": result.image_height,
                    "capture_ms": capture_ms,
                    "processing_ms": processing_ms,
                    "loop_ms": loop_ms,
                    "snapshot_comparison_ms": snapshot_ms,
                    "snapshot_comparison_path": (
                        str(snapshot_path) if snapshot_path else None
                    ),
                    "full_detection_attempted": result.detection_attempted,
                    "full_detection_succeeded": result.detection_succeeded,
                    "reanchor_accepted": result.reanchor_accepted,
                    "last_reanchor_frame_id": metrics["last_reanchor_frame_id"],
                    "last_reanchor_accepted": metrics["last_reanchor_accepted"],
                    "last_reanchor_max_corner_displacement_px":
                        metrics["last_reanchor_max_corner_displacement_px"],
                    "last_reanchor_quality_reset":
                        metrics["last_reanchor_quality_reset"],
                    "physical_corner_motion_mean_px":
                        metrics["physical_corner_motion_mean_px"],
                    "physical_corner_motion_max_px":
                        metrics["physical_corner_motion_max_px"],
                    "physical_cumulative_motion_mean_px":
                        metrics["physical_cumulative_motion_mean_px"],
                    "physical_cumulative_motion_max_px":
                        metrics["physical_cumulative_motion_max_px"],
                    "quality_confirmation_count":
                        metrics["quality_confirmation_count"],
                    "raw_letter_matrix": result.raw_letter_matrix,
                    "consensus_matrix": result.consensus_matrix,
                    "committed_matrix": result.committed_matrix,
                    "consensus_coverage": metrics["consensus_coverage"],
                    "raw_recognition_coverage": metrics["raw_recognition_coverage"],
                    "committed_coverage": metrics["committed_coverage"],
                    "pending_matrix_corrections":
                        metrics["pending_matrix_corrections"],
                    "canonical_cell_identity": metrics["canonical_cell_identity"],
                    "canonical_correspondence_valid":
                        metrics["canonical_correspondence_valid"],
                    "full_detection_ratio": metrics["full_detection_ratio"],
                    "recognition_calls": metrics["recognition_calls"],
                    "orientation_resolution_calls": metrics["orientation_resolution_calls"],
                    "orientation_trial_searches": metrics["orientation_trial_searches"],
                    "consensus_exact_searches": metrics["consensus_exact_searches"],
                    "tolerant_search_calls": metrics["tolerant_search_calls"],
                    "cache_hits": metrics["cache_hits"],
                    "cache_misses": metrics["cache_misses"],
                    "tracking_valid": metrics["tracking_valid"],
                    "tracking_update_attempts": metrics["tracking_update_attempts"],
                    "tracking_update_successes": metrics["tracking_update_successes"],
                    "tracking_update_success_rate": metrics["tracking_update_success_rate"],
                    "tracking_failures": metrics["tracking_failures"],
                    "reacquisition_count": metrics["reacquisition_count"],
                    "blur_score": quality.blur_score if quality else None,
                    "geometrically_stable": quality.geometrically_stable if quality else False,
                    "recognition_eligible": quality.recognition_eligible if quality else False,
                    "rejection_reasons": [
                        reason.name for reason in quality.rejection_reasons
                    ] if quality else [],
                    "voting_observations": voting.accepted_observations if voting else 0,
                    "voting_ready": voting.consensus_ready if voting else False,
                    "orientation_resolved": result.orientation_resolved,
                    "orientation_angle": result.orientation_angle,
                    "replacement_status": result.replacement_status,
                    "replacement_suspected": result.replacement_suspected,
                    "replacement_confirmed": result.replacement_confirmed,
                    "replacement_verification_pending":
                        metrics["replacement_verification_pending"],
                    "replacement_verification_recognition_calls":
                        metrics["replacement_verification_recognition_calls"],
                    "replacement_verification_checks":
                        metrics["replacement_verification_checks"],
                    "replacement_suspicion_current_frames":
                        metrics["replacement_suspicion_current_frames"],
                    "replacement_suspicion_latency_median_frames":
                        metrics["replacement_suspicion_latency_median_frames"],
                    "replacement_suspicion_latency_median_seconds":
                        metrics["replacement_suspicion_latency_median_seconds"],
                    **replacement_fields,
                    "results_trusted": result.results_trusted,
                    "found_words": [item.word for item in search if item.status == "exact"],
                    "uncertain_words": [
                        item.word for item in search if item.status == "uncertain"
                    ],
                    "missing_words": [
                        item.word for item in search if item.status == "not_found"
                    ],
                    "stage_timings_ms": result.stage_timings_ms,
                    "stable_measurement_active": stable_active,
                })

                if key in (ord("q"), ord("Q"), 27):
                    exit_reason = "keyboard_exit"
                    break
                if key in (ord("m"), ord("M")):
                    stable_active = not stable_active
                    if stable_active:
                        stable_intervals += 1
                    print(
                        "Stable-scene measurement "
                        + ("started" if stable_active else "stopped"),
                    )
                elif key in (ord("r"), ord("R")):
                    solver.reset()
                    print("Solver reset to SEARCH")
                if not _window_is_open(LIVE_WINDOW_NAME):
                    exit_reason = "window_closed"
                    break
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"Live solver diagnostic error: {exc}", file=sys.stderr, flush=True)
        exit_reason = f"error: {type(exc).__name__}: {exc}"
        return_code = 1
    else:
        return_code = 0
    finally:
        if window_created:
            cv2.destroyAllWindows()
        args.out.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            if rows:
                writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
                writer.writeheader()
                for row in rows:
                    writer.writerow({
                        key: json.dumps(value, allow_nan=False)
                        if isinstance(value, (dict, list, tuple)) else value
                        for key, value in row.items()
                    })
        elapsed = max(0.0, time.perf_counter() - started)
        median_loop_ms = statistics.median(loop_ms_values) if loop_ms_values else None

        def percentiles(values):
            if not values:
                return {"p50": None, "p90": None, "p95": None, "p99": None}
            values = np.asarray(values, dtype=np.float64)
            p50, p90, p95, p99 = np.percentile(values, [50, 90, 95, 99])
            return {
                "p50": float(p50), "p90": float(p90),
                "p95": float(p95), "p99": float(p99),
            }

        summary = {
            "source": args.source,
            "exit_reason": exit_reason,
            "frames_recorded": len(rows),
            "actual_resolutions_width_height": [
                {"width": w, "height": h} for w, h in sorted(resolutions)
            ],
            "median_fps_complete_loop": (
                1000 / median_loop_ms
                if median_loop_ms and median_loop_ms > 0 else None
            ),
            "overall_throughput_fps": len(rows) / elapsed if elapsed > 0 else None,
            "complete_loop_latency_ms": percentiles(loop_ms_values),
            "processing_latency_ms": percentiles(processing_ms_values),
            "stable_measurement": {
                "intervals": stable_intervals,
                "frames": stable_frames,
                "full_detection_attempts": stable_detections,
                "full_detection_ratio": (
                    stable_detections / stable_frames if stable_frames else None
                ),
            },
            "solver_metrics": solver.metrics_snapshot(),
            "latest_replacement_diagnostics": (
                {
                    key: rows[-1][key]
                    for key in rows[-1]
                    if key.startswith("replacement_")
                    or key in {
                        "last_reanchor_frame_id",
                        "last_reanchor_accepted",
                        "last_reanchor_max_corner_displacement_px",
                        "last_reanchor_quality_reset",
                        "physical_corner_motion_mean_px",
                        "physical_corner_motion_max_px",
                        "physical_cumulative_motion_mean_px",
                        "physical_cumulative_motion_max_px",
                        "quality_confirmation_count",
                        "consensus_coverage",
                        "raw_recognition_coverage",
                        "committed_coverage",
                        "pending_matrix_corrections",
                        "canonical_cell_identity",
                        "canonical_correspondence_valid",
                    }
                } if rows else None
            ),
            "snapshot_comparison_paths": snapshot_comparison_paths,
            "camera_images_or_videos_saved": False,
        }
        summary_path.write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8",
        )
        print(f"Metrics CSV: {csv_path}")
        print(f"Summary JSON: {summary_path}")
    return return_code


def main(argv=None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if (any(argument == "--source" or argument.startswith("--source=")
            for argument in arguments)
            or (any(flag in arguments for flag in ("--help", "-h"))
                and "--camera" not in arguments)):
        return live_main(arguments)
    return snapshot_main(arguments)


if __name__ == '__main__':
    raise SystemExit(main())
