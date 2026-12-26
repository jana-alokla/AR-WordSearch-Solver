"""Play the complete AR word-search solver on a camera, video, or image."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from .hud import HudConfig, render_hud
from .live_solver import LiveFrameResult, LiveSolver, LiveSolverConfig
from .overlay import CanonicalOverlayRenderer
from .perspective import transform_points
from .pose_smoothing import DisplayPoseSmoother, PoseSmoothingConfig, _board_corners
from .printed_words import PrintedWordListReader
from .projection import project_and_composite, project_occluded_cells
from .sources import VideoSource
from .temporal_voting import TemporalMatrixCommitConfig
from .word_search import load_words, search_words


_WINDOW = "AR Word Search"


def _needs_list_check(raw: LiveFrameResult) -> bool:
    """Recheck a printed list when few words agree with the solved board."""
    if not raw.results_trusted or not raw.recognized_matrix or raw.replacement_suspected:
        return False
    results = raw.search_results
    return len(results) >= 4 and 3 * sum(result.found for result in results) <= 2 * len(results)


def _better_list(raw: LiveFrameResult, candidate: tuple[str, ...]) -> bool:
    # Short accidental matches are common. Require several longer exact
    # matches before replacing the entire list, including any absent words.
    previous = sum(result.status == "exact" and len(result.word) >= 3
                   for result in raw.search_results)
    matches = sum(result.found and len(result.word) >= 3
                  for result in search_words(raw.recognized_matrix, candidate))
    return matches >= max(3, previous + 2) and 2 * matches > len(candidate)


def _projected_corners(pose: LiveFrameResult) -> np.ndarray | None:
    board = _board_corners(pose)
    if board is None or pose.board_to_frame_homography is None:
        return None
    return transform_points(board, pose.board_to_frame_homography)


def _draw_debug(view: np.ndarray, raw: LiveFrameResult, pose: LiveFrameResult,
                *, mirror: bool) -> None:
    for points, color in ((raw.board_corners_xy, (0, 170, 255)),
                          (_projected_corners(pose), (0, 210, 0))):
        if points is None:
            continue
        corners = np.rint(points).astype(np.int32)
        if mirror:
            corners[:, 0] = view.shape[1] - 1 - corners[:, 0]
        cv2.polylines(view, [corners], True, color, 2, cv2.LINE_AA)

    tracking = raw.tracking_result
    residual = tracking.median_reprojection_error_px if tracking is not None else None
    fit = f"{residual:.2f} px" if residual is not None else "--"
    total_ms = raw.stage_timings_ms.get("total_ms", 0.0)
    lines = (f"{raw.image_width} x {raw.image_height} | {raw.status} | frame {raw.frame_id}",
             f"Solver {total_ms:.1f} ms | LK/RANSAC fit {fit}",
             "Orange: tracked corners   Green: display projection")
    for index, line in enumerate(lines, start=1):
        origin = (8, 20 * index)
        cv2.putText(view, line, origin, cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, line, origin, cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1,
                    cv2.LINE_AA)


def _compose(
    frame: np.ndarray, raw: LiveFrameResult, pose: LiveFrameResult, overlay: np.ndarray | None,
    words: tuple[str, ...], config: HudConfig, *,
    fps: float | None, mirror: bool, debug: bool, show_mask: bool,
    display_width: int,
) -> np.ndarray:
    mask = project_occluded_cells(raw) if config.protection or show_mask else None
    view = project_and_composite(frame, overlay, pose,
                                 blocked_pixels=mask if config.protection else None)
    if show_mask and mask is not None:
        view[mask] = (0, 0, 255)
    if mirror:
        cv2.flip(view, 1, dst=view)
    if debug:
        _draw_debug(view, raw, pose, mirror=mirror)
    display = render_hud(view, raw, words, fps=fps, config=config)
    if display_width and display.shape[1] > display_width:
        height = max(1, round(display.shape[0] * display_width / display.shape[1]))
        # A modest window fit only needs bilinear sampling. Average pixels
        # for larger reductions to keep small text legible.
        interpolation = cv2.INTER_LINEAR if display_width * 2 > display.shape[1] else cv2.INTER_AREA
        display = cv2.resize(display, (display_width, height), interpolation=interpolation)
    return display


def _load_corner_truth(path: Path | None) -> dict[int, np.ndarray]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Corner truth must be an object keyed by frame ID")
    truth = {}
    for key, corners in data.items():
        if not key.isascii() or not key.isdecimal() or str(int(key)) != key:
            raise ValueError("Corner truth keys must be zero-based integer frame IDs")
        points = np.asarray(corners, dtype=np.float64)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError(f"Corner truth frame {key} must have four finite [x, y] points")
        truth[int(key)] = points
    return truth


def _save_snapshot(directory: Path, frame: np.ndarray, display: np.ndarray,
                   raw: LiveFrameResult, pose: LiveFrameResult) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for name, image in (("original", frame), ("ar", display)):
        if not cv2.imwrite(str(directory / f"{stem}_{name}.png"), image):
            raise OSError(f"Could not write {name} PNG")
    projected = _projected_corners(pose)
    data = {
        "frame_id": raw.frame_id,
        "state": raw.state.name,
        "image_size_wh": [raw.image_width, raw.image_height],
        "puzzle_generation": raw.puzzle_generation,
        "results_trusted": raw.results_trusted,
        "words": {result.word: result.status for result in raw.search_results},
        "recognized_matrix": raw.recognized_matrix,
        "consensus_matrix": raw.consensus_matrix,
        "last_read_matrix": raw.raw_letter_matrix,
        "stage_timings_ms": raw.stage_timings_ms,
        "occlusion": raw.occlusion_status,
        "occluded_cells": np.argwhere(raw.occluded_cells).tolist() if raw.occluded_cells is not None else [],
        "solver_status": raw.status,
        "replacement_status": raw.replacement_status,
        "display_corners_xy": projected.tolist() if projected is not None else None,
    }
    path = directory / f"{stem}_metadata.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def _window_open() -> bool:
    try:
        return cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def run(args: argparse.Namespace) -> dict:
    # Avoid dispatching hundreds of tiny glyph operations across every CPU.
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(min(threads, 6))
        return _run_stream(args)
    finally:
        cv2.setNumThreads(threads)


def _run_stream(args: argparse.Namespace) -> dict:
    words = load_words(args.words) if args.words is not None else None
    solver = LiveSolver(words, config=LiveSolverConfig(
        sharpness_threshold=args.sharpness_threshold,
        detection_interval_frames=1, track_detection_interval_frames=4,
        track_recognition_interval_frames=4, replacement_check_interval_frames=4,
        replacement_verification_interval_frames=1,
        matrix_commit_config=TemporalMatrixCommitConfig(unanimous_min_letter_margin=.02),
    ))
    list_reader = PrintedWordListReader(solver.reader) if words is None else None
    words = words or ()
    scans: deque[tuple[str, ...]] = deque(maxlen=4)
    next_scan = 0
    word_generation = None
    renderer = CanonicalOverlayRenderer()
    smoother = DisplayPoseSmoother(PoseSmoothingConfig(max_displacement_px=1.5))
    truth = _load_corner_truth(args.corner_truth)
    corner_errors: list[float] = []
    rates: list[float] = []
    protected_rates: list[float] = []
    stage_samples = defaultdict(list)
    recent_durations: deque[float] = deque(maxlen=120)
    trusted_frames = 0
    sizes: set[tuple[int, int]] = set()
    raw: LiveFrameResult | None = None
    hud = HudConfig(smoothing=True, protection=not args.no_occlusion, show_hints=True,
                    read_printed_words=list_reader is not None)
    debug, show_mask = args.debug, False
    redraw = False

    with VideoSource(args.source, args.width, args.height, args.image_hold_sec) as source:
        print(f"Source: {source.mode} ({args.source})", flush=True)
        if not args.no_gui:
            cv2.namedWindow(_WINDOW, cv2.WINDOW_AUTOSIZE)
        try:
            while True:
                started = perf_counter()
                fresh = not hud.paused
                if fresh:
                    ok, frame = source.read()
                    if not ok or frame is None:
                        if source.mode == "camera":
                            raise RuntimeError("Could not read a camera frame")
                        break
                    captured = perf_counter()
                    raw = solver.process_frame(frame)
                    solved = perf_counter()
                    if list_reader is not None:
                        if words and (not raw.tracking_valid or word_generation != raw.puzzle_generation
                                      or raw.replacement_confirmed):
                            solver.set_words(None)
                            words = ()
                            scans.clear()
                            next_scan = 0
                            hud = replace(hud, printed_words_hint="")
                            raw = replace(raw, results_trusted=False, search_results=(), canonical_paths=())
                        elif (raw.tracking_valid and raw.board_corners_xy is not None
                              and raw.frame_id >= next_scan and (not words or _needs_list_check(raw))):
                            scanned = list_reader.read(frame, raw.board_corners_xy)
                            if words and (not scanned or scanned == words or not _better_list(raw, scanned)):
                                scanned = ()
                            # Confirm promising reads promptly. Limit repeat
                            # checks on puzzles with many genuinely absent words.
                            next_scan = raw.frame_id + (1 if scanned else (20 if words else 4))
                            scans.append(scanned)
                            if scanned and scans.count(scanned) >= 2:
                                correcting = bool(words)
                                words = scanned
                                solver.set_words(words)
                                scans.clear()
                                word_generation = raw.puzzle_generation
                                if correcting:
                                    # Changing an active list resets the solver.
                                    word_generation = solver.puzzle_generation
                                    raw = replace(raw, results_trusted=False, search_results=(),
                                                  canonical_paths=(), recognized_matrix=None)
                                    smoother.reset()
                                    renderer.reset()
                                print(f"Printed words: {', '.join(words)}", flush=True)
                            elif scanned:
                                hud = replace(hud, printed_words_hint="Hold still to confirm the list")
                            else:
                                hud = replace(hud, printed_words_hint="Show the full list in focus")
                        elif not raw.tracking_valid:
                            scans.clear()
                            next_scan = 0
                            hud = replace(hud, printed_words_hint="")
                    size = (raw.image_width, raw.image_height)
                    if size not in sizes:
                        print(f"Capture size: {size[0]} x {size[1]}", flush=True)
                        sizes.add(size)
                    trusted_frames += raw.results_trusted
                    pose = smoother.update(raw) if hud.smoothing else raw
                    if raw.frame_id in truth:
                        projected = _projected_corners(pose)
                        if projected is not None:
                            corner_errors.extend(np.linalg.norm(projected - truth[raw.frame_id], axis=1))

                if fresh or redraw:
                    render_start = perf_counter()
                    overlay = renderer.render(raw, protect=hud.protection)
                    display = _compose(
                        frame, raw, pose, overlay, words, hud,
                        fps=(len(recent_durations) / sum(recent_durations) if recent_durations else None),
                        mirror=args.mirror,
                        debug=debug, show_mask=show_mask, display_width=args.display_width,
                    )
                    rendered = perf_counter()
                    if not args.no_gui:
                        cv2.imshow(_WINDOW, display)

                key = -1
                if not args.no_gui:
                    key = (cv2.waitKey(30) if hud.paused else cv2.pollKey()) & 0xFF
                if fresh:
                    finished = perf_counter()
                    duration = max(finished - started, 1e-9)
                    if args.metrics:
                        for name, value in raw.stage_timings_ms.items():
                            stage_samples[name].append(value)
                        for name, seconds in (
                            ("capture_ms", captured - started),
                            ("list_pose_ms", render_start - solved),
                            ("render_compose_ms", rendered - render_start),
                            ("display_ms", finished - rendered),
                            ("loop_ms", duration),
                        ):
                            stage_samples[name].append(1000 * seconds)
                    rate = 1 / duration
                    rates.append(rate)
                    recent_durations.append(duration)
                    if hud.protection and raw.results_trusted and raw.occluded_cells is not None:
                        protected_rates.append(rate)
                    if args.max_frames and len(rates) >= args.max_frames:
                        break
                if args.no_gui:
                    continue
                if key in (ord("q"), ord("Q"), 27) or not _window_open():
                    break

                redraw = True
                if key == ord(" "):
                    hud = replace(hud, paused=not hud.paused)
                elif key in (ord("s"), ord("S")):
                    hud = replace(hud, smoothing=not hud.smoothing)
                    smoother.reset()
                    pose = raw
                elif key in (ord("o"), ord("O")):
                    hud = replace(hud, protection=not hud.protection)
                elif key in (ord("m"), ord("M")):
                    show_mask = not show_mask
                elif key in (ord("d"), ord("D")):
                    debug = not debug
                elif key in (ord("p"), ord("P")):
                    try:
                        path = _save_snapshot(args.snapshots, frame, display, raw, pose)
                        print(f"Saved snapshot: {path}", flush=True)
                    except (OSError, cv2.error) as exc:
                        print(f"Snapshot failed: {exc}", flush=True)
                elif key in (ord("r"), ord("R")):
                    if list_reader is not None and words:
                        solver.set_words(None)
                        words = ()
                    else:
                        solver.reset()
                    scans.clear()
                    next_scan, word_generation = 0, None
                    renderer.reset()
                    smoother.reset()
                    recent_durations.clear()
                    hud = replace(hud, paused=False, printed_words_hint="")
                else:
                    redraw = False
        except KeyboardInterrupt:
            print("Stopped by user", flush=True)
        finally:
            if not args.no_gui:
                cv2.destroyAllWindows()

    return {
        "source_mode": source.mode,
        "gui": not args.no_gui,
        "capture_sizes_wh": sorted(sizes),
        "frames": len(rates),
        "trusted_frames": trusted_frames,
        "median_fps": median(rates) if rates else None,
        "throughput_fps": len(rates) / sum(1 / rate for rate in rates) if rates else None,
        "protected_frames": len(protected_rates),
        "median_protected_fps": median(protected_rates) if protected_rates else None,
        "protected_throughput_fps": (len(protected_rates) / sum(1 / rate for rate in protected_rates)
                                     if protected_rates else None),
        "median_stage_ms": {name: median(values) for name, values in stage_samples.items()},
        "mean_stage_ms": {name: sum(values) / len(values) for name, values in stage_samples.items()},
        "corner_truth_frames": len(truth),
        "corner_measured_frames": len(corner_errors) // 4,
        "median_corner_reprojection_error_px": median(corner_errors) if corner_errors else None,
        "max_corner_reprojection_error_px": max(corner_errors) if corner_errors else None,
        "last_word_results": {result.word: result.status for result in raw.search_results} if raw else {},
        "word_source": "printed" if list_reader is not None else "file",
        "requested_words": words,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="camera index, video, image, or image folder")
    parser.add_argument("--words", type=Path, help="override the printed list with a UTF-8 word file")
    parser.add_argument("--width", type=int, default=1280, help="requested camera width")
    parser.add_argument("--height", type=int, default=720, help="requested camera height")
    parser.add_argument("--image-hold-sec", type=float, default=2.0)
    parser.add_argument("--sharpness-threshold", type=float, default=100.0)
    parser.add_argument("--display-width", type=int, default=1280, help="maximum window width, 0 = native")
    parser.add_argument("--max-frames", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--mirror", action="store_true", help="mirror the camera view")
    parser.add_argument("--debug", action="store_true", help="show tracked and projected geometry")
    parser.add_argument("--no-occlusion", action="store_true", help="start with occlusion protection off")
    parser.add_argument("--no-gui", action="store_true", help="process frames without opening a window")
    parser.add_argument("--snapshots", type=Path, default=Path("snapshots"))
    parser.add_argument("--metrics", type=Path, help="write the session summary as JSON on exit")
    parser.add_argument("--corner-truth", type=Path, help="JSON with four canonical corners per frame ID")
    args = parser.parse_args(argv)
    if min(args.width, args.height) <= 0 or min(args.max_frames, args.display_width) < 0:
        parser.error("camera dimensions must be positive and frame/display limits nonnegative")
    if not math.isfinite(args.image_hold_sec) or args.image_hold_sec <= 0:
        parser.error("--image-hold-sec must be finite and positive")
    try:
        summary = run(args)
        if args.metrics is not None:
            args.metrics.parent.mkdir(parents=True, exist_ok=True)
            args.metrics.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                    encoding="utf-8")
    except (OSError, RuntimeError, TypeError, ValueError, cv2.error) as exc:
        parser.exit(1, f"AR Word Search: {exc}\n")
    fps = summary["median_fps"]
    if fps is not None:
        label = "headless processing" if args.no_gui else "application loop"
        print(f"{summary['frames']} frames | {summary['throughput_fps']:.2f} FPS "
              f"| {fps:.2f} median FPS ({label})")
    if summary["corner_measured_frames"]:
        print(f"Corner reprojection error: {summary['median_corner_reprojection_error_px']:.2f} px "
              f"median over {summary['corner_measured_frames']} measured frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
