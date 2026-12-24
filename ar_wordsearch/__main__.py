"""Play the complete AR word-search solver on a camera, video, or image."""
from __future__ import annotations

import argparse
from collections import deque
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
from .occlusion import BoardOcclusionDetector, OcclusionResult, apply_occlusion
from .overlay import CanonicalOverlayRenderer
from .perspective import transform_points
from .pose_smoothing import DisplayPoseSmoother, _board_corners
from .printed_words import PrintedWordListReader
from .projection import project_and_composite
from .sources import VideoSource
from .temporal_voting import TemporalMatrixCommitConfig
from .word_search import load_words


_WINDOW = "AR Word Search"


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
    finding: OcclusionResult, words: tuple[str, ...], config: HudConfig, *,
    reference_available: bool, fps: float | None, mirror: bool, debug: bool, show_mask: bool,
    display_width: int,
) -> np.ndarray:
    if config.protection and finding.mask is None:
        view = frame.copy()
    else:
        view = project_and_composite(frame, overlay, pose)
        if config.protection and finding.status == "foreground":
            view = apply_occlusion(frame, view, finding.mask)
    if show_mask and finding.status == "foreground" and finding.mask is not None:
        view[finding.mask != 0] = (0, 0, 255)
    if mirror:
        cv2.flip(view, 1, dst=view)
    if debug:
        _draw_debug(view, raw, pose, mirror=mirror)
    display = render_hud(view, raw, words, fps=fps, config=config,
                         reference_available=reference_available, occlusion=finding)
    if display_width and display.shape[1] > display_width:
        height = max(1, round(display.shape[0] * display_width / display.shape[1]))
        display = cv2.resize(display, (display_width, height), interpolation=cv2.INTER_AREA)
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
                   raw: LiveFrameResult, pose: LiveFrameResult, finding: OcclusionResult) -> Path:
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
        "occlusion": finding.status,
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
    words = load_words(args.words) if args.words is not None else None
    solver = LiveSolver(words, config=LiveSolverConfig(
        sharpness_threshold=args.sharpness_threshold,
        matrix_commit_config=TemporalMatrixCommitConfig(unanimous_min_letter_margin=.02),
    ))
    list_reader = PrintedWordListReader(solver.reader) if words is None else None
    words = words or ()
    scans: deque[tuple[str, ...]] = deque(maxlen=4)
    next_scan = 0
    word_generation = None
    detector = BoardOcclusionDetector()
    renderer = CanonicalOverlayRenderer()
    smoother = DisplayPoseSmoother()
    truth = _load_corner_truth(args.corner_truth)
    corner_errors: list[float] = []
    rates: list[float] = []
    protected_rates: list[float] = []
    recent: deque[float] = deque(maxlen=120)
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
                    raw = solver.process_frame(frame)
                    if list_reader is not None:
                        if words and (not raw.tracking_valid or word_generation != raw.puzzle_generation
                                      or raw.replacement_confirmed):
                            solver.set_words(None)
                            words = ()
                            scans.clear()
                            next_scan = 0
                            hud = replace(hud, printed_words_hint="")
                            raw = replace(raw, results_trusted=False, search_results=(), canonical_paths=())
                        elif (not words and raw.tracking_valid and raw.board_corners_xy is not None
                              and raw.frame_id >= next_scan):
                            next_scan = raw.frame_id + 4
                            scanned = list_reader.read(frame, raw.board_corners_xy)
                            scans.append(scanned)
                            if scanned and scans.count(scanned) >= 2:
                                words = scanned
                                word_generation = raw.puzzle_generation
                                solver.set_words(words)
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
                    finding = detector.update(frame, raw)
                    overlay = renderer.render(raw)
                    pose = smoother.update(raw) if hud.smoothing else raw
                    if raw.frame_id in truth:
                        projected = _projected_corners(pose)
                        if projected is not None:
                            corner_errors.extend(np.linalg.norm(projected - truth[raw.frame_id], axis=1))

                if fresh or redraw:
                    display = _compose(
                        frame, raw, pose, overlay, finding, words, hud,
                        reference_available=detector.reference_available,
                        fps=median(recent) if recent else None, mirror=args.mirror,
                        debug=debug, show_mask=show_mask, display_width=args.display_width,
                    )
                    if not args.no_gui:
                        cv2.imshow(_WINDOW, display)

                key = -1 if args.no_gui else cv2.waitKey(30 if hud.paused else 1) & 0xFF
                if fresh:
                    duration = max(perf_counter() - started, 1e-9)
                    rate = 1 / duration
                    rates.append(rate)
                    recent.append(rate)
                    if hud.protection and finding.mask is not None:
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
                elif key in (ord("b"), ord("B")):
                    if detector.capture_reference(frame, raw):
                        print("Reference captured", flush=True)
                        if hud.paused:
                            finding = detector.update(frame, raw)
                    else:
                        print("Reference rejected. Keep the whole board steady and in view.", flush=True)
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
                        path = _save_snapshot(args.snapshots, frame, display, raw, pose, finding)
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
                    detector.reset()
                    renderer.reset()
                    smoother.reset()
                    recent.clear()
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
        "protected_frames": len(protected_rates),
        "median_protected_fps": median(protected_rates) if protected_rates else None,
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
        print(f"{summary['frames']} frames | {fps:.2f} median FPS ({label})")
    if summary["corner_measured_frames"]:
        print(f"Corner reprojection error: {summary['median_corner_reprojection_error_px']:.2f} px "
              f"median over {summary['corner_measured_frames']} measured frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
