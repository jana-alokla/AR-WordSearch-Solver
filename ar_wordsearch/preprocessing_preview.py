"""Main T1 preview. Later T2-T5 plug into this live loop."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .preprocessing import FILTERS, THRESHOLDS, process_frame
from .sources import VideoSource


def make_preview(frame: np.ndarray, binary: np.ndarray, *, fps: float,
                 state: str, filter_name: str, threshold_name: str,
                 timings: dict[str, float], debug: bool, max_display_width: int,
                 clahe_enabled: bool, blur_score: float,
                 blur_threshold: float) -> np.ndarray:
    """Show the original frame with a compact binary preview and T1 metrics."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    if debug:
        pw = min(340, max(120, int(w * 0.32)))
        ph = max(1, round(pw * binary.shape[0] / binary.shape[1]))
        ph = min(ph, max(60, h // 2))
        pw = max(1, round(ph * binary.shape[1] / binary.shape[0]))
        thumb = cv2.resize(binary, (pw, ph), interpolation=cv2.INTER_AREA)
        top = max(0, h - ph - 12)
        left = max(0, w - pw - 12)
        roi = canvas[top:top + ph, left:left + pw]
        if roi.shape[:2] == thumb.shape:
            canvas[top:top + ph, left:left + pw] = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(canvas, (left, top), (left + pw - 1, top + ph - 1), (40, 210, 255), 2)

    blur_state = "BLUR" if blur_score < blur_threshold else "SHARP"
    lines = [
        f"T1 | {state} | FPS median: {fps:.1f}",
        f"Filter: {filter_name} | Threshold: {threshold_name} | CLAHE: {'ON' if clahe_enabled else 'OFF'}",
        f"Blur score: {blur_score:.1f} | Status: {blur_state} (threshold {blur_threshold:.1f})",
        f"Gray {timings['gray_ms']:.1f}ms | Blur {timings['blur_ms']:.1f}ms | "
        f"CLAHE {timings['clahe_ms']:.1f}ms | Filter {timings['filter_ms']:.1f}ms",
        f"Threshold {timings['threshold_ms']:.1f}ms | Resize {timings['downscale_ms']:.1f}ms",
        "Q/Esc quit | Space pause | S snapshot | F filter | T threshold | C CLAHE | D preview | R reset",
    ]
    scale = 0.50 if w >= 1000 else 0.40
    line_h = 22
    cv2.rectangle(canvas, (0, 0), (w, min(h - 1, 10 + len(lines) * line_h)), (22, 31, 45), -1)
    for i, label in enumerate(lines):
        color = (70, 210, 100) if i == 2 and blur_state == "SHARP" else (80, 150, 255)
        if i != 2:
            color = (240, 245, 250)
        cv2.putText(canvas, label, (10, 20 + i * line_h), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 1, cv2.LINE_AA)
    if max_display_width > 0 and w > max_display_width:
        display_h = max(1, round(h * max_display_width / w))
        canvas = cv2.resize(canvas, (max_display_width, display_h), interpolation=cv2.INTER_AREA)
    return canvas


def save_snapshot(directory: Path, frame: np.ndarray, binary: np.ndarray,
                  displayed: np.ndarray, metadata: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    cv2.imwrite(str(directory / f"{stem}_original.png"), frame)
    cv2.imwrite(str(directory / f"{stem}_binary.png"), binary)
    cv2.imwrite(str(directory / f"{stem}_preview.png"), displayed)
    (directory / f"{stem}_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return directory / f"{stem}_original.png"


def run(args: argparse.Namespace) -> None:
    if args.max_frames < 0:
        raise ValueError("--max-frames must be >= 0")
    if args.detect_width <= 0:
        raise ValueError("--detect-width must be positive")
    if args.blur_threshold < 0:
        raise ValueError("--blur-threshold must be >= 0")

    filters = list(FILTERS)
    thresholds = list(THRESHOLDS)
    active_filter = args.filter
    active_threshold = args.threshold
    clahe_enabled = args.clahe
    debug = not args.no_preview
    is_paused = False
    samples: deque[float] = deque(maxlen=120)
    previous_frame_start: float | None = None
    count = 0
    last_capture: np.ndarray | None = None
    last_binary: np.ndarray | None = None
    last_display: np.ndarray | None = None
    last_metrics: dict[str, float] = {}
    last_metadata: dict = {}
    wall_start = time.perf_counter()

    with VideoSource(args.source, args.width, args.height, args.image_hold_sec) as source:
        print(f"Source: {source.mode} ({args.source}). Press Q/Esc to quit.")
        if source.mode in {"image", "directory"}:
            print("Note: FPS on still images is not evidence of real-time camera performance.")
        print(f"Blur warning threshold: {args.blur_threshold:.1f} (calibrate on your camera/grid ROI).")
        try:
            while True:
                if not is_paused:
                    start = time.perf_counter()
                    if previous_frame_start is not None:
                        interval = max(start - previous_frame_start, 1e-6)
                        samples.append(1.0 / interval)
                    previous_frame_start = start
                    ok, frame = source.read()
                    if not ok or frame is None:
                        print("End of input stream.")
                        break
                    read_end = time.perf_counter()
                    result = process_frame(
                        frame, active_filter, active_threshold, args.detect_width, clahe_enabled
                    )
                    metrics = dict(result.times_ms)
                    metrics["read_ms"] = (read_end - start) * 1e3
                    metrics["blur_score"] = result.blur_score
                    metrics["blur_threshold"] = args.blur_threshold
                    metrics["blur_detected"] = result.blur_score < args.blur_threshold
                    median_fps = statistics.median(samples) if samples else 0.0
                    metrics["estimated_median_fps"] = median_fps
                    last_capture, last_binary, last_metrics = frame, result.binary, metrics
                    last_metadata = {
                        "frame": count + 1,
                        "filter": active_filter,
                        "threshold": active_threshold,
                        "clahe_enabled": clahe_enabled,
                        **metrics,
                    }
                    last_display = make_preview(
                        frame, result.binary, fps=median_fps, state="PREPROCESS",
                        filter_name=active_filter, threshold_name=active_threshold,
                        timings=metrics, debug=debug, max_display_width=args.display_width,
                        clahe_enabled=clahe_enabled, blur_score=result.blur_score,
                        blur_threshold=args.blur_threshold,
                    )
                    count += 1
                    if args.save_every > 0 and count % args.save_every == 0:
                        path = save_snapshot(Path(args.snapshots), frame, result.binary,
                                             last_display, {**last_metadata, "frame": count})
                        print(f"Saved: {path}")
                    if args.max_frames and count >= args.max_frames:
                        break

                if not args.no_gui and last_display is not None:
                    cv2.imshow("AR Word Search - T1 Preprocessing", last_display)
                    key = cv2.waitKey(30 if is_paused else 1) & 0xFF
                    if key in (ord('q'), 27):
                        break
                    if key == ord(' '):
                        is_paused = not is_paused
                        previous_frame_start = None
                    elif key == ord('s') and last_capture is not None and last_binary is not None:
                        path = save_snapshot(Path(args.snapshots), last_capture, last_binary,
                                             last_display, last_metadata)
                        print(f"Saved: {path}")
                    elif key == ord('f'):
                        active_filter = filters[(filters.index(active_filter) + 1) % len(filters)]
                    elif key == ord('t'):
                        active_threshold = thresholds[
                            (thresholds.index(active_threshold) + 1) % len(thresholds)
                        ]
                    elif key == ord('c'):
                        clahe_enabled = not clahe_enabled
                        print(f"CLAHE: {'ON' if clahe_enabled else 'OFF'}")
                    elif key == ord('d'):
                        debug = not debug
                    elif key == ord('r'):
                        samples.clear()
                        previous_frame_start = None
                        print("FPS samples reset.")
                elif args.no_gui and is_paused:
                    is_paused = False
        finally:
            cv2.destroyAllWindows() if not args.no_gui else None

    total_s = max(time.perf_counter() - wall_start, 1e-6)
    print(f"Done: {count} frames, {count/total_s:.1f} average loop FPS over {total_s:.2f}s.")
    if samples:
        print(f"Median measured loop FPS: {statistics.median(samples):.1f}")


def main() -> None:
    p = argparse.ArgumentParser(description="T1 - classical CV webcam/video/image preprocessing")
    p.add_argument("--source", default="0", help="camera index, video, image, or image folder")
    p.add_argument("--words", default="words.txt", help="reserved for T3; not used in T1")
    p.add_argument("--width", type=int, default=1280, help="requested webcam capture width")
    p.add_argument("--height", type=int, default=720, help="requested webcam capture height")
    p.add_argument("--detect-width", type=int, default=640,
                   help="downscale width for future T2 grid detection")
    p.add_argument("--filter", choices=FILTERS, default="gaussian")
    p.add_argument("--threshold", choices=THRESHOLDS, default="adaptive")
    p.add_argument("--clahe", action="store_true", help="enable CLAHE local contrast at startup")
    p.add_argument("--blur-threshold", type=float, default=100.0,
                   help="Laplacian-variance warning threshold; calibrate for your camera")
    p.add_argument("--image-hold-sec", type=float, default=2.0)
    p.add_argument("--display-width", type=int, default=1280)
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--no-gui", action="store_true", help="batch/headless test; no window")
    p.add_argument("--max-frames", type=int, default=0, help="0 = unlimited")
    p.add_argument("--snapshots", default="snapshots")
    p.add_argument("--save-every", type=int, default=0,
                   help="save every N frames (0 = only when S is pressed)")
    run(p.parse_args())


if __name__ == "__main__":
    main()
