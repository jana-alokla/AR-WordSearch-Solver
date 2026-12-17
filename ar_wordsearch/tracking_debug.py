"""Live diagnostic for T4.2 planar grid tracking; not the production coordinator."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import csv
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import cv2
import numpy as np

from .grid_detection import detect_grid
from .grid_size import rectify_square_cells
from .perspective import warp_grid
from .preprocessing import process_frame
from .sources import VideoSource
from .tracking import (
    PlanarGridTracker,
    TrackingConfig,
    TrackingFailureReason,
    TrackingResult,
)


@dataclass(frozen=True)
class BoardDetection:
    valid: bool
    gray_frame: np.ndarray
    board_corners_xy: np.ndarray | None = None
    frame_to_board_homography: np.ndarray | None = None
    failure_reason: str | None = None


@dataclass(frozen=True)
class DiagnosticFrame:
    status: str
    tracking_result: TrackingResult | None
    board_corners_xy: np.ndarray | None
    feature_points_xy: np.ndarray
    metrics: dict[str, Any]


CSV_FIELDS = (
    "frame_index", "width", "height", "status", "processing_time_ms",
    "capture_read_ms", "capture_to_display_loop_ms", "fps_instantaneous",
    "full_detection_attempted", "full_detection_succeeded",
    "full_detection_count", "full_detection_ratio",
    "stable_interval_active", "stable_interval_frames",
    "stable_interval_detection_count", "stable_interval_detection_ratio",
    "tracking_success", "tracking_failure", "tracking_success_count",
    "tracking_failure_count", "tracking_failure_reason", "detection_failure_reason",
    "feature_count",
    "tracked_point_count", "inlier_count", "inlier_ratio",
    "median_forward_backward_error_px", "median_reprojection_error_px",
    "p90_reprojection_error_px", "reacquisition_latency_ms",
    "ground_truth_corner_error_px",
)


def detect_board(frame: np.ndarray, detect_width: int = 640) -> BoardDetection:
    """Run existing T1/T2 detection and return the final frame-to-grid transform."""
    prep = process_frame(frame, filter_name="none", detect_max_width=detect_width)
    coarse_corners = detect_grid(prep.downscaled, frame.shape)
    if coarse_corners is None:
        return BoardDetection(False, prep.gray, failure_reason="GRID_NOT_FOUND")
    try:
        provisional = warp_grid(frame, coarse_corners)
        grid = rectify_square_cells(frame, provisional)
    except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        return BoardDetection(False, prep.gray, failure_reason=f"GEOMETRY_ERROR: {exc}")
    if grid is None:
        return BoardDetection(False, prep.gray, failure_reason="GRID_SIZE_UNCERTAIN")
    return BoardDetection(
        valid=True,
        gray_frame=prep.gray,
        board_corners_xy=provisional.refined_corners.copy(),
        frame_to_board_homography=grid.homography.copy(),
    )


class TrackingDiagnostic:
    """Frame-by-frame diagnostic core, independent of camera and GUI handling."""

    def __init__(
        self,
        detect_width: int = 640,
        detection_interval: int = 6,
        tracker_config: TrackingConfig | None = None,
    ) -> None:
        if detect_width < 1:
            raise ValueError("detect_width must be positive")
        if detection_interval < 1:
            raise ValueError("detection_interval must be positive")
        self.detect_width = detect_width
        self.detection_interval = detection_interval
        self.tracker = PlanarGridTracker(tracker_config)
        self.frame_count = 0
        self.detection_attempt_count = 0
        self.detection_success_count = 0
        self.tracking_success_count = 0
        self.tracking_failure_count = 0
        self.stable_interval_frames = 0
        self.stable_interval_detection_count = 0
        self._has_tracked_board = False
        self._lost_since: float | None = None
        self._last_failure_reason: str | None = None
        self._reacquisition_latencies_ms: list[float] = []
        self._last_width = 0
        self._last_height = 0

    def reset(self) -> None:
        """Discard the current geometry; preserve the run's accumulated metrics."""
        self.tracker.reset()
        self._has_tracked_board = False
        self._lost_since = None
        self._last_failure_reason = None

    def process_frame(
        self, frame: np.ndarray, *, stable_interval_active: bool = False,
    ) -> DiagnosticFrame:
        """Process one BGR frame and return current, non-stale diagnostic data."""
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
            raise ValueError("Expected a nonempty uint8 BGR frame")
        if type(stable_interval_active) is not bool:
            raise ValueError("stable_interval_active must be a bool")

        started = time.perf_counter()
        self.frame_count += 1
        height, width = frame.shape[:2]
        self._last_width = width
        self._last_height = height
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detection_attempted = False
        detection_succeeded = False
        tracking_succeeded = False
        tracking_failed = False
        reacquisition_latency_ms: float | None = None
        tracking_result: TrackingResult | None = None
        detection_failure: str | None = None

        if self.tracker.tracking_valid:
            tracking_result = self.tracker.update(gray)
            if tracking_result.valid:
                tracking_succeeded = True
                self.tracking_success_count += 1
                self._last_failure_reason = None
                if self.frame_count % self.detection_interval == 0:
                    detection = self._run_detection(frame)
                    detection_attempted = True
                    detection_succeeded = detection.valid
                    detection_failure = detection.failure_reason
            else:
                tracking_failed = True
                self.tracking_failure_count += 1
                self._last_failure_reason = self._format_failure(tracking_result.failure_reason)
                failed_update = tracking_result
                self.tracker.reset()
                if self._lost_since is None:
                    self._lost_since = time.perf_counter()
                detection = self._run_detection(frame)
                detection_attempted = True
                detection_succeeded = detection.valid
                detection_failure = detection.failure_reason
                initialized = self._initialize_from_detection(detection)
                tracking_result = initialized if initialized is not None else failed_update
                if tracking_result is not None and tracking_result.valid:
                    reacquisition_latency_ms = (
                        time.perf_counter() - self._lost_since
                    ) * 1000 if self._lost_since is not None else 0.0
                    self._reacquisition_latencies_ms.append(reacquisition_latency_ms)
                    self._lost_since = None
                    self._has_tracked_board = True
        else:
            detection = self._run_detection(frame)
            detection_attempted = True
            detection_succeeded = detection.valid
            detection_failure = detection.failure_reason
            tracking_result = self._initialize_from_detection(detection)
            if tracking_result is not None and tracking_result.valid:
                if self._lost_since is not None:
                    reacquisition_latency_ms = (
                        time.perf_counter() - self._lost_since
                    ) * 1000
                    self._reacquisition_latencies_ms.append(reacquisition_latency_ms)
                    self._lost_since = None
                self._has_tracked_board = True
                self._last_failure_reason = None
            elif tracking_result is not None:
                tracking_failed = True
                self.tracking_failure_count += 1
                self._last_failure_reason = self._format_failure(
                    tracking_result.failure_reason,
                )

        if detection_attempted:
            self.detection_attempt_count += 1
            if detection_succeeded:
                self.detection_success_count += 1
            if stable_interval_active:
                self.stable_interval_detection_count += 1
        if stable_interval_active:
            self.stable_interval_frames += 1

        if self.tracker.tracking_valid:
            status = "TRACKING"
            corners = self.tracker.board_corners_xy
            points = self.tracker.feature_points
        else:
            status = "LOST" if self._has_tracked_board else "DETECTING"
            corners = None
            points = np.empty((0, 2), dtype=np.float32)

        current_result = tracking_result
        if (current_result is not None and not current_result.valid
                and self.tracker.tracking_valid):
            current_result = None
        result_failure = (
            self._format_failure(current_result.failure_reason)
            if current_result is not None and current_result.failure_reason is not None
            else self._last_failure_reason
        )
        processing_ms = (time.perf_counter() - started) * 1000
        stable_ratio = (
            self.stable_interval_detection_count / self.stable_interval_frames
            if self.stable_interval_frames else None
        )
        metrics: dict[str, Any] = {
            "frame_index": self.frame_count,
            "width": width,
            "height": height,
            "status": status,
            "processing_time_ms": processing_ms,
            "capture_read_ms": None,
            "capture_to_display_loop_ms": None,
            "fps_instantaneous": None,
            "full_detection_attempted": int(detection_attempted),
            "full_detection_succeeded": int(detection_succeeded),
            "full_detection_count": self.detection_attempt_count,
            "full_detection_ratio": (
                self.detection_attempt_count / self.frame_count
            ),
            "stable_interval_active": int(stable_interval_active),
            "stable_interval_frames": self.stable_interval_frames,
            "stable_interval_detection_count": self.stable_interval_detection_count,
            "stable_interval_detection_ratio": stable_ratio,
            "tracking_success": int(tracking_succeeded),
            "tracking_failure": int(tracking_failed),
            "tracking_success_count": self.tracking_success_count,
            "tracking_failure_count": self.tracking_failure_count,
            "tracking_failure_reason": result_failure,
            "detection_failure_reason": detection_failure,
            "feature_count": len(points),
            "tracked_point_count": (
                current_result.tracked_point_count if current_result is not None else 0
            ),
            "inlier_count": current_result.inlier_count if current_result is not None else 0,
            "inlier_ratio": current_result.inlier_ratio if current_result is not None else 0.0,
            "median_forward_backward_error_px": (
                current_result.median_forward_backward_error_px
                if current_result is not None else None
            ),
            "median_reprojection_error_px": (
                current_result.median_reprojection_error_px
                if current_result is not None else None
            ),
            "p90_reprojection_error_px": (
                current_result.p90_reprojection_error_px
                if current_result is not None else None
            ),
            "reacquisition_latency_ms": reacquisition_latency_ms,
            "ground_truth_corner_error_px": None,
        }
        return DiagnosticFrame(status, current_result, corners, points, metrics)

    def summary(self) -> dict[str, Any]:
        return {
            "processed_frames": self.frame_count,
            "actual_frame_resolution_wh": self._reported_resolution,
            "full_detection_attempts": self.detection_attempt_count,
            "full_detection_successes": self.detection_success_count,
            "full_detection_ratio": (
                self.detection_attempt_count / self.frame_count
                if self.frame_count else 0.0
            ),
            "stable_interval_frames": self.stable_interval_frames,
            "stable_interval_detection_attempts": self.stable_interval_detection_count,
            "stable_interval_detection_ratio": (
                self.stable_interval_detection_count / self.stable_interval_frames
                if self.stable_interval_frames else None
            ),
            "tracking_successes": self.tracking_success_count,
            "tracking_failures": self.tracking_failure_count,
            "reacquisition_count": len(self._reacquisition_latencies_ms),
            "reacquisition_latency_ms": list(self._reacquisition_latencies_ms),
            "mean_reacquisition_latency_ms": (
                statistics.mean(self._reacquisition_latencies_ms)
                if self._reacquisition_latencies_ms else None
            ),
            "ground_truth_corner_error_available": False,
            "operator_marked_stable_interval": self.stable_interval_frames > 0,
            "note": (
                "Reprojection error is an internal LK/RANSAC fit metric. "
                "No ground-truth corners are supplied by this diagnostic."
            ),
            "capture_to_display_timing_note": (
                "Measured from read start through cv2.imshow submission; excludes "
                "waitKey, display vsync, and physical monitor presentation."
            ),
        }

    @property
    def _reported_resolution(self) -> list[int] | None:
        if not self.frame_count:
            return None
        return [self._last_width, self._last_height]

    def _run_detection(self, frame: np.ndarray) -> BoardDetection:
        return detect_board(frame, self.detect_width)

    def _initialize_from_detection(
        self, detection: BoardDetection,
    ) -> TrackingResult | None:
        if (not detection.valid or detection.board_corners_xy is None
                or detection.frame_to_board_homography is None):
            return None
        return self.tracker.initialize(
            detection.gray_frame,
            detection.board_corners_xy,
            detection.frame_to_board_homography,
        )

    @staticmethod
    def _format_failure(reason: TrackingFailureReason | None) -> str | None:
        return reason.name if reason is not None else None


class MetricsRecorder:
    """Write per-frame CSV and a final JSON summary; never records image data."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "tracking_metrics.csv"
        self.summary_path = self.output_dir / "tracking_summary.json"
        self._file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_FIELDS)
        self._writer.writeheader()
        self._rows = 0
        self._closed = False
        self._resolutions: set[tuple[int, int]] = set()
        self._processing_times: list[float] = []
        self._loop_times: list[float] = []
        self._fps_values: list[float] = []
        self._reacquisition_latencies: list[float] = []

    def record(self, metrics: dict[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("MetricsRecorder is already closed")
        row = {field: metrics.get(field) for field in CSV_FIELDS}
        self._writer.writerow(row)
        self._file.flush()
        self._rows += 1
        if metrics.get("width") and metrics.get("height"):
            self._resolutions.add((int(metrics["width"]), int(metrics["height"])))
        for field, collection in (
            ("processing_time_ms", self._processing_times),
            ("capture_to_display_loop_ms", self._loop_times),
            ("fps_instantaneous", self._fps_values),
            ("reacquisition_latency_ms", self._reacquisition_latencies),
        ):
            value = metrics.get(field)
            if value is not None:
                collection.append(float(value))

    def close(self, summary: dict[str, Any]) -> None:
        if self._closed:
            return
        self._file.close()
        final = dict(summary)
        final.update({
            "csv_file": self.csv_path.name,
            "processed_frames": self._rows,
            "actual_frame_resolutions_wh": [
                [width, height] for width, height in sorted(self._resolutions)
            ],
            "median_processing_time_ms": self._median(self._processing_times),
            "median_capture_to_display_loop_ms": self._median(self._loop_times),
            "median_fps": self._median(self._fps_values),
            "reacquisition_latencies_ms": self._reacquisition_latencies,
            "median_reacquisition_latency_ms": self._median(
                self._reacquisition_latencies,
            ),
            "ground_truth_corner_error_available": False,
        })
        self.summary_path.write_text(
            json.dumps(final, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        self._closed = True

    @staticmethod
    def _median(values: list[float]) -> float | None:
        return float(statistics.median(values)) if values else None

    def __enter__(self) -> MetricsRecorder:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if not self._closed:
            self.close({"completed": exc_type is None})


def draw_diagnostics(
    frame: np.ndarray,
    diagnostic: DiagnosticFrame,
    *,
    fps: float,
) -> np.ndarray:
    """Draw diagnostic annotations on a copy of the camera frame."""
    canvas = frame.copy()
    corners = diagnostic.board_corners_xy
    if corners is not None:
        polygon = np.rint(corners).astype(np.int32)
        cv2.polylines(canvas, [polygon], True, (40, 220, 40), 2, cv2.LINE_AA)
        for index, (x, y) in enumerate(polygon):
            cv2.circle(canvas, (int(x), int(y)), 6, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(
                canvas, str(index), (int(x) + 8, int(y) - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1, cv2.LINE_AA,
            )
    if diagnostic.status == "TRACKING":
        for x, y in diagnostic.feature_points_xy:
            cv2.circle(canvas, (round(float(x)), round(float(y))), 2, (255, 180, 0), -1)

    metrics = diagnostic.metrics
    failure = metrics.get("tracking_failure_reason") or "-"
    detection_failure = metrics.get("detection_failure_reason") or "-"
    stable_label = "ON" if metrics.get("stable_interval_active") else "OFF"
    lines = [
        f"T4.2 DIAGNOSTIC | {diagnostic.status} | FPS {fps:.1f} | "
        f"{metrics['width']}x{metrics['height']}",
        f"Features {metrics['feature_count']} | Inliers {metrics['inlier_count']} "
        f"({metrics['inlier_ratio']:.2f}) | FB { _format_metric(metrics['median_forward_backward_error_px']) } px",
        f"Reprojection median/P90: "
        f"{_format_metric(metrics['median_reprojection_error_px'])}/"
        f"{_format_metric(metrics['p90_reprojection_error_px'])} px | "
        f"Full detect {metrics['full_detection_count']} "
        f"({metrics['full_detection_ratio']:.1%})",
        f"Track failure: {failure} | Detection: {detection_failure} | "
        f"Stable interval {stable_label} (M) | R: reset | Q/Esc: quit",
    ]
    color = (50, 220, 50) if diagnostic.status == "TRACKING" else (0, 180, 255)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 96), (25, 25, 25), -1)
    for row, text in enumerate(lines):
        cv2.putText(
            canvas, text, (10, 22 + row * 22), cv2.FONT_HERSHEY_SIMPLEX,
            0.52, color if row == 0 else (240, 240, 240), 1, cv2.LINE_AA,
        )
    return canvas


def _format_metric(value: float | None) -> str:
    return "--" if value is None else f"{value:.2f}"


def _run_directory(output: Path) -> Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    microseconds = time.time_ns() % 1_000_000
    directory = output / f"run_{timestamp}_{microseconds:06d}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def _handle_ui_key(
    key_code: int,
    diagnostic: TrackingDiagnostic,
    stable_interval_active: bool,
) -> tuple[bool, bool]:
    """Apply one HighGUI key and return (keep_running, stable_interval_active)."""
    key = key_code & 0xFF if key_code >= 0 else -1
    if key in (ord("q"), ord("Q"), 27):
        return False, stable_interval_active
    if key in (ord("r"), ord("R")):
        diagnostic.reset()
        print("Tracker reset; searching for a fresh grid.", flush=True)
    if key in (ord("m"), ord("M")):
        stable_interval_active = not stable_interval_active
        label = "started" if stable_interval_active else "stopped"
        print(f"Operator-marked stable interval {label}.", flush=True)
    return True, stable_interval_active


def _window_is_open(window_name: str) -> bool:
    """Return false if the user closed the HighGUI window or it no longer exists."""
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def run(args: argparse.Namespace) -> int:
    if args.width <= 0 or args.height <= 0 or args.detect_width <= 0:
        raise ValueError("Capture and detection dimensions must be positive")
    if args.detection_interval < 1 or args.max_frames < 0:
        raise ValueError("detection interval must be positive and max frames nonnegative")

    run_dir = _run_directory(args.out)
    print(f"Metrics directory: {run_dir}", flush=True)
    diagnostic = TrackingDiagnostic(args.detect_width, args.detection_interval)
    frame_times: deque[float] = deque(maxlen=120)
    stable_interval_active = False
    status_code = 0
    recorder = MetricsRecorder(run_dir)
    window_name = "T4.2 - Live Tracking Diagnostic"
    try:
        with VideoSource(args.source, args.width, args.height) as source:
            print(f"Source: {source.mode} ({args.source})", flush=True)
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            while True:
                if not _window_is_open(window_name):
                    break
                loop_start = time.perf_counter()
                capture_start = time.perf_counter()
                ok, frame = source.read()
                capture_read_ms = (time.perf_counter() - capture_start) * 1000
                if not ok or frame is None:
                    break
                snapshot = diagnostic.process_frame(
                    frame, stable_interval_active=stable_interval_active,
                )
                median_fps = (
                    1000 / statistics.median(frame_times) if frame_times else 0.0
                )
                display = draw_diagnostics(frame, snapshot, fps=median_fps)
                snapshot.metrics["capture_read_ms"] = capture_read_ms
                if not _window_is_open(window_name):
                    break
                cv2.imshow(window_name, display)
                loop_ms = (time.perf_counter() - loop_start) * 1000
                snapshot.metrics["capture_to_display_loop_ms"] = loop_ms
                snapshot.metrics["fps_instantaneous"] = 1000 / max(loop_ms, 1e-6)
                recorder.record(snapshot.metrics)
                frame_times.append(loop_ms)
                key = cv2.waitKeyEx(10)
                keep_running, stable_interval_active = _handle_ui_key(
                    key, diagnostic, stable_interval_active,
                )
                if not keep_running or not _window_is_open(window_name):
                    break
                if args.max_frames and diagnostic.frame_count >= args.max_frames:
                    break
    except KeyboardInterrupt:
        print("Tracking diagnostic interrupted; exporting collected metrics.", flush=True)
    except (RuntimeError, cv2.error, OSError) as exc:
        print(f"Tracking diagnostic failed: {exc}", file=sys.stderr, flush=True)
        status_code = 1
    finally:
        cv2.destroyAllWindows()
        summary = diagnostic.summary()
        summary["detection_interval_frames"] = args.detection_interval
        summary["capture_resolution_requested_wh"] = [args.width, args.height]
        summary["processing_mode"] = "diagnostic_only"
        recorder.close(summary)
        print(f"Saved metrics: {recorder.csv_path}", flush=True)
        print(f"Saved summary: {recorder.summary_path}", flush=True)
    return status_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="camera index, video, image, or folder")
    parser.add_argument("--width", type=int, default=1280, help="requested camera width")
    parser.add_argument("--height", type=int, default=720, help="requested camera height")
    parser.add_argument("--detect-width", type=int, default=640)
    parser.add_argument("--detection-interval", type=int, default=6,
                        help="full-detection cadence while tracking")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="0 means until Q/Esc or end of source")
    parser.add_argument("--out", type=Path, default=Path("experiments/t4/tracking_debug"))
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
