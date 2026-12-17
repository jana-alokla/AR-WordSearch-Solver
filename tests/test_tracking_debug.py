import argparse
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ar_wordsearch.tracking import TrackingFailureReason, TrackingResult
from ar_wordsearch.tracking_debug import (
    BoardDetection,
    DiagnosticFrame,
    MetricsRecorder,
    TrackingDiagnostic,
    draw_diagnostics,
    _handle_ui_key,
    main,
    run,
)


FRAME_SHAPE = (480, 640)
BOARD_CORNERS = np.float32([
    [100, 80], [520, 80], [520, 400], [100, 400],
])
CANONICAL_CORNERS = np.float32([
    [0, 0], [419, 0], [419, 319], [0, 319],
])
FRAME_TO_BOARD = cv2.getPerspectiveTransform(BOARD_CORNERS, CANONICAL_CORNERS)


def textured_frame(seed=711):
    rng = np.random.default_rng(seed)
    gray = np.full(FRAME_SHAPE, 230, dtype=np.uint8)
    cv2.fillConvexPoly(gray, BOARD_CORNERS.astype(np.int32), 245)
    cv2.polylines(gray, [BOARD_CORNERS.astype(np.int32)], True, 15, 3)
    for _ in range(500):
        x = int(rng.integers(108, 513))
        y = int(rng.integers(88, 393))
        tone = int(rng.choice((20, 45, 80, 120, 180)))
        if rng.random() < 0.5:
            cv2.circle(gray, (x, y), int(rng.integers(1, 4)), tone, -1)
        else:
            cv2.rectangle(gray, (x, y), (x + 3, y + 3), tone, -1)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def board_detection(frame):
    return BoardDetection(
        valid=True,
        gray_frame=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
        board_corners_xy=BOARD_CORNERS.copy(),
        frame_to_board_homography=FRAME_TO_BOARD.copy(),
    )


class TestTrackingDebug(unittest.TestCase):
    def test_draw_diagnostics_annotates_copy_not_source(self):
        frame = textured_frame()
        original = frame.copy()
        metrics = {
            "width": 640,
            "height": 480,
            "feature_count": 24,
            "inlier_count": 20,
            "inlier_ratio": 0.83,
            "median_forward_backward_error_px": 0.2,
            "median_reprojection_error_px": 0.4,
            "p90_reprojection_error_px": 0.9,
            "full_detection_count": 1,
            "full_detection_ratio": 0.1,
            "tracking_failure_reason": None,
            "detection_failure_reason": None,
        }
        diagnostic = DiagnosticFrame(
            status="TRACKING",
            tracking_result=None,
            board_corners_xy=BOARD_CORNERS.copy(),
            feature_points_xy=np.float32([[150, 150], [200, 180]]),
            metrics=metrics,
        )

        rendered = draw_diagnostics(frame, diagnostic, fps=30.0)

        self.assertTrue(np.array_equal(frame, original))
        self.assertEqual(rendered.shape, frame.shape)
        self.assertFalse(np.array_equal(rendered, original))
        self.assertTrue(np.any(rendered[120:390, 95:105] != original[120:390, 95:105]))

    def test_detection_cadence_and_operator_marked_stable_metrics(self):
        frame = textured_frame()
        diagnostic = TrackingDiagnostic(detection_interval=2)
        with patch(
            "ar_wordsearch.tracking_debug.detect_board",
            side_effect=lambda image, _width: board_detection(image),
        ):
            first = diagnostic.process_frame(frame)
            second = diagnostic.process_frame(frame, stable_interval_active=True)
            third = diagnostic.process_frame(frame, stable_interval_active=True)

        self.assertEqual(first.status, "TRACKING")
        self.assertEqual(second.metrics["full_detection_attempted"], 1)
        self.assertEqual(third.metrics["full_detection_attempted"], 0)
        self.assertEqual(third.metrics["full_detection_count"], 2)
        self.assertAlmostEqual(third.metrics["full_detection_ratio"], 2 / 3)
        self.assertEqual(third.metrics["stable_interval_frames"], 2)
        self.assertEqual(third.metrics["stable_interval_detection_count"], 1)
        self.assertAlmostEqual(third.metrics["stable_interval_detection_ratio"], 0.5)
        self.assertEqual(diagnostic.summary()["actual_frame_resolution_wh"], [640, 480])
        self.assertIsNone(third.metrics["ground_truth_corner_error_px"])

    def test_default_six_frame_cadence_counts_immediate_redetection(self):
        frame = textured_frame()
        diagnostic = TrackingDiagnostic()
        failed_update = TrackingResult(
            valid=False,
            redetection_required=True,
            failure_reason=TrackingFailureReason.OPTICAL_FLOW_FAILED,
        )
        with patch(
            "ar_wordsearch.tracking_debug.detect_board",
            side_effect=lambda image, _width: board_detection(image),
        ):
            snapshots = [diagnostic.process_frame(frame)]
            for frame_index in range(2, 13):
                if frame_index == 3:
                    with patch.object(
                        diagnostic.tracker, "update", return_value=failed_update,
                    ):
                        snapshot = diagnostic.process_frame(
                            frame, stable_interval_active=True,
                        )
                else:
                    snapshot = diagnostic.process_frame(
                        frame, stable_interval_active=True,
                    )
                snapshots.append(snapshot)

        self.assertEqual(diagnostic.detection_interval, 6)
        detected_frames = [
            item.metrics["frame_index"] for item in snapshots
            if item.metrics["full_detection_attempted"]
        ]
        self.assertEqual(detected_frames, [1, 3, 6, 12])
        self.assertEqual(diagnostic.detection_attempt_count, 4)
        self.assertEqual(diagnostic.stable_interval_detection_count, 3)
        self.assertEqual(snapshots[2].metrics["tracking_failure"], 1)

    def test_cli_default_detection_interval_is_six(self):
        with patch("ar_wordsearch.tracking_debug.run", return_value=0) as run_mock:
            self.assertEqual(main(["--source", "0"]), 0)
        self.assertEqual(run_mock.call_args.args[0].detection_interval, 6)

    def test_tracking_loss_clears_geometry_and_reacquires_without_stale_polygon(self):
        frame = textured_frame()
        blank = np.zeros_like(frame)
        lost_detection = BoardDetection(
            valid=False,
            gray_frame=cv2.cvtColor(blank, cv2.COLOR_BGR2GRAY),
            failure_reason="GRID_NOT_FOUND",
        )
        failure = TrackingResult(
            valid=False,
            redetection_required=True,
            failure_reason=TrackingFailureReason.OPTICAL_FLOW_FAILED,
        )
        diagnostic = TrackingDiagnostic(detection_interval=100)
        with patch(
            "ar_wordsearch.tracking_debug.detect_board",
            side_effect=[
                board_detection(frame),
                lost_detection,
                board_detection(frame),
            ],
        ):
            initialized = diagnostic.process_frame(frame)
            with patch.object(diagnostic.tracker, "update", return_value=failure):
                lost = diagnostic.process_frame(blank)
            reacquired = diagnostic.process_frame(frame)

        self.assertEqual(initialized.status, "TRACKING")
        self.assertEqual(lost.status, "LOST")
        self.assertIsNone(lost.board_corners_xy)
        self.assertEqual(len(lost.feature_points_xy), 0)
        self.assertEqual(lost.metrics["tracking_failure_reason"], "OPTICAL_FLOW_FAILED")
        self.assertEqual(lost.metrics["detection_failure_reason"], "GRID_NOT_FOUND")
        self.assertEqual(reacquired.status, "TRACKING")
        self.assertIsNotNone(reacquired.board_corners_xy)
        self.assertIsNotNone(reacquired.metrics["reacquisition_latency_ms"])
        self.assertGreaterEqual(reacquired.metrics["reacquisition_latency_ms"], 0)

        rendered_lost = draw_diagnostics(blank, lost, fps=0.0)
        self.assertIsNone(lost.board_corners_xy)
        self.assertFalse(np.array_equal(rendered_lost, blank))

    def test_metrics_recorder_exports_csv_and_summary_without_ground_truth_claims(self):
        frame = textured_frame()
        diagnostic = TrackingDiagnostic()
        with patch(
            "ar_wordsearch.tracking_debug.detect_board",
            side_effect=lambda image, _width: board_detection(image),
        ):
            snapshot = diagnostic.process_frame(frame)
        snapshot.metrics.update({
            "capture_read_ms": 1.2,
            "capture_to_display_loop_ms": 16.7,
            "fps_instantaneous": 59.9,
        })

        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = MetricsRecorder(temp_dir)
            recorder.record(snapshot.metrics)
            recorder.close(diagnostic.summary())

            with recorder.csv_path.open(newline="", encoding="utf-8") as metrics_file:
                row = next(csv.DictReader(metrics_file))
            summary = json.loads(recorder.summary_path.read_text(encoding="utf-8"))

        self.assertEqual(row["width"], "640")
        self.assertEqual(row["height"], "480")
        self.assertEqual(row["capture_read_ms"], "1.2")
        self.assertEqual(row["ground_truth_corner_error_px"], "")
        self.assertEqual(summary["processed_frames"], 1)
        self.assertEqual(summary["actual_frame_resolutions_wh"], [[640, 480]])
        self.assertFalse(summary["ground_truth_corner_error_available"])
        self.assertAlmostEqual(summary["median_fps"], 59.9)

    def test_invalid_frame_is_rejected_without_counting_a_processed_frame(self):
        diagnostic = TrackingDiagnostic()
        with self.assertRaises(ValueError):
            diagnostic.process_frame(np.zeros((10, 10), dtype=np.uint8))
        self.assertEqual(diagnostic.frame_count, 0)

    def test_ui_keys_toggle_interval_reset_and_exit(self):
        diagnostic = TrackingDiagnostic()
        with patch.object(diagnostic, "reset") as reset, patch(
            "builtins.print",
        ):
            keep_running, active = _handle_ui_key(ord("m"), diagnostic, False)
            self.assertTrue(keep_running)
            self.assertTrue(active)

            keep_running, active = _handle_ui_key(0x1000000 | ord("M"), diagnostic, active)
            self.assertTrue(keep_running)
            self.assertFalse(active)

            keep_running, active = _handle_ui_key(ord("r"), diagnostic, active)
            self.assertTrue(keep_running)
            reset.assert_called_once_with()

            self.assertEqual(_handle_ui_key(ord("Q"), diagnostic, active), (False, active))
            self.assertEqual(_handle_ui_key(27, diagnostic, active), (False, active))

    def _run_args(self, output_path, **overrides):
        values = {
            "source": "0",
            "width": 640,
            "height": 480,
            "detect_width": 640,
            "detection_interval": 2,
            "max_frames": 0,
            "out": Path(output_path),
        }
        values.update(overrides)
        return argparse.Namespace(**values)

    def _patch_run_ui(self, *, keys=(), window_visibility=None):
        class FakeSource:
            mode = "camera"

            def __init__(self, *_args):
                self.frames = [textured_frame(), textured_frame()]
                self.read_count = 0
                self.released = False

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                self.released = True

            def read(self):
                self.read_count += 1
                if self.frames:
                    return True, self.frames.pop(0)
                return False, None

        source_patch = patch("ar_wordsearch.tracking_debug.VideoSource", FakeSource)
        detect_patch = patch(
            "ar_wordsearch.tracking_debug.detect_board",
            side_effect=lambda image, _width: board_detection(image),
        )
        ui_patches = [
            patch("ar_wordsearch.tracking_debug.cv2.namedWindow"),
            patch("ar_wordsearch.tracking_debug.cv2.imshow"),
            patch(
                "ar_wordsearch.tracking_debug.cv2.waitKeyEx",
                side_effect=list(keys),
            ),
            patch(
                "ar_wordsearch.tracking_debug.cv2.getWindowProperty",
                side_effect=window_visibility,
                return_value=1 if window_visibility is None else None,
            ),
            patch("ar_wordsearch.tracking_debug.cv2.destroyAllWindows"),
        ]
        return FakeSource, source_patch, detect_patch, ui_patches

    def test_run_m_key_records_stable_detection_count_and_q_exports(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            _, source_patch, detect_patch, ui_patches = self._patch_run_ui(
                keys=[ord("m"), ord("q")],
            )
            with source_patch, detect_patch:
                ui_mocks = [ui_patch.start() for ui_patch in ui_patches]
                try:
                    result = run(self._run_args(temp_dir))
                finally:
                    for ui_patch in reversed(ui_patches):
                        ui_patch.stop()

            summary_path = next(Path(temp_dir).glob("run_*/tracking_summary.json"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            with summary_path.with_name("tracking_metrics.csv").open(
                newline="", encoding="utf-8",
            ) as stream:
                rows = list(csv.DictReader(stream))

        self.assertEqual(result, 0)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["stable_interval_active"], "1")
        self.assertEqual(rows[1]["full_detection_attempted"], "1")
        self.assertEqual(rows[1]["stable_interval_detection_count"], "1")
        self.assertEqual(summary["stable_interval_frames"], 1)
        self.assertEqual(summary["stable_interval_detection_attempts"], 1)
        self.assertAlmostEqual(summary["stable_interval_detection_ratio"], 1.0)
        self.assertEqual(ui_mocks[2].call_count, 2)
        self.assertEqual(ui_mocks[1].call_count, 2)
        ui_mocks[4].assert_called_once_with()

    def test_run_exits_when_window_x_closes_and_exports_metrics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            _, source_patch, detect_patch, ui_patches = self._patch_run_ui(
                keys=[-1],
                window_visibility=[1, 1, 0],
            )
            with source_patch, detect_patch:
                ui_mocks = [ui_patch.start() for ui_patch in ui_patches]
                try:
                    result = run(self._run_args(temp_dir))
                finally:
                    for ui_patch in reversed(ui_patches):
                        ui_patch.stop()

            summaries = list(Path(temp_dir).glob("run_*/tracking_summary.json"))
            metrics_files = list(Path(temp_dir).glob("run_*/tracking_metrics.csv"))
            summary = json.loads(summaries[0].read_text(encoding="utf-8"))

        self.assertEqual(result, 0)
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summary["processed_frames"], 1)
        self.assertEqual(ui_mocks[1].call_count, 1)
        self.assertEqual(ui_mocks[2].call_count, 1)
        self.assertEqual(ui_mocks[2].call_args[0][0], 10)
        ui_mocks[4].assert_called_once_with()
        self.assertEqual(len(metrics_files), 1)

    def test_run_keyboard_interrupt_exports_metrics_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            _, source_patch, detect_patch, ui_patches = self._patch_run_ui(
                keys=[KeyboardInterrupt()],
            )
            with source_patch, detect_patch:
                ui_mocks = [ui_patch.start() for ui_patch in ui_patches]
                try:
                    result = run(self._run_args(temp_dir))
                finally:
                    for ui_patch in reversed(ui_patches):
                        ui_patch.stop()

            summary_path = next(Path(temp_dir).glob("run_*/tracking_summary.json"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

        self.assertEqual(result, 0)
        self.assertEqual(summary["processed_frames"], 1)
        self.assertTrue(summary["operator_marked_stable_interval"] is False)
        ui_mocks[4].assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
