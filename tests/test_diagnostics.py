"""FI.2 observability tests. No camera, GUI, or algorithm parameter changes."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ar_wordsearch import __main__ as app
from ar_wordsearch.diagnostics import LoopRate, StageProfile
from ar_wordsearch.puzzle_replacement import ReplacementStatus
from ar_wordsearch.temporal import QualityRejectionReason, TemporalQualityGate
from tests.test_live_solver import ROOT, WORDS, replacement_result
from tests.test_occlusion import SCENE, observation, scene


class TestReferenceDiagnostics(unittest.TestCase):
    def setUp(self):
        self.raw = observation(1)
        self.frame = scene(self.raw)[0]
        self.detector = app.BoardOcclusionDetector()
        self.assertEqual(self.detector.reference_readiness(self.frame, self.raw), "ready")
        self.assertFalse(self.detector.reference_available)
        self.assertTrue(self.detector.capture_reference(self.frame, self.raw))
        self.assertEqual(self.detector.last_capture, "captured")

    def test_quality_and_visibility_block_only_capture(self):
        quality = TemporalQualityGate().evaluate(
            SCENE, np.zeros((480, 576), np.uint8), tracking_valid=True, rows=10, cols=12)
        cases = {"incomplete_visibility": observation(2, SCENE - [320.01, 0])}
        for reason in (QualityRejectionReason.BLURRY, QualityRejectionReason.UNSTABLE_MOTION,
                       QualityRejectionReason.INSUFFICIENT_MOTION_HISTORY):
            cases[reason.name.lower()] = observation(2, quality_result=replace(
                quality, rejection_reasons=(reason,)))
        for reason, raw in cases.items():
            with self.subTest(reason=reason):
                self.assertEqual(self.detector.reference_readiness(self.frame, raw), reason)
                self.assertFalse(self.detector.capture_reference(self.frame, raw))
                self.assertEqual(self.detector.last_capture, reason)
                self.assertTrue(self.detector.reference_available)
                self.assertIsNone(self.detector.last_invalidation)
                self.assertEqual(self.detector.update(self.frame, self.raw).status, "clear")

    def test_read_only_probe_and_actual_invalidation(self):
        cases = {
            "tracking_loss": dict(tracking_valid=False, results_trusted=False),
            "untrusted_results": dict(results_trusted=False),
            "invalid_geometry": dict(board_to_frame_homography=None),
            "unresolved_orientation": dict(orientation_resolved=False, results_trusted=False),
            "replacement_suspected": dict(replacement_suspected=True, results_trusted=False),
            "confirmed_replacement": dict(replacement_confirmed=True, orientation_resolved=False,
                                          results_trusted=False),
        }
        for reason, changes in cases.items():
            with self.subTest(reason=reason):
                self.assertTrue(self.detector.capture_reference(self.frame, self.raw))
                raw = observation(2, **changes)
                before = vars(self.detector).copy()
                self.assertEqual(self.detector.reference_readiness(self.frame, raw), reason)
                self.assertEqual(vars(self.detector), before)
                self.assertFalse(self.detector.capture_reference(self.frame, raw))
                self.assertEqual(self.detector.last_capture, reason)
                self.assertFalse(self.detector.reference_available)
                self.detector.reset()  # No second reference to invalidate.
                self.assertEqual(self.detector.last_invalidation, reason)

    def test_context_loss_and_manual_reset(self):
        for reason, changes in (
            ("orientation_change", dict(orientation_angle=180)),
            ("generation_change", dict(puzzle_generation=2)),
            ("incompatible_geometry", dict(canonical_rows=9, canonical_board_height_px=432)),
        ):
            with self.subTest(reason=reason):
                self.assertTrue(self.detector.capture_reference(self.frame, self.raw))
                raw = observation(2, **changes)
                self.assertEqual(self.detector.reference_readiness(self.frame, raw), "ready")
                self.assertTrue(self.detector.reference_available)
                self.assertEqual(self.detector.update(self.frame, raw).status, "no_reference")
                self.assertEqual(self.detector.last_invalidation, reason)
        self.assertTrue(self.detector.capture_reference(self.frame, self.raw))
        self.detector.reset()
        self.assertEqual(self.detector.last_invalidation, "manual_reset")

    def test_hud_quality_material_reanchor_and_capture_feedback(self):
        view = app.Display(debug=True)
        quality = TemporalQualityGate().evaluate(
            SCENE, np.zeros((480, 576), np.uint8), tracking_valid=True, rows=10, cols=12)
        raw = observation(2, quality_result=quality, metrics={
            "last_reanchor_quality_reset": True, "last_reanchor_frame_id": 2,
            "last_reanchor_max_corner_displacement_px": 9.52})
        with redirect_stdout(StringIO()) as log, patch.object(cv2, "putText", wraps=cv2.putText) as put:
            view.control("b", self.frame, raw)
            view.render(self.frame, raw, ("CATS",), 20)
        labels = " ".join(call.args[1] for call in put.call_args_list)
        for label in ("check focus", "BLURRY", "INSUFFICIENT_MOTION_HISTORY", "9.52 px", "Last B blurry"):
            self.assertIn(label, labels)
        self.assertIn("rejected (blurry)", log.getvalue())


def example_frame():
    image = cv2.imread(str(ROOT / "examples/example_2.jpg"))
    resized = cv2.resize(image, (960, 720), interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(resized, 0, 0, 160, 160, cv2.BORDER_CONSTANT, value=(100, 100, 100))


class TestGenerationDiagnostics(unittest.TestCase):
    def setUp(self):
        self.frame = example_frame()
        self.solver = app.LiveSolver(app.load_words(WORDS), config=app.LiveSolverConfig(sharpness_threshold=100))
        for i in range(20):
            self.raw = self.solver.process_frame(self.frame, frame_id=i, timestamp=i / 30)
        self.assertTrue(self.raw.results_trusted)
        self.assertIsNone(self.raw.metrics["last_generation_transition"])

    def check_event(self, metrics, trigger, frame_id, new_shape):
        self.assertEqual(metrics["last_generation_transition"], {
            "trigger": trigger, "frame_id": frame_id, "previous": 1, "current": 2,
            "old_shape": (12, 12), "new_shape": new_shape,
        })
        self.assertEqual(self.solver.puzzle_generation, 2)

    def test_manual_reset_records_last_processed_frame(self):
        self.solver.reset()
        self.check_event(self.solver.metrics_snapshot(), "manual_reset", 19, None)
        self.assertIsNone(self.raw.metrics["last_generation_transition"])

    def test_reacquisition_with_new_dimensions(self):
        other = cv2.imread(str(ROOT / "examples/example_1.png"))
        raw = self.solver.process_frame(other, timestamp=20 / 30)
        self.check_event(raw.metrics, "reacquired_dimension_change", 20, (10, 10))

    def test_scheduled_dimension_change_and_reference_loss(self):
        detector = app.BoardOcclusionDetector()
        self.assertTrue(detector.capture_reference(self.frame, self.raw))
        other = cv2.imread(str(ROOT / "examples/example_1.png"))
        detection = self.solver._run_detection(other)
        with patch.object(self.solver, "_run_detection", return_value=detection):
            raw = self.solver.process_frame(self.frame, timestamp=20 / 30)
        self.check_event(raw.metrics, "scheduled_dimension_change", 20, (10, 10))
        self.assertFalse(raw.replacement_confirmed)
        self.assertIsNone(detector.update(self.frame, raw).mask)
        self.assertEqual(detector.last_invalidation, "incompatible_geometry")

    def test_confirmed_replacement_preserves_grid_shape(self):
        confirmed = replacement_result(ReplacementStatus.REPLACEMENT_CONFIRMED,
                                       confirmed=True, confirmations=3)
        with patch.object(self.solver.replacement_detector, "observe", return_value=confirmed):
            for i in range(20, 52):
                raw = self.solver.process_frame(self.frame, timestamp=i / 30)
                if raw.replacement_confirmed:
                    break
        self.assertTrue(raw.replacement_confirmed)
        self.check_event(raw.metrics, "confirmed_replacement", i, (12, 12))

    def test_material_reanchor_still_resets_quality_history(self):
        # Inject an independent correction larger than the quality reset limit.
        shifted = cv2.warpAffine(self.frame, np.float32([[1, 0, 6], [0, 1, 0]]), (1280, 720))
        correction = self.solver._run_detection(shifted)
        with patch.object(self.solver, "_run_detection", return_value=correction):
            raw = self.solver.process_frame(self.frame, timestamp=20 / 30)
        self.assertTrue(raw.results_trusted)
        self.assertTrue(raw.metrics["last_reanchor_quality_reset"])
        self.assertGreater(raw.metrics["last_reanchor_max_corner_displacement_px"], 3)
        self.assertEqual(app.BoardOcclusionDetector().reference_readiness(self.frame, raw),
                         "insufficient_motion_history")

    def test_uncovered_rotation_preserves_border_and_clear_mask(self):
        detector = app.BoardOcclusionDetector()
        self.assertTrue(detector.capture_reference(self.frame, self.raw))
        rotation = cv2.getRotationMatrix2D((640, 360), -3, 1)
        image = cv2.warpAffine(self.frame, rotation, (1280, 720), borderValue=(255, 255, 255))
        raw = self.solver.process_frame(image, timestamp=20 / 30)
        self.assertTrue(raw.results_trusted)
        self.assertTrue(raw.reanchor_accepted)
        self.assertFalse(raw.metrics["last_reanchor_quality_reset"])
        self.assertLessEqual(raw.metrics["last_reanchor_max_corner_displacement_px"], 3)
        self.assertEqual(detector.reference_readiness(image, raw), "unstable_motion")
        estimated = detector.update(image, raw)
        transform = np.vstack([rotation, (0, 0, 1)]) @ self.raw.board_to_frame_homography
        exact = replace(raw, board_to_frame_homography=transform,
                        frame_to_board_homography=np.linalg.inv(transform))
        self.assertEqual(detector.update(image, exact).status, "clear")
        self.assertEqual(estimated.status, "clear")
        self.assertEqual(cv2.countNonZero(estimated.mask), 0)

    def test_rectangular_rotation_preserves_generation(self):
        original = cv2.imread(str(ROOT / "examples/example_2.jpg"))
        resize = np.array([[.75, 0, 160], [0, .75, 0], [0, 0, 1.]])
        board = cv2.warpPerspective(original, self.raw.frame_to_board_homography @ resize, (360, 300))
        cv2.rectangle(board, (0, 0), (359, 299), (0, 0, 0), 3)
        frame = cv2.copyMakeBorder(board, 210, 210, 460, 460, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        solver = app.LiveSolver(self.solver.words, config=self.solver.config)
        detector = app.BoardOcclusionDetector()
        for i, angle in enumerate([0] * 20 + list(range(3, 91, 3))):
            rotation = cv2.getRotationMatrix2D((640, 360), -angle, 1)
            image = cv2.warpAffine(frame, rotation, (1280, 720), borderValue=(255, 255, 255))
            raw = solver.process_frame(image, frame_id=i, timestamp=i / 30)
            if i < 19:
                continue
            if i == 19:
                self.assertTrue(detector.capture_reference(image, raw))
            self.assertTrue(raw.results_trusted)
            self.assertEqual((raw.canonical_rows, raw.canonical_cols), (10, 12))
            self.assertEqual(raw.puzzle_generation, 1)
            self.assertFalse(raw.replacement_confirmed)
            self.assertIsNone(raw.metrics["last_generation_transition"])
            self.assertIsNotNone(detector.update(image, raw).mask)
            self.assertTrue(detector.reference_available)


class TestTimingDiagnostics(unittest.TestCase):
    def test_bounded_median_and_instantaneous_rate(self):
        rate = LoopRate(window=3)
        self.assertIsNone(rate.start(0))
        self.assertEqual(rate.start(.125), 8)
        self.assertEqual(rate.start(.375), 6)
        self.assertEqual(rate.start(.875), 4)
        self.assertEqual(rate.start(1.875), 2)
        self.assertEqual(rate.instant, 1)
        self.assertEqual(len(rate.samples), 3)

    def test_pause_excludes_gap_and_preserves_samples(self):
        rate = LoopRate()
        rate.start(0)
        rate.start(.125)
        rate.interrupt()
        self.assertEqual(rate.start(100), 8)
        self.assertIsNone(rate.instant)
        self.assertEqual(rate.start(100.25), 6)

    def test_stage_profile_uses_disjoint_intervals_and_active_solver_stages(self):
        profile = StageProfile()
        profile.start(1)
        with patch("ar_wordsearch.diagnostics.perf_counter", side_effect=[1.125, 1.375]):
            profile.mark("capture")
            profile.mark("solver")
        profile.solver_stages({"tracking_ms": 5, "search_ms": 0, "total_ms": 250})
        self.assertEqual(set(profile.samples), {"capture", "solver", "solver.tracking"})
        self.assertEqual(list(profile.samples["solver"]), [250])
        self.assertIn("capture 125.00", profile.summary())

    def test_profile_opt_in_and_actual_frame_dimensions(self):
        self.assertFalse(app.parse_args([]).profile)
        with patch.object(app, "VideoSource") as source, redirect_stdout(StringIO()) as log:
            stream = source.return_value.__enter__.return_value
            stream.mode = "camera"
            stream.read.return_value = True, np.zeros((480, 640, 3), np.uint8)
            app.main(["--no-gui", "--profile", "--max-frames", "3"])
        self.assertEqual(log.getvalue().count("640x480 (requested 1280x720)"), 1)
        self.assertIn("Rolling median loop FPS", log.getvalue())
        self.assertIn("occlusion", log.getvalue())
