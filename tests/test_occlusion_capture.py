"""FI.4.1 local-only capture, synchronization and independent replay."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ar_wordsearch import __main__ as app, occlusion_capture as capture
from ar_wordsearch.temporal import QualityRejectionReason, TemporalQualityGate
from tests.test_diagnostics import WORDS, example_frame
from tests.test_occlusion_registration import CASES, ERROR, camera, paper
from tests.test_pose_smoothing import SCENE


class TestCapture(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "captures"
        root = patch.object(capture, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        self.page, raw = paper(*CASES[0])
        self.frame, self.raw, _, _ = camera(self.page, raw)
        self.words = tuple(p.word for p in raw.canonical_paths)
        self.display = app.Display(diagnostic_capture=True)
        self.display.control("b", self.frame, self.raw)

    def save(self, frame, raw):
        before = set(self.root.glob("*"))
        self.display.render(frame, raw, self.words, 23)
        self.assertEqual(set(self.root.glob("*")), before)
        self.display.control("c", frame, raw)
        folder, = set(self.root.glob("*")) - before
        data = json.loads((folder / "metadata.json").read_text())
        self.assertTrue(capture.replay(folder)["match"])
        return folder, data

    def test_explicit_mode_and_current_frame_required(self):
        self.assertFalse(app.parse_args(["--debug"]).diagnostic_capture)
        self.assertTrue(app.parse_args(["--diagnostic-capture"]).diagnostic_capture)
        off = app.Display(debug=True)
        off.control("b", self.frame, self.raw)
        off.render(self.frame, self.raw, self.words, 20)
        off.control("c", self.frame, self.raw)
        self.assertIsNone(off.trace)
        self.assertIsNone(off.detector.reference_view)
        self.display.render(self.frame, self.raw, self.words, 20)
        self.display.control("c", self.frame, replace(self.raw, frame_id=99))
        self.display.reset()
        self.display.render(self.frame, self.raw, self.words, 20)
        self.display.control("c", self.frame, self.raw)
        self.assertFalse(self.root.exists())

    def test_registered_foreground_synchronized_and_unpainted(self):
        frame, raw, _, _ = camera(self.page, self.raw, 30, 32, ERROR, "finger")
        raw = replace(raw, frame_id=28)
        ordinary = app.Display()
        ordinary.control("b", self.frame, self.raw)
        expected = ordinary.render(frame, raw, self.words, 23)[:, :1280]
        self.display.show_mask = self.display.mirror = True
        folder, data = self.save(frame, raw)
        self.assertEqual((data["frame_id"], data["reference_frame_id"], data["reference_age_frames"]),
                         (28, 10, 18))
        self.assertEqual(data["status_occlusion"], "foreground")
        reg = data["registration"]
        self.assertTrue(reg["attempted"] and reg["accepted"])
        self.assertEqual(reg["quadrants"], [0, 1, 2, 3])
        self.assertEqual(len(reg["reprojection_errors_px"]), reg["valid_correspondences"])
        self.assertGreater(reg["rms_displacement_px"], 1)
        self.assertGreater(data["mask_area_percent"]["camera_mask"], 0)
        for name, image in (("camera", frame), ("composite", expected),
                            ("reference", self.display.detector.reference_view)):
            np.testing.assert_array_equal(cv2.imread(str(folder / (name + ".png"))), image)
        for name in ("before_registration", "after_registration", "compensated_ycrcb",
                     "residual_ycrcb", "structural_seeds", "before_open", "opened",
                     "restored", "closed", "dilated", "canonical_mask"):
            self.assertTrue((folder / (name + ".png")).is_file(), name)

    def test_rejected_registration_and_corrupt_target(self):
        folder, data = self.save(self.frame, replace(self.raw, frame_id=11))
        self.assertEqual(data["registration"]["rejection_reason"], "within_one_pixel")
        self.assertEqual(data["status_occlusion"], "clear")
        target = str(folder / "camera_mask.png")
        image = cv2.imread(target, 0)
        image[0, 0] = 255
        self.assertTrue(cv2.imwrite(target, image))
        report = capture.replay(folder)
        self.assertFalse(report["match"])
        self.assertEqual(report["differing_pixels"]["camera_mask"], 1)

    def test_unstable_motion_and_rejected_recapture_keep_reference(self):
        quality = TemporalQualityGate().evaluate(
            SCENE, np.zeros((480, 576), np.uint8), tracking_valid=True, rows=10, cols=12)
        quality = replace(quality, rejection_reasons=(QualityRejectionReason.UNSTABLE_MOTION,))
        raw = replace(self.raw, frame_id=55, quality_result=quality)
        frame = cv2.GaussianBlur(self.frame, (0, 0), 4)
        self.display.control("b", frame, raw)
        _, data = self.save(frame, raw)
        self.assertEqual(data["quality"]["rejection_reasons"], ["UNSTABLE_MOTION"])
        self.assertEqual(data["reference_frame_id"], 10)

    def test_excessive_change_does_not_invent_camera_mask(self):
        folder, data = self.save(np.full_like(self.frame, 10), replace(self.raw, frame_id=12))
        self.assertEqual(data["status_occlusion"], "excessive_change")
        self.assertFalse((folder / "camera_mask.png").exists())
        self.assertGreater(data["mask_area_percent"]["canonical_mask"], 60)

    def test_partial_board_skips_registration(self):
        forward = self.raw.board_to_frame_homography.copy()
        forward[0, 2] = -15
        raw = replace(self.raw, board_to_frame_homography=forward,
                      frame_to_board_homography=np.linalg.inv(forward))
        _, data = self.save(self.frame, raw)
        self.assertFalse(data["registration"]["attempted"])
        self.assertEqual(data["registration"]["rejection_reason"], "partial_view")

    def test_solver_rotation_replays_in_separate_process(self):
        frame = example_frame()
        solver = app.LiveSolver(WORDS, config=app.LiveSolverConfig(sharpness_threshold=100))
        self.words = solver.words
        self.display.reset()
        for i in range(20):
            raw = solver.process_frame(frame, timestamp=i / 30)
        self.display.control("b", frame, raw)
        rotation = cv2.getRotationMatrix2D((640, 360), -3, 1)
        moved = cv2.warpAffine(frame, rotation, (1280, 720), borderValue=(255,) * 3)
        folder, data = self.save(moved, solver.process_frame(moved, timestamp=20 / 30))
        self.assertEqual(data["reference_age_frames"], 1)
        self.assertTrue(data["results_trusted"])
        run = subprocess.run([sys.executable, "-B", "-m", "ar_wordsearch.occlusion_capture", str(folder)],
                             text=True, capture_output=True, check=True)
        report = json.loads(run.stdout)
        self.assertTrue(report["match"])
        self.assertEqual(report["differing_pixels"]["canonical_mask"], 0)
        self.assertEqual(report["differing_pixels"]["camera_mask"], 0)
