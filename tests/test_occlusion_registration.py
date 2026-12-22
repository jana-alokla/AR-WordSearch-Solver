"""Occlusion checks on independent printed grids and camera-space labels."""
from dataclasses import replace
from unittest.mock import patch
import unittest

import cv2
import numpy as np

from ar_wordsearch.occlusion import BoardOcclusionDetector, apply_occlusion
from ar_wordsearch.overlay import CanonicalOverlayRenderer
from ar_wordsearch.projection import project_and_composite
from ar_wordsearch.live_solver import LiveSolver, LiveSolverConfig
from tests.test_diagnostics import WORDS, example_frame
from tests.test_occlusion import scores
from tests.test_overlay import frame_result, word_path


CASES = ((8, 10, cv2.FONT_HERSHEY_SIMPLEX, 2),
         (12, 12, cv2.FONT_HERSHEY_DUPLEX, 6),
         (13, 9, cv2.FONT_HERSHEY_TRIPLEX, 4))
SIZE = (1280, 720)


def paper(rows, cols, font, thickness):
    pitch = 40
    w, h = cols * pitch, rows * pitch
    page = np.full((h, w, 3), 230, np.uint8)
    cv2.rectangle(page, (0, 0), (w - 1, h - 1), (25,) * 3, thickness)
    letters = np.random.default_rng(rows * cols).choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), (rows, cols))
    for (r, c), letter in np.ndenumerate(letters):
        (tw, th), _ = cv2.getTextSize(letter, font, .85, 2)
        origin = (c * pitch + (pitch - tw) // 2, r * pitch + (pitch + th) // 2)
        cv2.putText(page, letter, origin, font, .85, (20,) * 3, 2, cv2.LINE_AA)
    path = word_path("".join(letters[rows // 2]), (rows // 2, 0), (0, 1))
    return page, frame_result(path, rows=rows, cols=cols, size=pitch)


def camera(page, raw, angle=0, tilt=0, error=0, kind=None):
    h, w = page.shape[:2]
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    rotation = cv2.getRotationMatrix2D((0, 0), angle, 1)
    target = cv2.transform((corners - corners.mean(axis=0))[None], rotation)[0] + [640, 360]
    target += np.float32([[1, 1], [-1, 0], [1, -1], [0, 0]]) * tilt
    true_h = cv2.getPerspectiveTransform(corners, target.astype(np.float32))
    estimated = cv2.getPerspectiveTransform(corners, np.float32(target + error))
    raw = replace(raw, board_to_frame_homography=estimated, frame_to_board_homography=np.linalg.inv(estimated))
    frame = cv2.warpPerspective(page, true_h, SIZE, borderValue=(175,) * 3)
    board = cv2.warpPerspective(np.full((h, w), 255, np.uint8), true_h, SIZE, flags=cv2.INTER_NEAREST)
    labels = np.zeros((h, w), np.uint8)
    if kind:
        cv2.line(labels, (w//2-24, h//4), (w//2+12, 3*h//4), 255, 11 if kind == "pen" else 45)
    truth = cv2.warpPerspective(labels, true_h, SIZE, flags=cv2.INTER_NEAREST)
    if kind:
        color = {"finger": (75, 130, 210), "pen": (20, 20, 20), "pale": (210, 218, 238)}[kind]
        frame[truth != 0] = color
    return frame, raw, board, truth


def enroll(page, raw):
    frame, initial, _, _ = camera(page, raw)
    detector = BoardOcclusionDetector()
    assert detector.capture_reference(frame, initial)
    return detector


# Per-corner errors in the estimate only. The physical page stays unobstructed.
ERROR = np.float32([[4, -3], [2, 3], [-3, 2], [-2, -3]])


class TestOcclusionRegistration(unittest.TestCase):
    def test_solver_rotation_after_manual_capture(self):
        image = example_frame()
        solver = LiveSolver(WORDS, config=LiveSolverConfig(sharpness_threshold=100))
        detector = BoardOcclusionDetector()
        for i in range(20):
            raw = solver.process_frame(image, timestamp=i / 30)
        self.assertTrue(detector.capture_reference(image, raw))
        for step in range(1, 31):
            rotation = cv2.getRotationMatrix2D((640, 360), -3 * step, 1)
            frame = cv2.warpAffine(image, rotation, SIZE, borderValue=(255,) * 3)
            raw = solver.process_frame(frame, timestamp=(19 + step) / 30)
            self.assertTrue(raw.results_trusted)
            self.assertEqual(detector.update(frame, raw).status, "clear")

    def test_intermittent_jitter_after_capture(self):
        for case in CASES:
            page, raw = paper(*case)
            detector = enroll(page, raw)
            for x in (0, 1, 3, 0, -2, 4, 0, -3, 1, 0, 2, -4):
                with self.subTest(case=case, offset=x):
                    frame, result, _, _ = camera(page, raw, error=[x, -.5*x])
                    self.assertEqual(detector.update(frame, result).status, "clear")
                    self.assertTrue(detector.reference_available)

    def test_uncovered_rotation_and_perspective(self):
        for case in CASES:
            page, raw = paper(*case)
            detector = enroll(page, raw)
            for angle in range(0, 91, 15):
                with self.subTest(case=case, angle=angle):
                    frame, result, _, _ = camera(page, raw, angle, 32, ERROR)
                    before = result.board_to_frame_homography.copy()
                    mask = detector.update(frame, result).mask
                    self.assertIsNotNone(mask)
                    self.assertEqual(cv2.countNonZero(mask), 0)
                    np.testing.assert_array_equal(result.board_to_frame_homography, before)

    def test_objects_and_stroke_crossings_during_motion(self):
        for case in CASES:
            page, raw = paper(*case)
            detector = enroll(page, raw)
            layer = CanonicalOverlayRenderer().render(raw)
            for kind in ("finger", "pen", "pale"):
                leakage = []
                for angle in range(0, 91, 15):
                    with self.subTest(case=case, angle=angle, kind=kind):
                        frame, result, _, truth = camera(page, raw, angle, 32, ERROR, kind)
                        mask = detector.update(frame, result).mask
                        self.assertIsNotNone(mask)
                        self.assertTrue(np.all((mask == 0) | (mask == 255)))
                        precision, recall, _ = scores(mask, truth)
                        self.assertGreater(precision, .70 if kind == "pen" else .88)
                        self.assertGreater(recall, .95)
                        ar = project_and_composite(frame, layer, result)
                        protected = apply_occlusion(frame, ar, mask)
                        stroke = np.any(ar != frame, axis=2)
                        crossing = stroke & (truth != 0)
                        self.assertGreater(crossing.sum(), 0)
                        visible = np.any(protected != frame, axis=2)
                        leakage.append(visible[crossing].mean())
                        self.assertGreater(visible[stroke & (truth == 0)].mean(), .95)
                self.assertLess(np.mean(leakage), .05)

    def test_unreliable_motion_falls_back_to_original_comparison(self):
        page, raw = paper(*CASES[0])
        detector = enroll(page, raw)
        frame, result, _, _ = camera(page, raw, error=[4, 0])
        # Insufficient support or an implausible correction must retain the
        # original detector's evidence and leave the manual reference intact.
        for shift, supported in ((-4, False), (-30, True)):
            def fit(source, *args):
                motion = np.float64([[1, 0, shift], [0, 1, 0], [0, 0, 1]])
                return motion, np.full((len(source), 1), supported, np.uint8)

            with patch.object(cv2, "findHomography", side_effect=fit):
                self.assertEqual(detector.update(frame, result).status, "foreground")
        clean, initial, _, _ = camera(page, raw)
        self.assertEqual(detector.update(clean, initial).status, "clear")

    def test_low_texture_and_strong_foreground_keep_protection(self):
        page, raw = paper(*CASES[1])
        page.fill(230)
        detector = enroll(page, raw)
        frame, result, _, truth = camera(page, raw, kind="finger")
        mask = detector.update(frame, result).mask
        self.assertGreater(scores(mask, truth)[1], .95)
        severe = detector.update(np.full_like(frame, 50), result)
        self.assertEqual(severe.status, "excessive_change")
        self.assertIsNone(severe.mask)
        self.assertTrue(detector.reference_available)

    def test_blur_and_moderate_illumination(self):
        for case in CASES:
            page, raw = paper(*case)
            detector = enroll(page, raw)
            frame, result, _, _ = camera(page, raw)
            for sigma in (1, 2):
                blurred = cv2.GaussianBlur(frame, (0, 0), sigma)
                self.assertEqual(detector.update(blurred, result).status, "clear")
            dark = cv2.subtract(frame, (30,) * 3)
            self.assertEqual(detector.update(dark, result).status, "clear")
            dark[:, :640] = frame[:, :640]
            self.assertEqual(detector.update(dark, result).status, "clear")
