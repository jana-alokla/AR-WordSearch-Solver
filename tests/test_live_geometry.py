"""Independent, seeded printed grids with known physical corner identities."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ar_wordsearch.grid_detection import GridCandidate, detect_grid
from ar_wordsearch.live_solver import LiveSolver, LiveSolverConfig
from ar_wordsearch.occlusion import BoardOcclusionDetector
from ar_wordsearch.perspective import transform_points
from tests.test_tracking import (INITIAL_CORNERS, INITIAL_H, make_tracker, textured_frame,
                                 transformed_corners, warp_with)


def printed_grid(rows, cols, thickness, seed):
    rng = np.random.default_rng(seed)
    letters = rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), (rows, cols))
    image = np.full((720, 1280, 3), 250, np.uint8)
    pitch = 40
    x, y = 640 - cols * pitch // 2, 360 - rows * pitch // 2
    right, bottom = x + cols * pitch, y + rows * pitch
    corners = np.float32([[x, y], [right, y], [right, bottom], [x, bottom]])
    cv2.rectangle(image, (x, y), (right, bottom), (15,) * 3, thickness, cv2.LINE_AA)
    for (r, c), letter in np.ndenumerate(letters):
        font = cv2.FONT_HERSHEY_SIMPLEX
        (w, h), _ = cv2.getTextSize(letter, font, .85, 2)
        point = (x + c * pitch + (pitch - w) // 2, y + r * pitch + (pitch + h) // 2)
        cv2.putText(image, letter, point, font, .85, (15,) * 3, 2, cv2.LINE_AA)
    matrix = tuple("".join(row) for row in letters)
    return image, corners, matrix


def move(image, corners, angle, scale, tilt):
    affine = cv2.getRotationMatrix2D((640, 360), -angle, scale)
    target = cv2.transform(corners[None], affine)[0]
    target += np.float32([[1, 1], [-1, 0], [1, -1], [0, 0]]) * tilt
    motion = cv2.getPerspectiveTransform(corners, target)
    frame = cv2.warpPerspective(image, motion, (1280, 720), borderValue=(250,) * 3)
    return frame, target, motion


CASES = ((8, 10, 2, 53), (12, 12, 6, 94), (11, 9, 4, 107), (10, 13, 8, 183))


class TestLiveGeometry(unittest.TestCase):
    def test_rotation_and_scale_independent_of_feature_order(self):
        image = textured_frame()
        motion = np.vstack((cv2.getRotationMatrix2D((320, 240), 17, 1.04), [0, 0, 1]))
        frame = warp_with(image, motion)
        original = None
        for seed in (None, 5, 12, 16, 21, 28):
            tracker = make_tracker()
            self.assertTrue(tracker.initialize(image, INITIAL_CORNERS, INITIAL_H).valid)
            if seed is not None:
                # Permute the valid matches within their original LK slots.
                _, _, valid = tracker._round_trip_flow(image, frame, tracker._points)
                tracker._points[valid] = np.random.default_rng(seed).permutation(tracker._points[valid])
            result = tracker.update(frame)
            self.assertTrue(result.valid)
            error = np.linalg.norm(result.board_corners_xy - transformed_corners(motion), axis=1)
            self.assertLess(error.max(), 3.5)
            if original is None:
                original = result.board_corners_xy
            np.testing.assert_allclose(result.board_corners_xy, original, atol=1e-4)

    def test_nested_border_order_and_score_gate(self):
        image = np.zeros((360, 640), np.uint8)
        inner = np.float32([[100, 50], [300, 50], [300, 200], [100, 200]])
        outer = inner + np.float32([[-3, -3], [3, -3], [3, 3], [-3, 3]])
        ranked = [GridCandidate(outer, .99, 1, 1), GridCandidate(inner, .94, 1, 1)]
        with patch("ar_wordsearch.grid_detection.rank_candidates", return_value=ranked):
            for turn in range(4):
                tracked = np.roll(inner * 2, turn, axis=0)
                actual = detect_grid(image, (720, 1280), tracked=tracked, tolerance=12)
                np.testing.assert_array_equal(actual, tracked)
            # Independent acquisition, a distant prediction and a below-score
            # candidate must all leave the independent detector winner intact.
            np.testing.assert_array_equal(detect_grid(image, (720, 1280)), outer * 2)
            far = detect_grid(image, (720, 1280), tracked=inner * 2 + 80, tolerance=12)
            np.testing.assert_array_equal(far, outer * 2)
            ranked[1].score = .5
            actual = detect_grid(image, (720, 1280), tracked=inner * 2, tolerance=12)
            np.testing.assert_array_equal(actual, outer * 2)

    def test_moving_printed_boards(self):
        for case in CASES:
            with self.subTest(case=case):
                self.check_board(*case)

    def check_board(self, rows, cols, thickness, seed):
        image, corners, matrix = printed_grid(rows, cols, thickness, seed)
        words = tuple(row[:4] for row in matrix)
        solver = LiveSolver(words, config=LiveSolverConfig(sharpness_threshold=100))
        detector = BoardOcclusionDetector()
        for i in range(20):
            initial = solver.process_frame(image, timestamp=i / 30)
        self.assertEqual(initial.recognized_matrix, matrix)
        self.assertEqual({path.word for path in initial.canonical_paths}, set(words))
        self.assertTrue(detector.capture_reference(image, initial))
        pitch = initial.canonical_cell_size_px
        centers = np.float64([[(c + .5) * pitch - .5, (r + .5) * pitch - .5]
                              for r in range(rows) for c in range(cols)])
        original = transform_points(centers, initial.board_to_frame_homography)
        accepted = 0
        for step in range(1, 31):
            fraction = step / 30
            frame, target, motion = move(image, corners, 90 * fraction,
                                         1 - .12 * fraction, 16 * fraction)
            raw = solver.process_frame(frame, timestamp=(19 + step) / 30)
            self.assertTrue(raw.results_trusted)
            self.assertEqual(raw.puzzle_generation, initial.puzzle_generation)
            self.assertEqual((raw.canonical_rows, raw.canonical_cols), (rows, cols))
            self.assertEqual(raw.orientation_angle, initial.orientation_angle)
            self.assertEqual(raw.canonical_paths, initial.canonical_paths)
            # The physical border has a finite width. Measure temporal registration
            # separately against the known motion of the initial cell centers.
            errors = np.linalg.norm(raw.board_corners_xy - target, axis=1)
            self.assertLess(errors.max(), thickness + 2)
            registered = transform_points(transform_points(original, motion),
                                          raw.frame_to_board_homography)
            self.assertLess(np.linalg.norm(registered - centers, axis=1).mean(), 1)
            finding = detector.update(frame, raw)
            self.assertIsNotNone(finding.mask)
            self.assertLess(cv2.countNonZero(finding.mask), .005 * cv2.contourArea(target))
            if step > 15 and raw.reanchor_accepted:
                accepted += 1
        self.assertGreater(accepted, 0)
        blank = np.full_like(image, 250)
        lost = solver.process_frame(blank, timestamp=50 / 30)
        self.assertFalse(lost.results_trusted)
        self.assertIsNone(detector.update(blank, lost).mask)
        self.assertFalse(detector.reference_available)
        for i in range(24):
            recovered = solver.process_frame(image, timestamp=(51 + i) / 30)
            if recovered.results_trusted:
                break
        self.assertEqual(recovered.recognized_matrix, matrix)
        self.assertEqual(recovered.canonical_paths, initial.canonical_paths)
        self.assertEqual(detector.update(image, recovered).status, "no_reference")
