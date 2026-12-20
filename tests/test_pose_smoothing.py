import unittest
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np

from ar_wordsearch.overlay import CanonicalOverlayRenderer
from ar_wordsearch.perspective import transform_points
from ar_wordsearch.pose_smoothing import DisplayPoseSmoother, PoseSmoothingConfig
from ar_wordsearch.projection import project_and_composite
from ar_wordsearch.temporal import TemporalQualityGate
from tests.test_overlay import ACROSS, frame_result


BOARD = np.float32([[0, 0], [575, 0], [575, 479], [0, 479]])
SCENE = np.float64([[340, 110], [905, 130], [925, 600], [320, 585]])
BASE = frame_result(ACROSS, rows=10, cols=12, size=48)


def observation(index, corners=SCENE, **changes):
    matrix = cv2.getPerspectiveTransform(BOARD, np.float32(corners))
    result = replace(BASE, frame_id=index, board_to_frame_homography=matrix,
                     frame_to_board_homography=np.linalg.inv(matrix))
    return replace(result, **changes)


def projected(result):
    return transform_points(BOARD, result.board_to_frame_homography)


def moving_scene(i):
    """Translation, rotation and uniform scale about the projected center."""
    phase = 2 * np.pi * i
    center = SCENE.mean(axis=0)
    angle = np.deg2rad(8 * np.sin(phase / 120))
    scale = 1 + .08 * np.sin(phase / 180)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    shift = [100 * np.sin(phase / 150), 40 * np.sin(phase / 100)]
    return (SCENE - center) @ rotation.T * scale + center + shift


class TestDisplayPoseSmoother(unittest.TestCase):
    def setUp(self):
        self.smoother = DisplayPoseSmoother()

    def update(self, index, corners=SCENE, **changes):
        return self.smoother.update(observation(index, corners, **changes), timestamp=index / 30)

    def assert_hidden(self, display):
        self.assertIsNone(display.board_to_frame_homography)
        self.assertIsNone(display.frame_to_board_homography)

    def test_initial_and_stationary_rectangular_board_uses_canonical_order(self):
        for i in range(5):
            display = self.update(i, board_corners_xy=np.roll(SCENE, i, axis=0))
            self.assertEqual(display.orientation_angle, 90)
            np.testing.assert_allclose(projected(display), SCENE, atol=1e-5)
        display = self.update(5, SCENE + 1, board_corners_xy=SCENE[::-1])
        delta = projected(display) - SCENE
        self.assertTrue(np.all((delta > 0) & (delta < 1)))

    def test_stationary_jitter_reduction(self):
        rng = np.random.default_rng(53)
        samples = SCENE + rng.normal(0, .8, (300, 4, 2))
        shown = np.array([projected(self.update(i, raw)) for i, raw in enumerate(samples)])
        self.assertLess(np.linalg.norm(shown - SCENE), .6 * np.linalg.norm(samples - SCENE))
        self.assertLess(np.linalg.norm(np.diff(shown, axis=0)),
                        .5 * np.linalg.norm(np.diff(samples, axis=0)))

    def test_translation_ema_and_pose_only_update(self):
        self.update(0)
        display = self.update(1, SCENE + [1, 0])
        edges = np.linalg.norm(np.roll(SCENE, -1, axis=0) - SCENE, axis=1)
        pitch = np.mean(edges / [12, 10, 12, 10])
        alpha = .2 + .8 * (1 / (.125 * pitch))**2
        np.testing.assert_allclose(projected(display), SCENE + [alpha, 0], atol=1e-4)
        self.assertIs(display.canonical_paths, BASE.canonical_paths)
        self.assertEqual(display.result_revision, BASE.result_revision)

    def test_equal_motion_in_cells_has_equal_response_at_different_scales(self):
        responses = []
        for scale in (.5, 1., 1.5):
            self.smoother.reset()
            self.update(0, SCENE * scale)
            display = self.update(1, (SCENE + [1, 0]) * scale)
            responses.append(projected(display) / scale)
        np.testing.assert_allclose(responses[0], responses[1], atol=1e-4)
        np.testing.assert_allclose(responses[1], responses[2], atol=1e-4)

    def test_rotation_scale_and_perspective_use_one_weight_for_all_corners(self):
        center = SCENE.mean(axis=0)
        rotation = cv2.getRotationMatrix2D(tuple(center), .4, 1)
        rotated = cv2.transform(SCENE[None], rotation)[0]
        for target in (rotated, center + (SCENE - center) * 1.006,
                       SCENE + [[1, -2], [3, 0], [-1, 1], [0, 2]]):
            with self.subTest(target=target):
                self.smoother.reset()
                self.update(0)
                display = self.update(1, target)
                delta = projected(display) - SCENE
                weight = np.linalg.norm(delta) / np.linalg.norm(target - SCENE)
                self.assertTrue(.2 < weight < 1)
                np.testing.assert_allclose(delta, weight * (target - SCENE), atol=1e-4)
                np.testing.assert_allclose(
                    display.frame_to_board_homography @ display.board_to_frame_homography,
                    np.eye(3), atol=1e-8,
                )

    def test_fast_translation_and_rotation_restart_at_raw_pose(self):
        self.update(0)
        shifted = SCENE + [80, -35]
        rotated = cv2.transform(
            shifted[None], cv2.getRotationMatrix2D((640, 360), 15, 1),
        )[0]
        for i, corners in enumerate((shifted, rotated), 1):
            np.testing.assert_allclose(projected(self.update(i, corners)), corners, atol=1e-4)
        np.testing.assert_allclose(projected(self.update(3, rotated)), rotated, atol=1e-4)

    def test_displacement_cap_applies_to_each_reconstructed_corner(self):
        self.smoother = DisplayPoseSmoother(PoseSmoothingConfig(max_displacement_px=.75))
        offsets = []
        for i in range(120):
            target = moving_scene(i)
            delta = projected(self.update(i, target)) - np.float32(target)
            offsets.append(np.linalg.norm(delta, axis=1).max())
        self.assertLessEqual(max(offsets), .75)
        self.assertGreater(max(offsets), .7)

    def test_revision_and_temporary_quality_rejection_preserve_history(self):
        self.update(0)
        quality = TemporalQualityGate().evaluate(
            SCENE, np.zeros((480, 576), np.uint8), tracking_valid=True, rows=10, cols=12,
        )
        self.assertFalse(quality.recognition_eligible)
        result = self.update(1, SCENE + 1, result_revision=50, quality_result=quality)
        self.assertEqual(result.result_revision, 50)
        self.assertIs(result.quality_result, quality)
        self.assertTrue(np.all(projected(result) < SCENE + 1))

    def test_each_context_change_restarts_without_lag(self):
        for changes in (dict(puzzle_generation=2), dict(orientation_angle=180),
                        dict(canonical_rows=12, canonical_board_height_px=576),
                        dict(canonical_cols=10, canonical_board_width_px=480),
                        dict(canonical_rows=20, canonical_cols=24, canonical_cell_size_px=24),
                        dict(image_width=1024), dict(image_height=768)):
            with self.subTest(changes=changes):
                self.smoother.reset()
                self.update(0)
                display = self.update(1, SCENE + 1, **changes)
                np.testing.assert_allclose(projected(display), SCENE + 1, atol=1e-5)

    def test_loss_and_replacement_hide_both_maps_then_recover_raw(self):
        for changes in (dict(tracking_valid=False), dict(results_trusted=False),
                        dict(orientation_resolved=False), dict(replacement_suspected=True),
                        dict(replacement_confirmed=True)):
            with self.subTest(changes=changes):
                self.smoother.reset()
                self.update(0)
                self.assert_hidden(self.update(1, **changes))
                np.testing.assert_allclose(projected(self.update(2, SCENE + 1)), SCENE + 1)

    def test_explicit_reset_and_elapsed_time(self):
        self.update(0)
        self.smoother.reset()
        np.testing.assert_allclose(projected(self.update(0, SCENE + 1)), SCENE + 1)
        for i, now in enumerate((.5, .2), 1):
            shown = self.smoother.update(observation(i, SCENE + i + 1), timestamp=now)
            np.testing.assert_allclose(projected(shown), SCENE + i + 1)

    def test_duplicate_and_older_frames_cannot_replay_geometry(self):
        self.update(10)
        for i in (10, 4, 9):
            self.assert_hidden(self.update(i, SCENE + 10))
        np.testing.assert_allclose(projected(self.update(11, SCENE + 1)), SCENE + 1)

    def test_invalid_dimensions_and_homographies(self):
        invalid = [None, np.eye(2), np.zeros((3, 3)), np.ones((3, 3)),
                   np.diag([np.inf, 1, 1]), np.diag([1, np.nan, 1]),
                   np.diag([1e-8, 1, 1]), np.diag([1e-14, 1, 1]),
                   np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 200]])]
        changes = [dict(board_to_frame_homography=m) for m in invalid]
        changes.extend([dict(canonical_board_width_px=None), dict(canonical_rows=11),
                        dict(canonical_cell_size_px=0), dict(image_height=-1),
                        dict(orientation_angle=15)])
        for i, change in enumerate(changes):
            with self.subTest(change=change):
                self.assert_hidden(self.update(i, **change))
        np.testing.assert_allclose(projected(self.update(20)), SCENE)

    def test_homogeneous_scale_equivalence_and_inverse(self):
        matrix = observation(0).board_to_frame_homography
        for i, scale in enumerate((1e-200, -1e200, -1., 1e200)):
            shown = self.update(i, board_to_frame_homography=scale * matrix)
            np.testing.assert_allclose(projected(shown), SCENE, atol=1e-5)
            back = transform_points(SCENE, shown.frame_to_board_homography)
            np.testing.assert_allclose(back, BOARD, atol=1e-5)

    def test_failed_candidate_fit_falls_back_to_current_raw(self):
        self.update(0)
        raw = observation(1, SCENE + 1)
        with patch("ar_wordsearch.pose_smoothing.cv2.getPerspectiveTransform",
                   return_value=np.zeros((3, 3))):
            display = self.smoother.update(raw, timestamp=.03)
        np.testing.assert_allclose(projected(display), SCENE + 1)

    def test_read_only_inputs_and_t52_projection(self):
        self.update(0)
        raw = observation(1, SCENE + 2, board_corners_xy=SCENE.copy(),
                          feature_points_xy=BASE.feature_points_xy.copy())
        arrays = (raw.board_to_frame_homography, raw.frame_to_board_homography,
                  raw.board_corners_xy, raw.feature_points_xy)
        copies = [a.copy() for a in arrays]
        for a in arrays:
            a.setflags(write=False)
        display = self.smoother.update(raw, timestamp=.03)
        self.assertIsNot(display, raw)
        self.assertIs(display.board_corners_xy, raw.board_corners_xy)
        frame = np.zeros((720, 1280, 3), np.uint8)
        renderer = CanonicalOverlayRenderer()
        overlay = renderer.render(raw)
        self.assertIs(renderer.render(display), overlay)
        shown = project_and_composite(frame, overlay, display)
        self.assertTrue(shown.any())
        self.assertFalse(np.array_equal(shown, project_and_composite(frame, overlay, raw)))
        lost = self.update(2, tracking_valid=False)
        np.testing.assert_array_equal(project_and_composite(frame, overlay, lost), frame)
        for actual, expected in zip(arrays, copies):
            np.testing.assert_array_equal(actual, expected)

    def test_invalid_config_and_timestamp(self):
        for name in vars(PoseSmoothingConfig()):
            for value in (True, 0, -1, np.nan, np.inf):
                with self.assertRaises(ValueError):
                    PoseSmoothingConfig(**{name: value})
        with self.assertRaises(ValueError):
            PoseSmoothingConfig(min_alpha=1.1)
        with self.assertRaises(ValueError):
            self.smoother.update(BASE, timestamp=np.nan)


if __name__ == "__main__":
    unittest.main()
