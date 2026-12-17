import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ar_wordsearch.tracking import (
    PlanarGridTracker,
    TrackingConfig,
    TrackingFailureReason,
)


FRAME_SHAPE = (480, 640)
INITIAL_CORNERS = np.float32([
    [100, 80], [520, 80], [520, 400], [100, 400],
])
BOARD_CORNERS = np.float32([
    [0, 0], [419, 0], [419, 319], [0, 319],
])
INITIAL_H = cv2.getPerspectiveTransform(INITIAL_CORNERS, BOARD_CORNERS)


def textured_frame(seed=42):
    rng = np.random.default_rng(seed)
    frame = np.full(FRAME_SHAPE, 230, dtype=np.uint8)
    cv2.fillConvexPoly(frame, INITIAL_CORNERS.astype(np.int32), 245)
    cv2.polylines(frame, [INITIAL_CORNERS.astype(np.int32)], True, 15, 3)
    for _ in range(500):
        x = int(rng.integers(108, 513))
        y = int(rng.integers(88, 393))
        color = int(rng.choice((20, 45, 80, 120, 180)))
        if rng.random() < 0.5:
            cv2.circle(frame, (x, y), int(rng.integers(1, 4)), color, -1)
        else:
            cv2.rectangle(frame, (x, y), (x + 3, y + 3), color, -1)
    return frame


def warp_with(frame, transform):
    return cv2.warpPerspective(frame, transform, (FRAME_SHAPE[1], FRAME_SHAPE[0]))


def transformed_corners(transform):
    return cv2.perspectiveTransform(
        INITIAL_CORNERS.reshape(-1, 1, 2), transform,
    ).reshape(-1, 2)


def make_tracker(**overrides):
    values = {"max_features": 300, "min_features": 12}
    values.update(overrides)
    return PlanarGridTracker(TrackingConfig(**values))


class TestPlanarGridTracker(unittest.TestCase):
    def setUp(self):
        self.frame = textured_frame()

    def initialize(self, tracker=None, frame=None):
        if tracker is None:
            tracker = make_tracker()
        result = tracker.initialize(
            self.frame if frame is None else frame,
            INITIAL_CORNERS,
            INITIAL_H,
        )
        self.assertTrue(result.valid, result.failure_reason)
        self.assertFalse(result.redetection_required)
        return tracker, result

    def test_initialization_and_static_frame(self):
        tracker, initial = self.initialize()
        self.assertGreaterEqual(initial.feature_count, tracker.config.min_features)
        self.assertTrue(tracker.tracking_valid)
        result = tracker.update(self.frame.copy())
        self.assertTrue(result.valid, result.failure_reason)
        self.assertLess(float(np.max(np.linalg.norm(
            result.board_corners_xy - INITIAL_CORNERS, axis=1,
        ))), 0.75)
        self.assertIsNotNone(result.previous_to_current_homography)

    def test_translation_tracks_known_corners(self):
        tracker, _ = self.initialize()
        transform = np.array([[1.0, 0.0, 12.0],
                              [0.0, 1.0, -7.0],
                              [0.0, 0.0, 1.0]], dtype=np.float64)
        result = tracker.update(warp_with(self.frame, transform))
        self.assertTrue(result.valid, result.failure_reason)
        errors = np.linalg.norm(result.board_corners_xy - transformed_corners(transform), axis=1)
        self.assertLess(float(errors.max()), 1.0)

    def test_arbitrary_in_plane_rotation_and_scaling(self):
        center = (FRAME_SHAPE[1] / 2, FRAME_SHAPE[0] / 2)
        affine = cv2.getRotationMatrix2D(center, 17.0, 1.04)
        transform = np.vstack((affine, [0.0, 0.0, 1.0]))
        tracker, _ = self.initialize()
        result = tracker.update(warp_with(self.frame, transform))
        self.assertTrue(result.valid, result.failure_reason)
        errors = np.linalg.norm(result.board_corners_xy - transformed_corners(transform), axis=1)
        self.assertLess(float(errors.max()), 3.5)

    def test_perspective_transformation(self):
        tracker, _ = self.initialize()
        target = np.float32([[112, 62], [548, 105], [489, 421], [74, 369]])
        transform = cv2.getPerspectiveTransform(INITIAL_CORNERS, target).astype(np.float64)
        result = tracker.update(warp_with(self.frame, transform))
        self.assertTrue(result.valid, result.failure_reason)
        errors = np.linalg.norm(result.board_corners_xy - target, axis=1)
        self.assertLess(float(errors.max()), 1.5)

    def test_ransac_rejects_outlier_correspondences(self):
        tracker, _ = self.initialize()
        previous = tracker.feature_points
        transform = np.array([[1.0, 0.0, 5.0],
                              [0.0, 1.0, 3.0],
                              [0.0, 0.0, 1.0]], dtype=np.float64)
        current = cv2.perspectiveTransform(
            previous.reshape(-1, 1, 2), transform,
        ).reshape(-1, 2)
        count = len(current)
        outlier_count = max(4, count // 4)
        current[:outlier_count] += np.float32([80.0, -55.0])
        previous_cv = previous.reshape(-1, 1, 2).astype(np.float32)
        current_cv = current.reshape(-1, 1, 2).astype(np.float32)
        status = np.ones((count, 1), dtype=np.uint8)
        error = np.zeros((count, 1), dtype=np.float32)
        with patch(
            "ar_wordsearch.tracking.cv2.calcOpticalFlowPyrLK",
            side_effect=[
                (current_cv, status, error),
                (previous_cv, status, error),
            ],
        ):
            result = tracker.update(self.frame.copy())
        self.assertTrue(result.valid, result.failure_reason)
        self.assertLess(result.inlier_ratio, 1.0)
        self.assertGreaterEqual(result.inlier_count, tracker.config.min_inliers)
        self.assertLess(
            float(np.max(np.linalg.norm(
                result.board_corners_xy - transformed_corners(transform), axis=1,
            ))), 1.0,
        )

    def test_partial_occlusion_keeps_distributed_track(self):
        tracker, _ = self.initialize()
        transform = np.array([[1.0, 0.0, 4.0],
                              [0.0, 1.0, 2.0],
                              [0.0, 0.0, 1.0]], dtype=np.float64)
        frame = warp_with(self.frame, transform)
        cv2.rectangle(frame, (310, 240), (520, 400), 245, -1)
        result = tracker.update(frame)
        self.assertTrue(result.valid, result.failure_reason)
        self.assertGreaterEqual(result.inlier_spatial_bins, tracker.config.min_spatial_bins)
        self.assertLess(
            float(np.max(np.linalg.norm(
                result.board_corners_xy - transformed_corners(transform), axis=1,
            ))), 2.0,
        )

    def test_insufficient_features_fails_safely(self):
        blank = np.full(FRAME_SHAPE, 128, dtype=np.uint8)
        tracker = make_tracker()
        result = tracker.initialize(blank, INITIAL_CORNERS, INITIAL_H)
        self.assertFalse(result.valid)
        self.assertTrue(result.redetection_required)
        self.assertEqual(result.failure_reason, TrackingFailureReason.INSUFFICIENT_FEATURES)
        self.assertFalse(tracker.tracking_valid)
        self.assertIsNone(result.frame_to_board_homography)

    def test_invalid_initial_geometry_and_homography_are_rejected(self):
        tracker = make_tracker()
        invalid = tracker.initialize(
            self.frame,
            np.float32([[100, 100], [200, 200], [300, 300], [400, 400]]),
            INITIAL_H,
        )
        self.assertEqual(invalid.failure_reason, TrackingFailureReason.INVALID_BOARD_GEOMETRY)
        singular = tracker.initialize(
            self.frame, INITIAL_CORNERS, np.zeros((3, 3), dtype=np.float64),
        )
        self.assertEqual(singular.failure_reason, TrackingFailureReason.INVALID_HOMOGRAPHY)

    def test_projective_denominator_crossing_board_is_rejected(self):
        tracker = make_tracker()
        horizon_crossing = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, -300.0],
        ])
        result = tracker.initialize(self.frame, INITIAL_CORNERS, horizon_crossing)
        self.assertEqual(
            result.failure_reason,
            TrackingFailureReason.INVALID_PROJECTIVE_DENOMINATOR,
        )

    def test_degenerate_estimated_homography_invalidates_tracker(self):
        tracker, _ = self.initialize()
        degenerate = np.zeros((3, 3), dtype=np.float64)
        inliers = np.ones((len(tracker.feature_points), 1), dtype=np.uint8)
        with patch(
            "ar_wordsearch.tracking.cv2.findHomography",
            return_value=(degenerate, inliers),
        ):
            result = tracker.update(self.frame.copy())
        self.assertFalse(result.valid)
        self.assertTrue(result.redetection_required)
        self.assertEqual(result.failure_reason, TrackingFailureReason.INVALID_HOMOGRAPHY)
        self.assertFalse(tracker.tracking_valid)
        self.assertIsNone(tracker.board_to_frame_homography)
        self.assertIsNone(result.board_corners_xy)

    def test_implausible_board_scale_change_is_rejected(self):
        tracker, _ = self.initialize()
        previous = tracker.feature_points.astype(np.float32)
        center = np.array([FRAME_SHAPE[1] / 2, FRAME_SHAPE[0] / 2])
        current = (previous - center) * 0.1 + center
        previous_cv = previous.reshape(-1, 1, 2)
        current_cv = current.reshape(-1, 1, 2)
        status = np.ones((len(previous), 1), dtype=np.uint8)
        error = np.zeros((len(previous), 1), dtype=np.float32)
        with patch(
            "ar_wordsearch.tracking.cv2.calcOpticalFlowPyrLK",
            side_effect=[
                (current_cv, status, error),
                (previous_cv, status, error),
            ],
        ):
            result = tracker.update(self.frame.copy())
        self.assertEqual(
            result.failure_reason,
            TrackingFailureReason.IMPLAUSIBLE_SCALE_CHANGE,
        )
        self.assertTrue(result.redetection_required)
        self.assertIsNone(result.frame_to_board_homography)

    def test_tracking_loss_does_not_publish_stale_geometry(self):
        tracker, _ = self.initialize()
        lost = np.full(FRAME_SHAPE, 128, dtype=np.uint8)
        result = tracker.update(lost)
        self.assertFalse(result.valid)
        self.assertTrue(result.redetection_required)
        self.assertIsNotNone(result.failure_reason)
        self.assertFalse(tracker.tracking_valid)
        self.assertIsNone(tracker.frame_to_board_homography)
        self.assertIsNone(tracker.board_corners_xy)
        next_result = tracker.update(self.frame)
        self.assertEqual(next_result.failure_reason, TrackingFailureReason.NOT_INITIALIZED)

    def test_feature_replenishment_after_tracking_drop(self):
        config = TrackingConfig(
            max_features=300,
            min_features=12,
            min_tracked_points=8,
            min_inliers=8,
            replenish_below_fraction=0.99,
        )
        tracker = PlanarGridTracker(config)
        tracker, initial = self.initialize(tracker)
        self.assertGreaterEqual(initial.feature_count, 100)
        transform = np.array([[1.0, 0.0, 3.0],
                              [0.0, 1.0, 2.0],
                              [0.0, 0.0, 1.0]], dtype=np.float64)
        frame = warp_with(self.frame, transform)
        cv2.rectangle(frame, (100, 80), (260, 400), 245, -1)
        result = tracker.update(frame)
        self.assertTrue(result.valid, result.failure_reason)
        self.assertGreater(result.replenished_count, 0)
        self.assertGreaterEqual(result.feature_count, config.min_features)

    def test_canonical_homography_composition(self):
        tracker, initial = self.initialize()
        transform = np.array([[1.0, 0.0, 9.0],
                              [0.0, 1.0, -4.0],
                              [0.0, 0.0, 1.0]], dtype=np.float64)
        result = tracker.update(warp_with(self.frame, transform))
        self.assertTrue(result.valid, result.failure_reason)
        expected = initial.frame_to_board_homography @ np.linalg.inv(
            result.previous_to_current_homography
        )
        points = transformed_corners(transform)
        actual_board = cv2.perspectiveTransform(
            points.reshape(-1, 1, 2), result.frame_to_board_homography,
        ).reshape(-1, 2)
        expected_board = cv2.perspectiveTransform(
            points.reshape(-1, 1, 2), expected,
        ).reshape(-1, 2)
        np.testing.assert_allclose(actual_board, expected_board, atol=1e-4)
        back_to_frame = cv2.perspectiveTransform(
            actual_board.reshape(-1, 1, 2), result.board_to_frame_homography,
        ).reshape(-1, 2)
        np.testing.assert_allclose(back_to_frame, points, atol=1e-3)

    def test_multiframe_corner_accuracy_and_drift(self):
        tracker, _ = self.initialize()
        cumulative = np.eye(3, dtype=np.float64)
        for index in range(1, 7):
            step = np.array([[1.0, 0.0, 1.25],
                             [0.0, 1.0, 0.8],
                             [0.0, 0.0, 1.0]], dtype=np.float64)
            cumulative = step @ cumulative
            result = tracker.update(warp_with(self.frame, cumulative))
            with self.subTest(frame=index):
                self.assertTrue(result.valid, result.failure_reason)
                errors = np.linalg.norm(
                    result.board_corners_xy - transformed_corners(cumulative), axis=1,
                )
                self.assertLess(float(errors.max()), 1.5)

    def test_input_frames_and_initial_geometry_are_not_modified(self):
        frame_before = self.frame.copy()
        corners = INITIAL_CORNERS.copy()
        corners_before = corners.copy()
        homography = INITIAL_H.copy()
        homography_before = homography.copy()
        tracker = make_tracker()
        tracker.initialize(self.frame, corners, homography)
        tracker.update(self.frame.copy())
        np.testing.assert_array_equal(self.frame, frame_before)
        np.testing.assert_array_equal(corners, corners_before)
        np.testing.assert_array_equal(homography, homography_before)

    def test_invalid_frame_shape_invalidates_tracking(self):
        tracker, _ = self.initialize()
        result = tracker.update(np.zeros((120, 160), dtype=np.uint8))
        self.assertEqual(result.failure_reason, TrackingFailureReason.INVALID_FRAME)
        self.assertFalse(tracker.tracking_valid)

    def test_reset_requires_fresh_initialization(self):
        tracker, _ = self.initialize()
        tracker.reset()
        self.assertFalse(tracker.tracking_valid)
        self.assertEqual(
            tracker.update(self.frame).failure_reason,
            TrackingFailureReason.NOT_INITIALIZED,
        )


class TestTrackingConfiguration(unittest.TestCase):
    def test_rejects_inconsistent_thresholds(self):
        with self.assertRaises(ValueError):
            TrackingConfig(max_features=8, min_features=12)
        with self.assertRaises(ValueError):
            TrackingConfig(min_tracked_points=3)
        with self.assertRaises(ValueError):
            TrackingConfig(min_inlier_ratio=1.5)
        with self.assertRaises(ValueError):
            TrackingConfig(lk_window_size=(20, 21))
        with self.assertRaises(ValueError):
            TrackingConfig(min_board_area_scale_ratio=1.2, max_board_area_scale_ratio=1.1)
        with self.assertRaises(ValueError):
            TrackingConfig(ransac_confidence=1.0)


if __name__ == "__main__":
    unittest.main()
