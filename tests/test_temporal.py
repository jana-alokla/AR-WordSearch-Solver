import unittest

import cv2
import numpy as np

from ar_wordsearch.preprocessing import apply_motion_blur
from ar_wordsearch.temporal import (
    QualityRejectionReason,
    TemporalConfig,
    TemporalQualityGate,
)


BOARD_CORNERS = np.float64([
    [40, 35], [280, 35], [280, 235], [40, 235],
])


def sharp_board() -> np.ndarray:
    image = np.full((256, 256), 225, dtype=np.uint8)
    for coordinate in range(16, 257, 32):
        cv2.line(image, (coordinate, 0), (coordinate, 255), 35, 2)
        cv2.line(image, (0, coordinate), (255, coordinate), 35, 2)
    for row in range(8):
        for col in range(8):
            x = col * 32 + 11
            y = row * 32 + 23
            cv2.line(image, (x, y), (x + 8, y - 11), 0, 3)
            cv2.line(image, (x + 8, y - 11), (x + 15, y), 0, 3)
            cv2.line(image, (x + 4, y - 5), (x + 12, y - 5), 0, 2)
    return image


class TestTemporalQualityGate(unittest.TestCase):
    def observe(
        self,
        gate,
        corners=BOARD_CORNERS,
        image=None,
        **kwargs,
    ):
        return gate.evaluate(
            corners,
            sharp_board() if image is None else image,
            tracking_valid=True,
            rows=10,
            cols=10,
            **kwargs,
        )

    def test_first_observation_has_no_motion_history(self):
        gate = TemporalQualityGate()
        result = self.observe(gate)

        self.assertTrue(result.tracking_valid)
        self.assertFalse(result.geometrically_stable)
        self.assertTrue(result.sharp)
        self.assertIsNone(result.mean_corner_displacement_px)
        self.assertIsNone(result.normalized_mean_motion)
        self.assertEqual(result.consecutive_quality_confirmation_count, 0)
        self.assertFalse(result.recognition_eligible)
        self.assertEqual(
            result.rejection_reason,
            QualityRejectionReason.INSUFFICIENT_MOTION_HISTORY,
        )

    def test_identical_stationary_geometry_confirms_after_consecutive_observations(self):
        gate = TemporalQualityGate()
        results = [self.observe(gate) for _ in range(4)]

        self.assertTrue(all(result.sharp for result in results))
        self.assertFalse(results[0].geometrically_stable)
        self.assertTrue(results[-1].geometrically_stable)
        self.assertEqual(results[-1].mean_corner_displacement_px, 0.0)
        self.assertEqual(results[-1].max_corner_displacement_px, 0.0)
        self.assertEqual(results[-1].consecutive_quality_confirmation_count, 1)
        self.assertTrue(results[-1].recognition_eligible)

    def test_small_acceptable_motion_can_settle_and_become_eligible(self):
        gate = TemporalQualityGate()
        self.observe(gate, BOARD_CORNERS)
        moved = BOARD_CORNERS + np.float64([0.5, 0.0])
        first_motion = self.observe(gate, moved)
        self.observe(gate, moved)
        self.observe(gate, moved)
        settled = self.observe(gate, moved)

        self.assertAlmostEqual(first_motion.mean_corner_displacement_px, 0.5)
        self.assertLess(first_motion.normalized_mean_motion, 0.05)
        self.assertTrue(settled.geometrically_stable)
        self.assertTrue(settled.recognition_eligible)

    def test_detector_reanchor_does_not_count_pose_correction_as_physical_motion(self):
        gate = TemporalQualityGate()
        for _ in range(5):
            ready = self.observe(gate)
        self.assertTrue(ready.recognition_eligible)

        tracked = BOARD_CORNERS + [2.0, 0.0]
        corrected = BOARD_CORNERS + [2.5, 0.0]
        before_reanchor = self.observe(gate, tracked)
        material = gate.reanchor(
            tracked, corrected, material_change_px=3.0,
        )
        self.assertFalse(material)
        result = self.observe(gate, corrected)
        self.assertAlmostEqual(before_reanchor.mean_corner_displacement_px, 2.0)
        self.assertAlmostEqual(result.mean_corner_displacement_px, 0.0)

    def test_material_reanchor_starts_fresh_confirmation_without_false_motion(self):
        gate = TemporalQualityGate()
        for _ in range(5):
            self.observe(gate)
        corrected = BOARD_CORNERS + [6.0, 0.0]

        self.assertTrue(gate.reanchor(
            BOARD_CORNERS, corrected, material_change_px=3.0,
        ))
        observations = [self.observe(gate, corrected) for _ in range(5)]
        self.assertEqual(observations[0].mean_corner_displacement_px, 0.0)
        self.assertFalse(observations[0].geometrically_stable)
        self.assertTrue(any(item.recognition_eligible for item in observations))
        self.assertTrue(observations[-1].recognition_eligible)

    def test_repeated_reanchors_do_not_starve_stability_confirmation(self):
        gate = TemporalQualityGate()
        corners = BOARD_CORNERS.copy()
        eligible_after_reanchors = []
        for block in range(4):
            tracked = corners + [float(block * 5), 0.0]
            corrected = tracked + [4.0, 0.0]
            gate.reanchor(tracked, corrected, material_change_px=3.0)
            corners = corrected
            results = [self.observe(gate, corners) for _ in range(5)]
            eligible_after_reanchors.append(any(
                item.recognition_eligible for item in results
            ))
        self.assertEqual(eligible_after_reanchors, [True] * 4)

    def test_large_translation_is_unstable(self):
        gate = TemporalQualityGate()
        self.observe(gate)
        result = self.observe(gate, BOARD_CORNERS + [12.0, -7.0])

        self.assertAlmostEqual(result.mean_corner_displacement_px, np.hypot(12, 7))
        self.assertGreater(result.max_corner_displacement_px, 3.0)
        self.assertFalse(result.geometrically_stable)
        self.assertFalse(result.recognition_eligible)
        self.assertEqual(result.rejection_reason, QualityRejectionReason.UNSTABLE_MOTION)

    def test_rotation_and_scaling_report_corner_motion(self):
        center = (160.0, 135.0)
        affine = cv2.getRotationMatrix2D(center, 8.0, 1.05)
        transform = np.vstack((affine, [0.0, 0.0, 1.0]))
        transformed = cv2.perspectiveTransform(
            BOARD_CORNERS.reshape(-1, 1, 2), transform,
        ).reshape(-1, 2)
        expected = np.linalg.norm(transformed - BOARD_CORNERS, axis=1)
        gate = TemporalQualityGate()
        self.observe(gate)
        result = self.observe(gate, transformed)

        self.assertAlmostEqual(
            result.mean_corner_displacement_px, float(expected.mean()), places=5,
        )
        self.assertAlmostEqual(
            result.max_corner_displacement_px, float(expected.max()), places=5,
        )
        self.assertFalse(result.geometrically_stable)

    def test_slow_accumulated_motion_fails_cumulative_limit(self):
        gate = TemporalQualityGate()
        results = []
        for step in range(12):
            results.append(self.observe(gate, BOARD_CORNERS + [float(step), 0.0]))

        self.assertTrue(all(result.max_corner_displacement_px is None
                            or result.max_corner_displacement_px <= 1.5
                            for result in results))
        self.assertTrue(all(not result.geometrically_stable for result in results))
        self.assertTrue(any(
            result.cumulative_normalized_mean_motion is not None
            and result.cumulative_normalized_mean_motion
            > gate.config.max_cumulative_mean_cell_fraction
            for result in results
        ))

    def test_sharpness_distinguishes_sharp_gaussian_and_motion_blur(self):
        image = sharp_board()
        gaussian = cv2.GaussianBlur(image, (9, 9), 2.0)
        motion = apply_motion_blur(image, kernel_size=15)
        gate = TemporalQualityGate()
        sharp = self.observe(gate, image=image)
        gaussian_result = self.observe(gate, image=gaussian)
        motion_result = self.observe(gate, image=motion)

        self.assertGreater(sharp.blur_score, gate.config.sharpness_threshold)
        self.assertLess(gaussian_result.blur_score, sharp.blur_score)
        self.assertLess(motion_result.blur_score, sharp.blur_score)
        self.assertTrue(sharp.sharp)
        self.assertFalse(gaussian_result.sharp)
        self.assertFalse(motion_result.sharp)
        self.assertEqual(gaussian_result.rejection_reason, QualityRejectionReason.BLURRY)

    def test_missing_nonfinite_and_nonconvex_corners_are_rejected_and_reset(self):
        invalid_inputs = (
            None,
            np.float64([[40, 35], [280, 35], [np.nan, 235], [40, 235]]),
            np.float64([[40, 35], [280, 235], [280, 35], [40, 235]]),
        )
        for corners in invalid_inputs:
            with self.subTest(corners=corners):
                gate = TemporalQualityGate()
                self.observe(gate)
                result = gate.evaluate(
                    corners, sharp_board(), tracking_valid=True, rows=10, cols=10,
                )
                self.assertFalse(result.geometrically_stable)
                self.assertFalse(result.recognition_eligible)
                self.assertEqual(result.rejection_reason, QualityRejectionReason.INVALID_CORNERS)
                recovered = self.observe(gate)
                self.assertEqual(
                    recovered.rejection_reason,
                    QualityRejectionReason.INSUFFICIENT_MOTION_HISTORY,
                )

    def test_empty_invalid_and_blank_board_images_are_rejected(self):
        invalid_images = (
            None,
            np.empty((0, 0), dtype=np.uint8),
            np.zeros((1, 1), dtype=np.uint8),
            np.zeros((32, 32, 4), dtype=np.uint8),
            np.zeros((32, 32), dtype=np.float32),
        )
        for image in invalid_images:
            with self.subTest(image_shape=None if image is None else image.shape):
                result = TemporalQualityGate().evaluate(
                    BOARD_CORNERS, image, tracking_valid=True, rows=10, cols=10,
                )
                self.assertFalse(result.sharp)
                self.assertIsNone(result.blur_score)
                self.assertIn(
                    QualityRejectionReason.INVALID_BOARD_IMAGE,
                    result.rejection_reasons,
                )
                self.assertFalse(result.recognition_eligible)

        blank_result = self.observe(
            TemporalQualityGate(), image=np.zeros((32, 32), dtype=np.uint8),
        )
        self.assertEqual(blank_result.blur_score, 0.0)
        self.assertEqual(blank_result.rejection_reason, QualityRejectionReason.BLURRY)

    def test_tracking_loss_and_board_replacement_reset_motion_history(self):
        gate = TemporalQualityGate()
        for _ in range(4):
            result = self.observe(gate)
        self.assertTrue(result.geometrically_stable)

        lost = gate.evaluate(
            BOARD_CORNERS, sharp_board(), tracking_valid=False, rows=10, cols=10,
        )
        self.assertFalse(lost.tracking_valid)
        self.assertEqual(lost.rejection_reason, QualityRejectionReason.TRACKING_LOST)
        after_loss = self.observe(gate)
        self.assertEqual(
            after_loss.rejection_reason,
            QualityRejectionReason.INSUFFICIENT_MOTION_HISTORY,
        )

        replaced = self.observe(gate, BOARD_CORNERS + [30, 0], board_replaced=True)
        self.assertIsNone(replaced.mean_corner_displacement_px)
        self.assertEqual(
            replaced.rejection_reason,
            QualityRejectionReason.INSUFFICIENT_MOTION_HISTORY,
        )

    def test_blurry_or_unstable_frames_reset_quality_confirmation_and_recover(self):
        gate = TemporalQualityGate()
        sharp = sharp_board()
        for _ in range(4):
            ready = self.observe(gate, image=sharp)
        self.assertTrue(ready.recognition_eligible)

        blurry = cv2.GaussianBlur(sharp, (9, 9), 2.0)
        blurred = self.observe(gate, image=blurry)
        self.assertTrue(blurred.geometrically_stable)
        self.assertFalse(blurred.sharp)
        self.assertFalse(blurred.recognition_eligible)
        self.assertEqual(blurred.consecutive_quality_confirmation_count, 0)

        recovered = self.observe(gate, image=sharp)
        self.assertTrue(recovered.recognition_eligible)
        self.assertEqual(recovered.consecutive_quality_confirmation_count, 1)

        shifted = self.observe(gate, BOARD_CORNERS + [10, 0], image=sharp)
        self.assertFalse(shifted.recognition_eligible)
        self.assertEqual(shifted.consecutive_quality_confirmation_count, 0)
        settled = [
            self.observe(gate, BOARD_CORNERS + [10, 0], image=sharp)
            for _ in range(4)
        ]
        self.assertTrue(settled[-1].recognition_eligible)

    def test_custom_thresholds_change_confirmation_and_motion_decisions(self):
        config = TemporalConfig(
            max_mean_corner_displacement_px=0.25,
            max_corner_displacement_px=0.5,
            max_mean_motion_cell_fraction=0.01,
            max_motion_cell_fraction=0.02,
            stable_confirmations=1,
            sharpness_threshold=0.0,
        )
        gate = TemporalQualityGate(config)
        first = self.observe(gate)
        second = self.observe(gate, BOARD_CORNERS + [0.5, 0])

        self.assertFalse(first.geometrically_stable)
        self.assertFalse(second.geometrically_stable)
        self.assertEqual(second.mean_corner_displacement_px, 0.5)
        self.assertEqual(gate.config.stable_confirmations, 1)

    def test_canonical_correspondence_invalidity_resets_without_motion_claim(self):
        gate = TemporalQualityGate()
        for _ in range(4):
            stable = self.observe(gate)
        self.assertTrue(stable.geometrically_stable)

        invalid = self.observe(gate, canonical_correspondence_valid=False)
        self.assertEqual(
            invalid.rejection_reason,
            QualityRejectionReason.INVALID_CANONICAL_CORRESPONDENCE,
        )
        self.assertIsNone(invalid.mean_corner_displacement_px)
        first_after_reset = self.observe(gate)
        self.assertEqual(
            first_after_reset.rejection_reason,
            QualityRejectionReason.INSUFFICIENT_MOTION_HISTORY,
        )

    def test_input_corner_and_image_arrays_are_not_modified(self):
        gate = TemporalQualityGate()
        corners = BOARD_CORNERS.copy()
        image = sharp_board()
        corners_before = corners.copy()
        image_before = image.copy()
        gate.evaluate(corners, image, tracking_valid=True, rows=10, cols=10)
        gate.evaluate(corners, image, tracking_valid=True, rows=10, cols=10)

        self.assertTrue(np.array_equal(corners, corners_before))
        self.assertTrue(np.array_equal(image, image_before))

    def test_configuration_rejects_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            TemporalConfig(stable_confirmations=0)
        with self.assertRaises(ValueError):
            TemporalConfig(sharpness_threshold=-1)
        with self.assertRaises(ValueError):
            TemporalConfig(max_corner_displacement_px=float("inf"))


if __name__ == "__main__":
    unittest.main()
