import unittest

import cv2
import numpy as np

from ar_wordsearch.preprocessing import (
    FILTERS, THRESHOLDS, apply_filter, apply_threshold, corrupt_image,
    apply_clahe, apply_motion_blur, is_blurry, laplacian_variance,
    process_frame, psnr,
)


class TestPreprocessing(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((120, 160), 220, dtype=np.uint8)
        cv2.putText(self.gray, "AB8", (10, 75), cv2.FONT_HERSHEY_SIMPLEX,
                    1.6, 0, 3)

    def test_all_filters_preserve_shape_and_type(self):
        for name in FILTERS:
            with self.subTest(filter=name):
                actual = apply_filter(self.gray, name)
                self.assertEqual(actual.shape, self.gray.shape)
                self.assertEqual(actual.dtype, np.uint8)

    def test_binary_outputs(self):
        for name in THRESHOLDS:
            with self.subTest(threshold=name):
                actual = apply_threshold(self.gray, name)
                self.assertTrue(set(np.unique(actual)).issubset({0, 255}))

    def test_full_size_is_preserved_and_small_image_is_downscaled(self):
        frame = cv2.cvtColor(self.gray, cv2.COLOR_GRAY2BGR)
        result = process_frame(frame, detect_max_width=80)
        self.assertEqual(result.gray.shape, (120, 160))
        self.assertEqual(result.binary.shape, (120, 160))
        self.assertEqual(result.downscaled.shape, (60, 80))
        self.assertIn("preprocess_ms", result.times_ms)

    def test_psnr_identical_is_infinite_and_noise_reduces_it(self):
        self.assertEqual(psnr(self.gray, self.gray), float("inf"))
        noisy = corrupt_image(self.gray, "gaussian_noise", np.random.default_rng(1))
        self.assertGreater(psnr(self.gray, noisy), 0)
        self.assertLess(psnr(self.gray, noisy), float("inf"))

    def test_clahe_preserves_shape_and_dtype(self):
        enhanced = apply_clahe(self.gray)
        self.assertEqual(enhanced.shape, self.gray.shape)
        self.assertEqual(enhanced.dtype, np.uint8)

    def test_blur_score_drops_after_motion_blur(self):
        blurred = apply_motion_blur(self.gray, 11)
        sharp_score = laplacian_variance(self.gray)
        blurred_score = laplacian_variance(blurred)
        self.assertLess(blurred_score, sharp_score)
        decision_threshold = (sharp_score + blurred_score) / 2.0
        self.assertFalse(is_blurry(self.gray, threshold=decision_threshold))
        self.assertTrue(is_blurry(blurred, threshold=decision_threshold))

    def test_process_frame_reports_blur_and_clahe_timing(self):
        frame = cv2.cvtColor(self.gray, cv2.COLOR_GRAY2BGR)
        result = process_frame(frame, clahe=True)
        self.assertEqual(result.enhanced.shape, self.gray.shape)
        self.assertEqual(result.gray.shape, self.gray.shape)
        self.assertGreaterEqual(result.blur_score, 0.0)
        self.assertIn("clahe_ms", result.times_ms)
        self.assertIn("blur_ms", result.times_ms)

    def test_all_synthetic_corruptions_return_valid_shape(self):
        for corruption in ("gaussian_noise", "salt_pepper", "motion_blur", "uneven_light"):
            with self.subTest(corruption=corruption):
                actual = corrupt_image(self.gray, corruption, np.random.default_rng(3))
                self.assertEqual(actual.shape, self.gray.shape)
                self.assertEqual(actual.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
