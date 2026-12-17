import unittest

import numpy as np

from ar_wordsearch.lighting import LIGHTING_METHODS, normalize_recognition_image


class RecognitionLightingTests(unittest.TestCase):
    def test_methods_return_grayscale_without_mutating_input(self):
        image = np.full((96, 128, 3), 220, dtype=np.uint8)
        image[20:76, 35:42] = 15
        image[:, :64] = np.clip(image[:, :64].astype(np.int16) - 60, 0, 255)
        original = image.copy()

        for method in LIGHTING_METHODS:
            with self.subTest(method=method):
                result = normalize_recognition_image(image, method)
                self.assertEqual(result.shape, image.shape[:2])
                self.assertEqual(result.dtype, np.uint8)
                self.assertTrue(np.isfinite(result).all())
                np.testing.assert_array_equal(image, original)

    def test_accepts_grayscale_and_rejects_bad_options(self):
        image = np.zeros((64, 64), dtype=np.uint8)
        for method in LIGHTING_METHODS:
            self.assertEqual(normalize_recognition_image(image, method).shape, image.shape)
        with self.assertRaises(ValueError):
            normalize_recognition_image(image, "unsupported")
        with self.assertRaises(ValueError):
            normalize_recognition_image(image, "adaptive", adaptive_block_size=4)
        with self.assertRaises(ValueError):
            normalize_recognition_image(image, "background", background_sigma_fraction=0)


if __name__ == "__main__":
    unittest.main()
