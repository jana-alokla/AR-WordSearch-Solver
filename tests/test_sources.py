import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.sources import VideoSource


class TestSources(unittest.TestCase):
    def test_still_image_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.png"
            cv2.imwrite(str(path), np.full((30, 40, 3), 100, dtype=np.uint8))
            with VideoSource(str(path)) as source:
                for _ in range(2):
                    ok, frame = source.read()
                    self.assertTrue(ok)
                    self.assertEqual(frame.shape, (30, 40, 3))

    def test_image_folder_source(self):
        with tempfile.TemporaryDirectory() as directory:
            for i in range(2):
                cv2.imwrite(str(Path(directory) / f"img_{i}.png"),
                            np.full((12, 13, 3), 100 + i, dtype=np.uint8))
            with VideoSource(directory, image_hold_sec=1.0) as source:
                ok, frame = source.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (12, 13, 3))


if __name__ == "__main__":
    unittest.main()
