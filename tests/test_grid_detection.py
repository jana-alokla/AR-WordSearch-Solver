import unittest
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.grid_detection import detect_grid, order_corners, rank_candidates
from ar_wordsearch.preprocessing import process_frame

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


class TestGridDetection(unittest.TestCase):
    def detect(self, frame):
        return detect_grid(process_frame(frame).downscaled, frame.shape)

    def test_corner_order_is_independent_of_input_order(self):
        q = np.float32([[10, 20], [90, 25], [85, 100], [5, 95]])
        for perm in [[3, 0, 2, 1], [1, 0, 3, 2]]:
            np.testing.assert_array_equal(order_corners(q[perm]), q)

    def test_example_one(self):
        frame = cv2.imread(str(EXAMPLES / 'example_1.png'))
        corners = self.detect(frame)
        self.assertIsNotNone(corners)
        expected = np.float32([[89, 238], [1149, 238], [1149, 1299], [89, 1299]])
        self.assertLess(float(np.max(np.linalg.norm(corners-expected, axis=1))), 25)

    def test_example_two_prefers_grid_over_larger_paper(self):
        frame = cv2.imread(str(EXAMPLES / 'example_2.jpg'))
        cs = rank_candidates(process_frame(frame).downscaled)
        self.assertGreaterEqual(cs[0].score, .78)
        self.assertTrue(any(cv2.contourArea(c.corners) > 1.5*cv2.contourArea(cs[0].corners)
                            and c.score < .78 for c in cs[1:]))
        self.assertIsNotNone(self.detect(frame))

    def test_rotated_examples(self):
        for name in ['example_1.png', 'example_2.jpg']:
            frame = cv2.imread(str(EXAMPLES / name))
            for turns in [1, 2, 3]:
                with self.subTest(name=name, turns=turns):
                    self.assertIsNotNone(self.detect(np.ascontiguousarray(np.rot90(frame, turns))))

    def test_blank_and_empty_frame_rejected(self):
        frame = np.full((480, 640, 3), 245, np.uint8)
        self.assertIsNone(self.detect(frame))
        cv2.rectangle(frame, (60, 30), (570, 450), (0, 0, 0), 4)
        self.assertIsNone(self.detect(frame))

    def test_framed_text_rejected(self):
        frame = np.full((480, 640, 3), 245, np.uint8)
        cv2.rectangle(frame, (60, 30), (570, 450), (0, 0, 0), 4)
        for i, line in enumerate(['A normal page of text.', 'The quick brown fox', 'jumps over the lazy dog.', 'Some additional words.', 'Not a word search grid.']):
            cv2.putText(frame, line, (80, 90 + 55*i), cv2.FONT_HERSHEY_SIMPLEX, .9, (0, 0, 0), 2)
        self.assertIsNone(self.detect(frame))


if __name__ == '__main__':
    unittest.main()
