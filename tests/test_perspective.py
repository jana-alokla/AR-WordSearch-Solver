import unittest
from pathlib import Path
import cv2
import numpy as np

from ar_wordsearch.grid_detection import detect_grid
from ar_wordsearch.preprocessing import process_frame
from ar_wordsearch.perspective import refine_corners_subpixel, warp_grid, transform_points
from ar_wordsearch.perspective_debug import inspect_frame

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


class TestPerspective(unittest.TestCase):
    def test_subpixel_improves_synthetic_corner_estimate(self):
        gray = np.full((180, 240), 255, np.uint8)
        cv2.rectangle(gray, (30, 40), (200, 145), 0, -1)
        expected = np.float32([[29.5, 39.5], [200.5,39.5], [200.5,145.5], [29.5,145.5]])
        coarse = expected + np.float32([[2,2], [-2,2], [-2,-2], [2,-2]])
        refined = refine_corners_subpixel(gray, coarse)
        self.assertLess(np.linalg.norm(refined-expected), np.linalg.norm(coarse-expected))
        self.assertLess(float(np.max(np.linalg.norm(refined-expected,axis=1))), 1.)

    def test_example_warps_and_corner_correspondence(self):
        for name in ['example_1.png','example_2.jpg']:
            with self.subTest(name=name):
                frame = cv2.imread(str(EXAMPLES/name))
                corners = detect_grid(process_frame(frame).downscaled, frame.shape)
                self.assertIsNotNone(corners)
                r = warp_grid(frame, corners)
                h,w = r.warped_grid.shape[:2]
                self.assertGreater(min(w,h), 350)
                self.assertEqual(r.warped_grid.dtype, frame.dtype)
                dst = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
                np.testing.assert_allclose(transform_points(r.refined_corners,r.homography),dst,atol=1e-3)
                np.testing.assert_allclose(transform_points(dst,r.inverse_homography),r.refined_corners,atol=1e-3)
                np.testing.assert_allclose(r.inverse_homography @ r.homography,np.eye(3),atol=1e-8)

    def test_interior_point_roundtrip(self):
        frame = np.full((300,400,3),255,np.uint8)
        r = warp_grid(frame,np.float32([[60,40],[340,55],[320,270],[75,240]]))
        pts = np.float64([[130.2,90.7],[210.3,170.1],[260,220]])
        np.testing.assert_allclose(transform_points(transform_points(pts,r.homography),r.inverse_homography),pts,atol=1e-6)

    def test_rotated_example(self):
        frame = cv2.imread(str(EXAMPLES/'example_2.jpg'))
        for turns in [1,2,3]:
            with self.subTest(turns=turns):
                rotated = np.ascontiguousarray(np.rot90(frame,turns))
                _,r,meta,_ = inspect_frame(rotated)
                self.assertIsNotNone(r)
                self.assertLess(meta['max_corner_roundtrip_error_px'],1e-3)

    def test_blank_scene_has_no_warp(self):
        frame = np.full((480,640,3),245,np.uint8)
        _,r,meta,msg = inspect_frame(frame)
        self.assertIsNone(r)
        self.assertFalse(meta['grid_found'])
        self.assertTrue(msg.startswith('NO GRID'))

    def test_degenerate_quad_rejected(self):
        frame = np.full((200,200),255,np.uint8)
        with self.assertRaises(ValueError):
            warp_grid(frame,np.float32([[10,10],[20,20],[30,30],[40,40]]))


if __name__ == '__main__':
    unittest.main()
