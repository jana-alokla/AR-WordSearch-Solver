import unittest
from pathlib import Path
import cv2
import numpy as np

from ar_wordsearch.grid_size import infer_grid_size, estimate_axis, rectify_square_cells
from ar_wordsearch.grid_size_debug import inspect_size
from ar_wordsearch.perspective import transform_points, warp_grid

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


def synthetic(rows, cols, lines=False):
    a=np.full((rows*40,cols*40),255,np.uint8)
    for r in range(rows):
        for c in range(cols):
            ch=chr(65+(r*7+c*13)%26)
            (w,h),_=cv2.getTextSize(ch,cv2.FONT_HERSHEY_SIMPLEX,.7,2)
            cv2.putText(a,ch,(c*40+(40-w)//2,r*40+(40+h)//2),cv2.FONT_HERSHEY_SIMPLEX,.7,0,2,cv2.LINE_AA)
    if lines:
        for r in range(rows+1):
            y=min(r*40,a.shape[0]-1)
            cv2.line(a,(0,y),(a.shape[1]-1,y),0,2)
        for c in range(cols+1):
            x=min(c*40,a.shape[1]-1)
            cv2.line(a,(x,0),(x,a.shape[0]-1),0,2)
    return a


class TestGridSize(unittest.TestCase):
    def test_examples(self):
        for name,n in [('example_1.png',10),('example_2.jpg',12)]:
            with self.subTest(name=name):
                f=cv2.imread(str(EXAMPLES/name))
                _,r,m,_=inspect_size(f)
                self.assertIsNotNone(r)
                self.assertEqual((r.rows,r.cols),(n,n))
                self.assertEqual(r.warped_grid.shape[:2],(n*r.cell_size,n*r.cell_size))
                self.assertGreaterEqual(r.occupancy,.75)
                q=np.array(m['refined_corners'])
                h,w=r.warped_grid.shape[:2]
                dst=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
                np.testing.assert_allclose(transform_points(q,r.homography),dst,atol=1e-3)
                np.testing.assert_allclose(transform_points(dst,r.inverse_homography),q,atol=1e-3)

    def test_rotated_examples(self):
        for name,n in [('example_1.png',10),('example_2.jpg',12)]:
            f=cv2.imread(str(EXAMPLES/name))
            for k in (1,2,3):
                with self.subTest(name=name,k=k):
                    _,r,_,_=inspect_size(np.ascontiguousarray(np.rot90(f,k)))
                    self.assertIsNotNone(r)
                    self.assertEqual((r.rows,r.cols),(n,n))

    def test_all_counts(self):
        for n in range(8,17):
            with self.subTest(n=n):
                r=infer_grid_size(synthetic(n,n))
                self.assertIsNotNone(r)
                self.assertEqual((r[0].count,r[1].count),(n,n))

    def test_rectangular_and_lined(self):
        for rows,cols in [(8,8),(9,14),(12,16),(16,16)]:
            for lines in (False,True):
                with self.subTest(rows=rows,cols=cols,lines=lines):
                    r=infer_grid_size(synthetic(rows,cols,lines))
                    self.assertIsNotNone(r)
                    self.assertEqual((r[0].count,r[1].count),(rows,cols))

    def test_reject_blank_and_nonperiodic_profile(self):
        self.assertIsNone(infer_grid_size(np.full((480,480),255,np.uint8)))
        self.assertIsNone(estimate_axis(np.ones(480)))
        _,r,m,msg=inspect_size(np.full((480,640,3),255,np.uint8))
        self.assertIsNone(r)
        self.assertFalse(m['size_found'])
        self.assertEqual(msg,'NO GRID')

    def test_rectangular_final_warp_and_inverse(self):
        rows,cols=9,14
        a=synthetic(rows,cols)
        h,w=a.shape
        q=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
        provisional=warp_grid(a,q)
        r=rectify_square_cells(a,provisional,cell_size=48)
        self.assertIsNotNone(r)
        self.assertEqual(r.warped_grid.shape,(rows*48,cols*48))
        pts=np.float64([[70,80],[130,220],[200,100]])
        np.testing.assert_allclose(transform_points(transform_points(pts,r.homography),r.inverse_homography),pts,atol=1e-6)


if __name__=='__main__': unittest.main()
