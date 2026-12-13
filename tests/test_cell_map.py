import unittest
from pathlib import Path
import cv2
import numpy as np
from ar_wordsearch.cell_map import build_cell_map
from ar_wordsearch.cell_map_debug import inspect_cells
from ar_wordsearch.perspective import transform_points,warp_grid
from ar_wordsearch.grid_size import rectify_square_cells
from test_grid_size import synthetic

EXAMPLES=Path(__file__).resolve().parents[1]/'examples'

class TestCellMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.maps=[]
        for name in ('example_1.png','example_2.jpg'):
            frame=cv2.imread(str(EXAMPLES/name))
            _,_,m,_,_=inspect_cells(frame)
            cls.maps.append(m)

    def test_examples_counts(self):
        for m,n in zip(self.maps,(10,12)):
            self.assertEqual((m.rows,m.cols,len(m.cells)),(n,n,n*n))

    def test_neighbors_corner_edge_center(self):
        for m in self.maps:
            self.assertEqual(len(m.cells[0,0].neighbors),3)
            self.assertEqual(len(m.cells[0,1].neighbors),5)
            self.assertEqual(len(m.cells[1,1].neighbors),8)
            self.assertEqual(set(m.cells[0,0].neighbors),{(0,1),(1,0),(1,1)})

    def test_adjacency_symmetry_and_bounds(self):
        for m in self.maps:
            for k,cell in m.cells.items():
                self.assertNotIn(k,cell.neighbors)
                self.assertEqual(len(cell.neighbors),len(set(cell.neighbors)))
                for n in cell.neighbors:
                    self.assertIn(k,m.cells[n].neighbors)
                    self.assertEqual(max(abs(k[0]-n[0]),abs(k[1]-n[1])),1)

    def test_centers_roundtrip(self):
        for m in self.maps:
            p=np.array([c.center_grid for c in m.cells.values()])
            q=np.array([c.center_frame for c in m.cells.values()])
            np.testing.assert_allclose(transform_points(q,m.homography),p,atol=1e-6)
            self.assertEqual(m.cells[0,0].center_grid,((m.cell_size-1)/2,)*2)

    def test_crops_cover_grid_and_are_independent(self):
        for m in self.maps:
            s=m.cell_size
            out=np.empty_like(m.warped_grid)
            for k,c in m.cells.items():
                x0,y0,x1,y1=c.bounds
                patch=m.crop(*k)
                self.assertEqual(patch.shape[:2],(s,s))
                out[y0:y1,x0:x1]=patch
                self.assertFalse(np.shares_memory(patch,m.warped_grid))
            np.testing.assert_array_equal(out,m.warped_grid)

    def test_rectangular_and_rejection(self):
        a=synthetic(9,14); h,w=a.shape
        grid=rectify_square_cells(a,warp_grid(a,np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])))
        m=build_cell_map(grid)
        self.assertEqual((m.rows,m.cols,len(m.cells)),(9,14,126))
        self.assertEqual(set(m.cells[8,13].neighbors),{(7,12),(7,13),(8,12)})
        _,_,m,meta,msg=inspect_cells(np.full((480,640,3),255,np.uint8))
        self.assertIsNone(m); self.assertFalse(meta['cell_map_found']); self.assertEqual(msg,'NO GRID')
