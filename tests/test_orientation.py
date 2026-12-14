import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.cell_map import build_cell_map
from ar_wordsearch.cell_map_debug import inspect_cells
from ar_wordsearch.grid_size import GridSizeResult
from ar_wordsearch.letter_features import FeatureLetterReader
from ar_wordsearch.orientation import (
    ANGLES, OrientationTrial, choose_trial, detect_orientation,
    original_cell, rotate_cell_map, rotate_image,
)
from ar_wordsearch.perspective import transform_points
from ar_wordsearch.word_search import load_words

ROOT = Path(__file__).resolve().parents[1]


class TestOrientation(unittest.TestCase):
    def setUp(self):
        # A rectangular map with asymmetric pixels and a nonidentity homography.
        self.image = np.arange(24*40, dtype=np.uint16).reshape(24, 40).astype(np.uint8)
        h = np.array([[2.,0.,3.],[0.,2.,5.],[0.,0.,1.]])
        self.base = build_cell_map(GridSizeResult(3,5,8,None,None,None,1.,
                                   self.image,h,np.linalg.inv(h)))

    def test_rotated_pixels_and_cells(self):
        for angle in ANGLES:
            m = rotate_cell_map(self.base, angle)
            self.assertEqual((m.rows,m.cols), (5,3) if angle in (90,270) else (3,5))
            for r,c in m.cells:
                original = original_cell(r,c,3,5,angle)
                np.testing.assert_array_equal(m.crop(r,c), rotate_image(self.base.crop(*original),angle))
                self.assertEqual(m.cells[r,c].center_frame,self.base.cells[original].center_frame)

    def test_homography_roundtrip(self):
        for angle in ANGLES:
            m = rotate_cell_map(self.base,angle)
            p = np.array([cell.center_grid for cell in m.cells.values()])
            q = np.array([cell.center_frame for cell in m.cells.values()])
            np.testing.assert_allclose(transform_points(p,m.inverse_homography),q,atol=1e-7)
            np.testing.assert_allclose(transform_points(q,m.homography),p,atol=1e-7)

    def test_neighbors_and_no_mutation(self):
        before = self.base.warped_grid.copy()
        m = rotate_cell_map(self.base,90)
        self.assertEqual(len(m.cells[0,0].neighbors),3)
        self.assertEqual(len(m.cells[2,1].neighbors),8)
        m.warped_grid[:] = 0
        np.testing.assert_array_equal(self.base.warped_grid,before)

    def test_word_count_beats_confidence(self):
        t = OrientationTrial(0,self.base,(),(),2,.5,1.)
        other = replace(t,angle=90,found_count=1,mean_confidence=.99)
        result = choose_trial((t,other))
        self.assertEqual(result.selected.angle,0)
        self.assertTrue(result.resolved)

    def test_ties_and_zero_are_unresolved(self):
        t = OrientationTrial(0,self.base,(),(),2,.5,1.)
        other = replace(t,angle=90,mean_confidence=.9)
        result = choose_trial((t,other))
        self.assertEqual(result.selected.angle,90)
        self.assertFalse(result.resolved)
        self.assertEqual(result.tied_angles,(0,90))
        result = choose_trial((replace(t,found_count=0),replace(other,found_count=0)))
        self.assertFalse(result.resolved)
        self.assertEqual(result.reason,'no_exact_word_evidence')

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError): rotate_cell_map(self.base,45)
        with self.assertRaises(ValueError): original_cell(20,0,3,5,90)
        with self.assertRaises(ValueError): detect_orientation(self.base,[])

    def test_examples_all_four_warp_rotations(self):
        reader = FeatureLetterReader(hole_weight=.05,aspect_weight=0.)
        words = load_words(ROOT/'words.txt')
        for name in ('example_1.png','example_2.jpg'):
            _,_,base,_,message = inspect_cells(cv2.imread(str(ROOT/'examples'/name)))
            self.assertIsNotNone(base,message)
            # Isolate orientation from grid re-detection: rotate the clean warp.
            for angle in ANGLES:
                with self.subTest(image=name,angle=angle):
                    result = detect_orientation(rotate_cell_map(base,angle),words,reader)
                    self.assertTrue(result.resolved)
                    self.assertEqual(result.selected.angle,(-angle)%360)
                    self.assertEqual(result.selected.found_count,8)
                    self.assertFalse(next(w for w in result.selected.words if w.word=='ROBOT').found)


if __name__ == '__main__':
    unittest.main()
