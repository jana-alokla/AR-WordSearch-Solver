import unittest
from pathlib import Path
import cv2
import numpy as np
from ar_wordsearch.templates import Glyph
from ar_wordsearch.letter_features import shape_features, FeatureLetterReader
from ar_wordsearch.letter_reader import LetterReader
from ar_wordsearch.letter_evaluation import confusion_matrix, metrics
from ar_wordsearch.cell_map_debug import inspect_cells
from ar_wordsearch.orientation import rotate_cell_map, rotate_image
from ar_wordsearch.tolerant_search import search_with_tolerance

ROOT = Path(__file__).resolve().parents[1]

class TestLetterFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.reader=FeatureLetterReader()
    def test_holes(self):
        im=np.zeros((40,40),np.uint8); cv2.rectangle(im,(8,8),(31,31),255,-1); cv2.rectangle(im,(14,14),(25,25),0,-1)
        self.assertEqual(shape_features(Glyph(im,1.)).holes,1)
        im[8:15,18:22]=0
        self.assertEqual(shape_features(Glyph(im,1.)).holes,0)
    def test_aspect(self):
        self.assertEqual(shape_features(self.reader.templates[0].glyph).aspect_ratio,self.reader.templates[0].glyph.aspect_ratio)
    def test_unknown(self):
        self.assertEqual(self.reader.read_glyphs([None])[0].letter,'?')
    def test_top3(self):
        for rd in self.reader.read_glyphs([t.glyph for t in self.reader.templates]):
            self.assertEqual(len({x.letter for x in rd.candidates}),3)
            self.assertEqual(rd.letter,rd.candidates[0].letter)
            self.assertTrue(all(0<=x.score<=1 for x in rd.candidates))
            self.assertEqual(list(rd.candidates),sorted(rd.candidates,key=lambda x:-x.score))
    def test_zero_weights_reproduce_baseline(self):
        glyphs=[t.glyph for t in self.reader.templates[::7]]
        a=LetterReader().read_glyphs(glyphs); b=FeatureLetterReader(0,0).read_glyphs(glyphs)
        self.assertEqual([x.letter for x in a],[x.letter for x in b])
        np.testing.assert_allclose([x.confidence for x in a],[x.confidence for x in b],atol=1e-6)

    def test_straight_stem_resolves_the_d_without_matching_the_absent_word(self):
        image = cv2.imread(str(ROOT / "examples/example_2.jpg"))
        _, _, grid, _, _ = inspect_cells(rotate_image(image, 90))
        self.assertIsNotNone(grid)
        upright = rotate_cell_map(grid, 270)
        reader = FeatureLetterReader(d_stem_weight=.09)
        before = self.reader.read_grid(upright)
        after = reader.read_grid(upright)
        self.assertEqual(before[7][7].letter, "O")
        self.assertEqual(after[7][7].letter, "D")
        results = search_with_tolerance(after, ("EDGE", "ROBOT"))
        self.assertEqual(tuple(item.status for item in results), ("exact", "not_found"))

    def test_confusion(self):
        cm=confusion_matrix(['ABC'],['AO?']); self.assertEqual(cm.shape,(26,27)); self.assertEqual(metrics(cm)['correct'],1); self.assertEqual(metrics(cm)['unknown'],1)
        with self.assertRaises(ValueError): confusion_matrix(['ABC'],['AB'])
