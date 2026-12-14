import unittest
import cv2
import numpy as np
from ar_wordsearch.templates import Glyph
from ar_wordsearch.letter_features import shape_features, FeatureLetterReader
from ar_wordsearch.letter_reader import LetterReader
from ar_wordsearch.letter_evaluation import confusion_matrix, metrics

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
    def test_confusion(self):
        cm=confusion_matrix(['ABC'],['AO?']); self.assertEqual(cm.shape,(26,27)); self.assertEqual(metrics(cm)['correct'],1); self.assertEqual(metrics(cm)['unknown'],1)
        with self.assertRaises(ValueError): confusion_matrix(['ABC'],['AB'])
