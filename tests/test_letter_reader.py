import unittest
from pathlib import Path
import cv2
import numpy as np
from ar_wordsearch.templates import ALPHABET, FONTS, SIZE, normalize_glyph
from ar_wordsearch.letter_reader import LetterReader
from ar_wordsearch.cell_map_debug import inspect_cells

ROOT=Path(__file__).resolve().parents[1]
class TestLetterReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.reader=LetterReader()
    def test_template_coverage(self):
        t=self.reader.templates
        self.assertEqual(len(t),312)
        self.assertEqual({(x.letter,x.font) for x in t},{(l,f) for l in ALPHABET for f in FONTS})
        for x in t:
            self.assertEqual(x.glyph.image.shape,(SIZE,SIZE))
            self.assertEqual(x.glyph.image.dtype,np.uint8)
            self.assertGreater(x.glyph.image.max(),0)
    def test_template_self_match(self):
        t=self.reader.templates
        readings=self.reader.read_glyphs([x.glyph for x in t])
        self.assertEqual([x.letter for x in readings],[x.letter for x in t])
    def test_connected_component_normalization(self):
        im=np.full((100,100),255,np.uint8)
        cv2.putText(im,'R',(27,70),cv2.FONT_HERSHEY_SIMPLEX,2,0,4)
        im[10,10]=0
        g=normalize_glyph(im)
        self.assertIsNotNone(g)
        n,*_=cv2.connectedComponents((g.image>128).astype(np.uint8))
        self.assertEqual(n,2)
        self.assertEqual(self.reader.read(im).letter,'R')
    def test_blank_returns_unknown(self):
        for v in (0,128,255):
            x=self.reader.read(np.full((40,40),v,np.uint8))
            self.assertEqual((x.letter,x.confidence,x.candidates),('?',0.,()))
    def test_top3_and_ncc(self):
        t=self.reader.templates[0]
        x=self.reader.read_glyphs([t.glyph])[0]
        self.assertEqual(len({c.letter for c in x.candidates}),3)
        self.assertEqual(x.confidence,x.candidates[0].score)
        self.assertEqual(x.letter,x.candidates[0].letter)
        self.assertTrue(all(0<=c.score<=1 for c in x.candidates))
        self.assertEqual(list(x.candidates),sorted(x.candidates,key=lambda c:-c.score))
        ref=cv2.matchTemplate(t.glyph.image,t.glyph.image,cv2.TM_CCOEFF_NORMED)[0,0]
        self.assertAlmostEqual(x.confidence,(float(ref)+1)/2,places=5)
    def test_integration_examples(self):
        for file,n in [('example_1.png',10),('example_2.jpg',12)]:
            _,_,c,_,_=inspect_cells(cv2.imread(str(ROOT/'examples'/file)))
            self.assertIsNotNone(c)
            reads=self.reader.read_grid(c)
            self.assertEqual(len(reads),n)
            self.assertTrue(all(len(row)==n for row in reads))
            self.assertTrue(all(x.letter in ALPHABET+'?' for row in reads for x in row))
            self.assertTrue(all(len(x.candidates)==3 for row in reads for x in row if x.letter!='?'))
