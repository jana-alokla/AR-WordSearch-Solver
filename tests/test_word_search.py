import tempfile
import unittest
from pathlib import Path
from ar_wordsearch.word_search import DIRECTIONS, search_words, load_words


class TestWordSearch(unittest.TestCase):
    def test_all_eight_directions(self):
        for dr,dc in DIRECTIONS:
            with self.subTest(direction=(dr,dc)):
                grid = [['X']*7 for _ in range(7)]
                for i,letter in enumerate('ABC'):
                    grid[3+i*dr][3+i*dc] = letter
                result, = search_words(grid, ['ABC'])
                self.assertTrue(result.found)
                self.assertEqual(len(result.matches),1)
                self.assertEqual(result.matches[0].direction,(dr,dc))
                self.assertEqual(result.matches[0].cells,tuple((3+i*dr,3+i*dc) for i in range(3)))

    def test_multiple_occurrences(self):
        result, = search_words(['CATXCAT'], ['CAT'])
        self.assertEqual([m.start for m in result.matches], [(0,0),(0,4)])

    def test_palindrome_deduplication(self):
        result, = search_words(['LEVEL'], ['LEVEL'])
        self.assertEqual(len(result.matches),1)

    def test_overlapping_words(self):
        a,b = search_words(['CAT','XRX','XTX'],['CAT','ART'])
        self.assertTrue(a.found and b.found)
        self.assertIn((0,1),a.matches[0].cells)
        self.assertIn((0,1),b.matches[0].cells)

    def test_missing_unknown_and_no_wrap(self):
        results = search_words(['AB','?C'], ['ABC','ACB','AA','ZZ'])
        self.assertTrue(all(not x.found and not x.matches for x in results))

    def test_validation(self):
        for grid in ([],['AB','A'],['A!']):
            with self.assertRaises(ValueError):
                search_words(grid,['A'])
        with self.assertRaises(ValueError):
            search_words(['ABC'],['A?'])

    def test_single_letter_and_duplicate_words(self):
        result, = search_words(['ABA'], ['a','A'])
        self.assertEqual(len(result.matches),2)
        self.assertEqual(result.matches[0].direction,(0,0))

    def test_load_words(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'words.txt'
            path.write_text(' cat\nDOG\n\nCAT\n',encoding='utf-8-sig')
            self.assertEqual(load_words(path),('CAT','DOG'))
