import unittest
from ar_wordsearch.letter_reader import Candidate, LetterReading
from ar_wordsearch.tolerant_search import SearchPolicy, search_with_tolerance


def rd(letter, score=.96, alternatives=()):
    return LetterReading(letter, score, (Candidate(letter, score), *(Candidate(a,b) for a,b in alternatives)))


def edge_row():
    return [rd('E'), rd('O', .8806, [('D', .8617), ('Q', .8041)]), rd('G'), rd('E')]


class TestTolerantSearch(unittest.TestCase):
    def test_real_score_pattern(self):
        row = edge_row()
        result, = search_with_tolerance([row], ['EDGE'])
        self.assertEqual(result.status, 'uncertain')
        self.assertEqual(result.tolerant_matches[0].substitutions[0].cell, (0,1))
        self.assertEqual(result.tolerant_matches[0].substitutions[0].rank, 2)
        self.assertEqual(row[1].letter, 'O')

    def test_exact_has_priority(self):
        result, = search_with_tolerance([[rd(c) for c in 'EDGE'], edge_row()], ['EDGE'])
        self.assertEqual(result.status, 'exact')
        self.assertFalse(result.tolerant_matches)

    def test_reject_high_score_and_large_gap(self):
        for cell in [rd('O', .95, [('D',.94)]), rd('O', .88, [('D',.82)]), rd('O', .81, [('D',.79)])]:
            row = edge_row(); row[1] = cell
            self.assertEqual(search_with_tolerance([row], ['EDGE'])[0].status, 'not_found')

    def test_reject_unknown_and_missing_candidate(self):
        for cell in [LetterReading('?',0.,()), rd('O', .88, [('Q',.87)])]:
            row = edge_row(); row[1] = cell
            self.assertEqual(search_with_tolerance([row], ['EDGE'])[0].status, 'not_found')

    def test_two_substitutions_long_word(self):
        row = [rd(c) for c in 'CAMERA']
        row[0] = rd('G',.88,[('Q',.87),('C',.86)])
        row[4] = rd('P',.88,[('R',.87)])
        result, = search_with_tolerance([row], ['CAMERA'])
        self.assertEqual(result.status, 'uncertain')
        self.assertEqual(len(result.tolerant_matches[0].substitutions),2)
        self.assertEqual(result.tolerant_matches[0].substitutions[0].rank,3)
        self.assertEqual(search_with_tolerance([row], ['CAMERA'], SearchPolicy(max_substitutions=1))[0].status, 'not_found')
        row[5] = rd('H',.88,[('A',.87)])
        self.assertEqual(search_with_tolerance([row], ['CAMERA'])[0].status, 'not_found')

    def test_short_word_guard(self):
        row = edge_row(); row[2] = rd('C',.88,[('G',.87)])
        self.assertEqual(search_with_tolerance([row], ['EDGE'])[0].status, 'not_found')
        self.assertEqual(search_with_tolerance([edge_row()[:3]], ['EDG'])[0].status, 'not_found')

    def test_ambiguous_paths_rejected(self):
        result, = search_with_tolerance([edge_row(),edge_row()], ['EDGE'])
        self.assertEqual(result.status, 'ambiguous')
        self.assertFalse(result.found)
        self.assertGreaterEqual(result.rejected_paths, 2)

    def test_diagonal_and_missing_word(self):
        rows = [[rd('Z') for _ in range(4)] for _ in range(4)]
        for i,cell in enumerate(edge_row()): rows[3-i][3-i] = cell
        result, absent = search_with_tolerance(rows, ['EDGE','ROBOT'])
        self.assertEqual(result.status, 'uncertain')
        self.assertEqual(result.tolerant_matches[0].match.direction, (-1,-1))
        self.assertEqual(absent.status, 'not_found')

    def test_palindrome_dedup(self):
        row = [rd(c) for c in 'ABBA']
        row[1] = rd('P',.88,[('B',.87)])
        result, = search_with_tolerance([row], ['ABBA'])
        self.assertEqual(result.status, 'uncertain')

    def test_validation(self):
        with self.assertRaises(ValueError): search_with_tolerance([], ['EDGE'])
        with self.assertRaises(ValueError): SearchPolicy(max_substitutions=3)
        with self.assertRaises(ValueError): search_with_tolerance([[rd('A',.8,[('B',.9)])]], ['EDGE'])
