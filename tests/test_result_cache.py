import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import patch

from ar_wordsearch.letter_reader import Candidate, LetterReading
from ar_wordsearch.result_cache import (
    CacheInvalidationReason,
    WordSearchResultCache,
)
from ar_wordsearch.temporal_voting import TemporalVotingResult
from ar_wordsearch.tolerant_search import SearchPolicy, complete_search
from ar_wordsearch.word_search import search_words


SIZE = 8
WORDS = ("CAT", "ZZZ")


def reading(letter, candidates=None):
    if letter == "?":
        return LetterReading("?", 0.0, ())
    candidates = candidates or ((letter, 0.95),)
    entries = tuple(Candidate(char, score) for char, score in candidates)
    return LetterReading(letter, entries[0].score, entries)


def consensus(rows, *, readings=None, ready=True, changed=False):
    rows = tuple(rows)
    if readings is None:
        readings = tuple(
            tuple(reading(char) for char in row)
            for row in rows
        )
    unresolved = sum(row.count("?") for row in rows)
    return TemporalVotingResult(
        consensus_matrix=rows,
        cells=(),
        consensus_readings=readings,
        accepted_observations=5 if ready else 2,
        unresolved_cells=unresolved,
        consensus_ready=ready,
        consensus_matrix_changed=changed,
        rejection_reason=None,
    )


def board_with_row(row):
    return (row,) + tuple("X" * len(row) for _ in range(len(row) - 1))


class TestWordSearchResultCache(unittest.TestCase):
    def setUp(self):
        self.cache = WordSearchResultCache()
        self.board = consensus(board_with_row("CATXXXXX"))

    def process(self, cache=None, board=None, words=WORDS, **kwargs):
        return (cache or self.cache).process(
            self.board if board is None else board,
            words,
            puzzle_generation=kwargs.pop("puzzle_generation", "puzzle-1"),
            orientation_angle=kwargs.pop("orientation_angle", 0),
            canonical_cell_identity=kwargs.pop("canonical_cell_identity", "cells-1"),
            search_policy=kwargs.pop("search_policy", None),
        )

    def test_initial_ready_consensus_is_a_miss_and_runs_both_search_stages(self):
        with (
            patch("ar_wordsearch.result_cache.search_words", wraps=search_words) as exact,
            patch("ar_wordsearch.result_cache.complete_search",
                  wraps=complete_search) as tolerant,
        ):
            result = self.process()

        self.assertTrue(result.cache_valid)
        self.assertFalse(result.cache_hit)
        self.assertTrue(result.cache_miss)
        self.assertEqual(exact.call_count, 1)
        self.assertEqual(tolerant.call_count, 1)
        self.assertEqual(tolerant.call_args.args[1], result.exact_results)
        self.assertEqual(result.exact_search_call_count, 1)
        self.assertEqual(result.tolerant_search_call_count, 1)
        self.assertEqual(result.cache_miss_count, 1)
        self.assertGreaterEqual(result.search_execution_ms, 0)
        self.assertGreaterEqual(result.cache_lookup_ms, 0)

    def test_unchanged_matrix_hits_even_if_change_flag_is_true(self):
        first = self.process()
        repeated = consensus(self.board.consensus_matrix, changed=True)
        result = self.process(board=repeated)

        self.assertTrue(first.cache_miss)
        self.assertTrue(result.cache_hit)
        self.assertTrue(result.cache_valid)
        self.assertEqual(result.cache_hit_count, 1)
        self.assertEqual(result.cache_miss_count, 1)
        self.assertEqual(result.exact_search_call_count, 1)
        self.assertEqual(result.tolerant_search_call_count, 1)

    def test_changed_matrix_causes_new_search_even_if_change_flag_is_false(self):
        self.process()
        changed_rows = ("CAGXXXXX",) + self.board.consensus_matrix[1:]
        result = self.process(board=consensus(changed_rows, changed=False))

        self.assertTrue(result.cache_miss)
        self.assertEqual(
            result.invalidation_reason,
            CacheInvalidationReason.CONSENSUS_MATRIX_CHANGED,
        )
        self.assertEqual(result.exact_search_call_count, 2)
        self.assertEqual(result.tolerant_search_call_count, 2)

    def test_candidate_only_change_reuses_frozen_supporting_evidence(self):
        first_readings = self.board.consensus_readings
        self.process()
        changed_readings = tuple(
            tuple(reading(char, ((char, 0.95), ("Z" if char != "Z" else "Y", 0.80)))
                  if char != "?" else reading("?")
                  for char in row)
            for row in self.board.consensus_matrix
        )
        changed_evidence = consensus(
            self.board.consensus_matrix,
            readings=changed_readings,
            changed=False,
        )
        result = self.process(board=changed_evidence)

        self.assertTrue(result.cache_hit)
        self.assertEqual(result.exact_search_call_count, 1)
        self.assertEqual(result.tolerant_search_call_count, 1)
        self.assertEqual(result.supporting_readings, first_readings)
        self.assertNotEqual(result.supporting_readings, changed_evidence.consensus_readings)

    def test_incomplete_window_never_publishes_or_runs_search(self):
        incomplete = consensus(self.board.consensus_matrix, ready=False)
        result = self.process(board=incomplete)

        self.assertFalse(result.cache_valid)
        self.assertFalse(result.cache_hit)
        self.assertFalse(result.cache_miss)
        self.assertFalse(result.consensus_ready)
        self.assertEqual(result.rejection_reason, "consensus_incomplete")
        self.assertEqual(result.search_results, ())
        self.assertEqual(result.exact_search_call_count, 0)
        self.assertEqual(result.tolerant_search_call_count, 0)

    def test_ready_matrix_with_unknowns_preserves_unknown_cell_semantics(self):
        rows = ("CA?XXXXX",) + tuple("X" * SIZE for _ in range(SIZE - 1))
        result = self.process(board=consensus(rows), words=("CAT",))
        self.assertTrue(result.cache_valid)
        self.assertFalse(result.fully_resolved)
        self.assertEqual(result.unresolved_cells, 1)
        self.assertEqual(result.search_results[0].status, "not_found")

    def test_exact_results_missing_words_and_exact_priority_are_preserved(self):
        result = self.process()
        by_word = {item.word: item for item in result.search_results}
        self.assertEqual(by_word["CAT"].status, "exact")
        self.assertTrue(result.exact_results[0].found)
        self.assertEqual(by_word["ZZZ"].status, "not_found")
        self.assertEqual(tuple(item.word for item in result.missing_results), ("ZZZ",))
        self.assertEqual(result.uncertain_results, ())

    def test_tolerant_completion_returns_uncertain_and_missing_results(self):
        letters = "CAMXRA"
        row = letters + "XX"
        rows = board_with_row(row)
        readings = [list(line) for line in consensus(rows).consensus_readings]
        readings[0][3] = reading("X", (("X", 0.90), ("E", 0.89)))
        result = self.process(
            board=consensus(rows, readings=tuple(tuple(line) for line in readings)),
            words=("CAMERA", "ZZZZ"),
        )

        self.assertEqual(result.search_results[0].status, "uncertain")
        self.assertEqual(result.search_results[1].status, "not_found")
        self.assertEqual(result.uncertain_results[0].word, "CAMERA")
        self.assertEqual(result.missing_results[0].word, "ZZZZ")
        self.assertEqual(result.canonical_paths[0].cells[3], (0, 3))

    def test_context_generation_dimensions_orientation_and_cell_identity_invalidate(self):
        self.process()
        changed_generation = self.process(puzzle_generation="puzzle-2")
        self.assertEqual(
            changed_generation.invalidation_reason,
            CacheInvalidationReason.PUZZLE_GENERATION_CHANGED,
        )

        larger_rows = tuple("A" * 9 for _ in range(9))
        changed_dimensions = self.process(
            board=consensus(larger_rows), puzzle_generation="puzzle-2",
        )
        self.assertEqual(
            changed_dimensions.invalidation_reason,
            CacheInvalidationReason.GRID_DIMENSIONS_CHANGED,
        )
        changed_orientation = self.process(
            board=consensus(larger_rows), puzzle_generation="puzzle-2",
            orientation_angle=90,
        )
        self.assertEqual(
            changed_orientation.invalidation_reason,
            CacheInvalidationReason.CANONICAL_ORIENTATION_CHANGED,
        )
        changed_cells = self.process(
            board=consensus(larger_rows), puzzle_generation="puzzle-2",
            orientation_angle=90,
            canonical_cell_identity="cells-2",
        )
        self.assertEqual(
            changed_cells.invalidation_reason,
            CacheInvalidationReason.CELL_IDENTITY_CHANGED,
        )

    def test_word_list_and_search_policy_changes_invalidate(self):
        self.process()
        changed_words = self.process(words=("CAT",))
        self.assertEqual(
            changed_words.invalidation_reason,
            CacheInvalidationReason.WORD_LIST_CHANGED,
        )
        custom = SearchPolicy(min_candidate_score=0.75)
        changed_policy = self.process(words=("CAT",), search_policy=custom)
        self.assertEqual(
            changed_policy.invalidation_reason,
            CacheInvalidationReason.SEARCH_POLICY_CHANGED,
        )

    def test_explicit_tracking_loss_and_manual_reset_recompute_same_matrix(self):
        first = self.process()
        self.cache.invalidate(CacheInvalidationReason.TRACKING_LOSS)
        after_loss = self.process()
        self.assertEqual(
            after_loss.invalidation_reason,
            CacheInvalidationReason.TRACKING_LOSS,
        )
        self.cache.reset()
        after_reset = self.process()
        self.assertEqual(after_reset.invalidation_reason, CacheInvalidationReason.MANUAL)
        self.assertEqual(first.exact_search_call_count, 1)
        self.assertEqual(after_reset.exact_search_call_count, 3)
        self.assertEqual(after_reset.tolerant_search_call_count, 3)

    def test_explicit_puzzle_replacement_does_not_reuse_same_matrix(self):
        self.process()
        self.cache.invalidate(CacheInvalidationReason.PUZZLE_REPLACED)
        result = self.process()
        self.assertEqual(result.invalidation_reason, CacheInvalidationReason.PUZZLE_REPLACED)
        self.assertTrue(result.cache_miss)
        self.assertEqual(result.exact_search_call_count, 2)

    def test_camera_pose_changes_are_not_part_of_the_cache_identity(self):
        self.process()
        for simulated_pose_revision in range(1, 4):
            with self.subTest(pose_revision=simulated_pose_revision):
                result = self.process()
                self.assertTrue(result.cache_hit)
        self.assertEqual(result.exact_search_call_count, 1)

    def test_cached_paths_are_canonical_row_column_indices(self):
        result = self.process()
        path, = result.canonical_paths
        self.assertEqual(path.word, "CAT")
        self.assertEqual(path.cells, ((0, 0), (0, 1), (0, 2)))
        self.assertEqual(path.start, (0, 0))
        self.assertEqual(path.direction, (0, 1))

    def test_input_and_cached_output_are_immutable(self):
        source_matrix = self.board.consensus_matrix
        source_readings = self.board.consensus_readings
        result = self.process()
        self.assertEqual(self.board.consensus_matrix, source_matrix)
        self.assertEqual(self.board.consensus_readings, source_readings)
        with self.assertRaises(FrozenInstanceError):
            result.cache_valid = False
        with self.assertRaises(TypeError):
            result.consensus_matrix[0] = "Z" * SIZE
        with self.assertRaises(FrozenInstanceError):
            result.canonical_paths[0].word = "BAD"

    def test_search_failure_discards_partial_results_and_does_not_publish_stale_data(self):
        successful = self.process()
        changed_rows = ("CAGXXXXX",) + self.board.consensus_matrix[1:]
        failed_board = consensus(changed_rows)
        with patch(
            "ar_wordsearch.result_cache.complete_search",
            side_effect=RuntimeError("simulated tolerant search failure"),
        ):
            failed = self.process(board=failed_board)

        self.assertTrue(successful.cache_valid)
        self.assertFalse(failed.cache_valid)
        self.assertEqual(failed.rejection_reason, "search_execution_failed")
        self.assertIn("simulated tolerant search failure", failed.error)
        self.assertEqual(failed.exact_results, ())
        self.assertEqual(failed.search_results, ())
        self.assertEqual(failed.exact_search_call_count, 2)
        self.assertEqual(failed.tolerant_search_call_count, 2)
        recovered = self.process(board=failed_board)
        self.assertTrue(recovered.cache_valid)
        self.assertEqual(recovered.exact_search_call_count, 3)

    def test_invalid_consensus_does_not_return_previous_results(self):
        self.process()
        invalid = consensus(self.board.consensus_matrix)
        invalid = TemporalVotingResult(
            consensus_matrix=invalid.consensus_matrix,
            cells=(),
            consensus_readings=tuple(),
            accepted_observations=5,
            unresolved_cells=0,
            consensus_ready=True,
            consensus_matrix_changed=False,
            rejection_reason=None,
        )
        result = self.process(board=invalid)
        self.assertFalse(result.cache_valid)
        self.assertEqual(result.rejection_reason, "invalid_input")
        self.assertEqual(result.search_results, ())


if __name__ == "__main__":
    unittest.main()
