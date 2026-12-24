import unittest

from ar_wordsearch.letter_reader import Candidate, LetterReading
from ar_wordsearch.temporal import FrameQualityResult, QualityRejectionReason
from ar_wordsearch.temporal_voting import (
    TemporalLetterVoter,
    TemporalMatrixCommitConfig,
    TemporalMatrixCommitter,
    TemporalVotingConfig,
)
from ar_wordsearch.tolerant_search import validate_readings


SIZE = 8
PUZZLE = "puzzle-1"
GEOMETRY = "canonical-1"


def quality(*, eligible=True, tracking=True):
    reasons = ()
    if not eligible:
        reasons = (QualityRejectionReason.BLURRY,)
    return FrameQualityResult(
        tracking_valid=tracking,
        geometrically_stable=eligible,
        sharp=eligible,
        mean_corner_displacement_px=0.0,
        max_corner_displacement_px=0.0,
        normalized_mean_motion=0.0,
        normalized_max_motion=0.0,
        cumulative_mean_displacement_px=0.0,
        cumulative_max_displacement_px=0.0,
        cumulative_normalized_mean_motion=0.0,
        cumulative_normalized_max_motion=0.0,
        cell_pitch_px=10.0,
        blur_score=4000.0 if eligible else 0.0,
        consecutive_quality_confirmation_count=1 if eligible else 0,
        recognition_eligible=eligible,
        rejection_reasons=reasons,
    )


def reading(letter, candidates=None):
    if letter == "?":
        return LetterReading("?", 0.0, ())
    if candidates is None:
        candidates = ((letter, 0.9),)
    entries = tuple(Candidate(char, score) for char, score in candidates)
    return LetterReading(letter, entries[0].score, entries)


def matrix(letter="A"):
    return tuple(tuple(reading(letter) for _ in range(SIZE)) for _ in range(SIZE))


class TestTemporalLetterVoter(unittest.TestCase):
    def setUp(self):
        self.voter = TemporalLetterVoter()

    def observe(
        self,
        frame_id,
        readings=None,
        *,
        quality_result=None,
        puzzle_generation=PUZZLE,
        orientation_angle=0,
        orientation_resolved=True,
        canonical_geometry_id=GEOMETRY,
    ):
        return self.voter.observe(
            frame_id,
            matrix() if readings is None else readings,
            quality() if quality_result is None else quality_result,
            puzzle_generation=puzzle_generation,
            orientation_angle=orientation_angle,
            orientation_resolved=orientation_resolved,
            canonical_geometry_id=canonical_geometry_id,
        )

    def test_defaults_are_five_eligible_frames_and_sixty_percent(self):
        config = TemporalVotingConfig()
        self.assertEqual(config.window_size, 5)
        self.assertEqual(config.min_agreement, 0.60)

    def test_requires_full_window_then_publishes_unanimous_consensus(self):
        for frame_id in range(1, 5):
            result = self.observe(frame_id)
            self.assertFalse(result.consensus_ready)
            self.assertEqual(result.consensus_matrix, tuple("?" * SIZE for _ in range(SIZE)))
        result = self.observe(5)

        self.assertTrue(result.consensus_ready)
        self.assertEqual(result.consensus_matrix, tuple("A" * SIZE for _ in range(SIZE)))
        self.assertTrue(result.consensus_matrix_changed)
        self.assertEqual(result.accepted_observations, 5)
        self.assertEqual(result.unresolved_cells, 0)
        self.assertEqual(result.cells[0][0].agreement, 1.0)
        self.assertEqual(result.cells[0][0].vote_count, 5)

    def test_majority_and_temporary_misrecognition_correction(self):
        result = None
        for frame_id, letter in enumerate(("A", "B", "A", "A", "A"), 1):
            result = self.observe(frame_id, matrix(letter))
        self.assertEqual(result.consensus_matrix[0], "A" * SIZE)
        self.assertEqual(result.cells[0][0].votes, (("A", 4), ("B", 1)))
        self.assertEqual(result.cells[0][0].agreement, 0.8)

    def test_persistent_misrecognition_is_not_overruled_by_candidates(self):
        result = None
        for frame_id, letter in enumerate(("B", "B", "B", "A", "B"), 1):
            alternative = "A" if letter == "B" else "B"
            primary_score = 0.9 if letter == "B" else 0.99
            alternative_score = 0.89 if letter == "B" else 0.8
            readings = tuple(
                tuple(reading(letter, ((letter, primary_score), (alternative, alternative_score)))
                      for _ in range(SIZE))
                for _ in range(SIZE)
            )
            result = self.observe(frame_id, readings)
        self.assertEqual(result.consensus_matrix[0], "B" * SIZE)
        evidence = result.cells[0][0].candidates
        scores = {candidate.letter: candidate.mean_similarity for candidate in evidence}
        self.assertGreater(scores["A"], scores["B"])

    def test_ties_and_insufficient_agreement_remain_unknown(self):
        tied = None
        for frame_id, letter in enumerate(("A", "A", "B", "B", "?"), 1):
            tied = self.observe(frame_id, matrix(letter))
        self.assertEqual(tied.consensus_matrix[0], "?" * SIZE)
        self.assertEqual(tied.unresolved_cells, SIZE * SIZE)

        self.voter.reset()
        result = None
        for frame_id, letter in enumerate(("A", "B", "C", "D", "A"), 6):
            result = self.observe(frame_id, matrix(letter))
        self.assertEqual(result.consensus_matrix[0], "?" * SIZE)
        self.assertLess(result.cells[0][0].agreement, 0.60)

    def test_unknowns_do_not_reduce_the_agreement_denominator(self):
        result = None
        for frame_id, letter in enumerate(("A", "A", "?", "?", "?"), 1):
            result = self.observe(frame_id, matrix(letter))
        cell = result.cells[0][0]
        self.assertEqual(cell.vote_count, 2)
        self.assertEqual(cell.agreement, 0.4)
        self.assertEqual(result.consensus_matrix[0], "?" * SIZE)

    def test_missing_cells_are_unknown_and_do_not_reduce_agreement(self):
        observations = []
        for frame_id in range(5):
            rows = [list(row) for row in matrix("A")]
            if frame_id >= 2:
                rows[0][0] = None
            observations.append(tuple(tuple(row) for row in rows))
        result = None
        for frame_id, readings in enumerate(observations, 1):
            result = self.observe(frame_id, readings)
        self.assertEqual(result.cells[0][0].vote_count, 2)
        self.assertEqual(result.cells[0][0].agreement, 0.4)
        self.assertEqual(result.consensus_matrix[0][0], "?")

    def test_unstable_or_blurry_quality_is_rejected_without_counting(self):
        result = self.observe(1, quality_result=quality(eligible=False))
        self.assertEqual(result.accepted_observations, 0)
        self.assertFalse(result.consensus_ready)
        self.assertIn("frame_not_eligible", result.rejection_reason)

    def test_tracking_loss_clears_all_prior_votes(self):
        for frame_id in range(1, 4):
            self.observe(frame_id)
        result = self.observe(4, quality_result=quality(tracking=False, eligible=False))
        self.assertEqual(result.rejection_reason, "tracking_lost")
        self.assertEqual(result.accepted_observations, 0)
        self.assertFalse(result.consensus_ready)
        self.assertEqual(self.voter.accepted_observations, 0)

    def test_duplicate_and_out_of_order_frame_ids_are_rejected(self):
        self.observe(10)
        duplicate = self.observe(10, matrix("B"))
        older = self.observe(9, matrix("B"))
        self.assertEqual(duplicate.rejection_reason, "duplicate_or_out_of_order_frame")
        self.assertEqual(older.rejection_reason, "duplicate_or_out_of_order_frame")
        self.assertEqual(self.voter.accepted_observations, 1)

    def test_votes_are_independent_per_cell(self):
        result = None
        for frame_id in range(1, 6):
            rows = [list(row) for row in matrix("A")]
            rows[0][1] = reading("B" if frame_id <= 3 else "A")
            result = self.observe(frame_id, tuple(tuple(row) for row in rows))
        self.assertEqual(result.consensus_matrix[0][:2], "AB")
        self.assertEqual(result.cells[0][0].votes, (("A", 5),))
        self.assertEqual(result.cells[0][1].votes, (("A", 2), ("B", 3)))

    def test_sliding_window_updates_consensus_and_change_flag(self):
        result = None
        for frame_id in range(1, 6):
            result = self.observe(frame_id)
        self.assertTrue(result.consensus_matrix_changed)
        unchanged = self.observe(6)
        self.assertFalse(unchanged.consensus_matrix_changed)
        changed = None
        matrix_change_seen = False
        for frame_id in range(7, 11):
            changed = self.observe(frame_id, matrix("B"))
            matrix_change_seen = matrix_change_seen or changed.consensus_matrix_changed
        self.assertEqual(changed.accepted_observations, 5)
        self.assertEqual(changed.consensus_matrix[0], "B" * SIZE)
        self.assertTrue(matrix_change_seen)

    def test_top_three_candidate_evidence_is_aggregated_deterministically(self):
        readings = matrix("A")
        readings = tuple(
            tuple(reading("A", (("A", 0.9), ("B", 0.8), ("C", 0.7)))
                  for _ in range(SIZE))
            for _ in range(SIZE)
        )
        result = None
        for frame_id in range(1, 6):
            result = self.observe(frame_id, readings)
        evidence = result.cells[0][0].candidates
        self.assertEqual([item.letter for item in evidence], ["A", "B", "C"])
        self.assertEqual([item.observations for item in evidence], [5, 5, 5])
        self.assertEqual([item.top1_observations for item in evidence], [5, 0, 0])
        self.assertAlmostEqual(evidence[1].mean_similarity, 0.8)

    def test_consensus_readings_are_compatible_with_tolerant_search_validation(self):
        result = None
        for frame_id in range(1, 6):
            readings = tuple(
                tuple(reading("A", (("A", 0.9), ("B", 0.8))) for _ in range(SIZE))
                for _ in range(SIZE)
            )
            result = self.observe(frame_id, readings)
        validated, validated_matrix = validate_readings(result.consensus_readings)
        self.assertEqual(
            tuple("".join(row) for row in validated_matrix),
            result.consensus_matrix,
        )
        self.assertEqual(validated[0][0].candidates[0].letter, "A")


    def test_grid_size_orientation_generation_and_geometry_changes_isolate_windows(self):
        self.observe(1)
        larger_grid = tuple(tuple(reading("A") for _ in range(9)) for _ in range(9))
        mismatch = self.observe(2, larger_grid)
        self.assertEqual(mismatch.rejection_reason, "voting_context_changed")
        self.assertEqual(mismatch.accepted_observations, 0)
        self.assertEqual(self.observe(3, larger_grid).accepted_observations, 1)

        mismatch = self.observe(4, larger_grid, orientation_angle=90)
        self.assertEqual(mismatch.rejection_reason, "voting_context_changed")
        self.assertEqual(self.observe(5, larger_grid, orientation_angle=90).accepted_observations, 1)
        mismatch = self.observe(
            6, larger_grid, orientation_angle=90, puzzle_generation="puzzle-2",
        )
        self.assertEqual(mismatch.rejection_reason, "voting_context_changed")
        self.assertEqual(
            self.observe(7, larger_grid, orientation_angle=90, puzzle_generation="puzzle-2")
            .accepted_observations,
            1,
        )
        mismatch = self.observe(
            8, larger_grid, orientation_angle=90, puzzle_generation="puzzle-2",
            canonical_geometry_id="canonical-2",
        )
        self.assertEqual(mismatch.rejection_reason, "voting_context_changed")

    def test_unresolved_orientation_clears_votes_and_is_rejected(self):
        self.observe(1)
        result = self.observe(2, orientation_resolved=False)
        self.assertEqual(result.rejection_reason, "orientation_unresolved")
        self.assertEqual(result.accepted_observations, 0)

    def test_manual_reset_prevents_votes_leaking_between_puzzles(self):
        for frame_id in range(1, 4):
            self.observe(frame_id)
        self.voter.reset(reason="puzzle_replaced")
        self.assertEqual(self.voter.last_reset_reason, "puzzle_replaced")
        result = self.observe(4, matrix("B"), puzzle_generation="puzzle-2")
        self.assertEqual(result.accepted_observations, 1)
        self.assertFalse(result.consensus_ready)
        self.assertEqual(result.consensus_matrix[0], "?" * SIZE)

    def test_consensus_change_flag_is_false_on_rejected_observation(self):
        for frame_id in range(1, 6):
            result = self.observe(frame_id)
        rejected = self.observe(6, quality_result=quality(eligible=False))
        self.assertTrue(result.consensus_matrix_changed)
        self.assertFalse(rejected.consensus_matrix_changed)

    def test_input_readings_are_not_modified(self):
        source = matrix("A")
        original = tuple(tuple(cell for cell in row) for row in source)
        self.observe(1, source)
        self.assertEqual(source, original)

    def test_supported_grid_dimensions_include_10_12_and_16(self):
        for size in (10, 12, 16):
            voter = TemporalLetterVoter()
            readings = tuple(tuple(reading("Z") for _ in range(size)) for _ in range(size))
            result = voter.observe(
                1, readings, quality(), puzzle_generation="bench",
                orientation_angle=0, orientation_resolved=True,
                canonical_geometry_id="geometry",
            )
            self.assertEqual(result.accepted_observations, 1)
            self.assertFalse(result.consensus_ready)

    def test_invalid_configuration_and_grid_are_rejected(self):
        with self.assertRaises(ValueError):
            TemporalVotingConfig(window_size=0)
        with self.assertRaises(ValueError):
            TemporalVotingConfig(min_agreement=0)
        readings = tuple(tuple(reading("A") for _ in range(7)) for _ in range(7))
        result = self.observe(1, readings)
        self.assertEqual(result.rejection_reason, "unsupported_grid_size")
        self.assertEqual(result.accepted_observations, 0)


class TestTemporalMatrixCommitter(unittest.TestCase):
    def setUp(self):
        self.committer = TemporalMatrixCommitter()

    def ready_consensus(self, letter="A", *, start=1):
        voter = TemporalLetterVoter()
        result = None
        for frame_id in range(start, start + 5):
            result = voter.observe(
                frame_id,
                matrix(letter),
                quality(),
                puzzle_generation=PUZZLE,
                orientation_angle=0,
                orientation_resolved=True,
                canonical_geometry_id=GEOMETRY,
            )
        return result

    def observe(self, frame_id, consensus, raw_letter):
        return self.committer.observe(
            consensus,
            matrix(raw_letter),
            frame_id=frame_id,
            context=(PUZZLE, GEOMETRY),
        )

    def test_initial_consensus_is_committed_and_coverage_is_not_accuracy(self):
        consensus = self.ready_consensus("A")
        result = self.observe(5, consensus, "A")

        self.assertEqual(result.consensus_matrix, tuple("A" * SIZE for _ in range(SIZE)))
        self.assertEqual(result.committed_matrix, result.consensus_matrix)
        self.assertTrue(result.initialized)
        self.assertTrue(result.committed_matrix_changed)
        self.assertEqual(result.consensus_coverage, 1.0)
        self.assertEqual(result.raw_recognition_coverage, 1.0)
        self.assertEqual(result.committed_coverage, 1.0)
        self.assertTrue(result.cache_input.consensus_matrix_changed)

    def test_unknown_and_low_margin_reads_do_not_degrade_committed_letters(self):
        consensus = self.ready_consensus("A")
        self.observe(5, consensus, "A")
        unknown = self.observe(6, consensus, "?")
        low_margin = tuple(
            tuple(reading("B", (("B", 0.90), ("A", 0.89))) for _ in range(SIZE))
            for _ in range(SIZE)
        )
        weak = self.committer.observe(
            consensus, low_margin, frame_id=7, context=(PUZZLE, GEOMETRY),
        )

        self.assertEqual(unknown.committed_matrix[0], "A" * SIZE)
        self.assertEqual(weak.committed_matrix[0], "A" * SIZE)
        self.assertEqual(weak.pending_correction_cells, 0)
        self.assertEqual(weak.raw_recognition_coverage, 1.0)

    def test_reliable_correction_requires_sustained_independent_frames(self):
        consensus_a = self.ready_consensus("A")
        consensus_b = self.ready_consensus("B", start=6)
        self.observe(5, consensus_a, "A")
        one = self.observe(6, consensus_b, "B")
        two = self.observe(7, consensus_b, "B")
        three = self.observe(8, consensus_b, "B")

        self.assertEqual(one.committed_matrix[0], "A" * SIZE)
        self.assertEqual(two.committed_matrix[0], "A" * SIZE)
        self.assertEqual(three.committed_matrix[0], "B" * SIZE)
        self.assertTrue(three.committed_matrix_changed)
        self.assertEqual(three.changed_cell_count, SIZE * SIZE)
        self.assertEqual(three.cache_input.consensus_matrix[0], "B" * SIZE)
        evidence = three.cache_input.cells[0][0].candidates
        self.assertTrue(evidence)
        self.assertEqual(evidence[0].letter, "B")

    def test_strong_close_read_can_correct_after_unanimous_votes(self):
        voter = TemporalLetterVoter()
        committer = TemporalMatrixCommitter(
            TemporalMatrixCommitConfig(unanimous_min_letter_margin=.02)
        )
        original = matrix("G")
        corrected = ((reading("C", (("C", .92), ("G", .89))), *original[0][1:]), *original[1:])
        for frame_id in range(1, 13):
            readings = original if frame_id <= 5 else corrected
            consensus = voter.observe(frame_id, readings, quality(), puzzle_generation=PUZZLE,
                                      orientation_angle=0, orientation_resolved=True,
                                      canonical_geometry_id=GEOMETRY)
            result = committer.observe(consensus, readings, frame_id=frame_id,
                                       context=(PUZZLE, GEOMETRY))
            if 5 <= frame_id <= 11:
                self.assertEqual(result.committed_matrix[0][0], "G")
        self.assertEqual(result.committed_matrix[0][0], "C")
        self.assertEqual(result.changed_cell_count, 1)

    def test_unknown_interrupts_a_correction_confirmation_run(self):
        consensus = self.ready_consensus("A")
        self.observe(5, consensus, "A")
        one = self.observe(6, consensus, "B")
        interrupted = self.observe(7, consensus, "?")
        restarted = self.observe(8, consensus, "B")
        self.observe(9, consensus, "B")
        confirmed = self.observe(10, consensus, "B")

        self.assertEqual(one.pending_correction_cells, SIZE * SIZE)
        self.assertEqual(interrupted.pending_correction_cells, 0)
        self.assertEqual(restarted.committed_matrix[0], "A" * SIZE)
        self.assertEqual(confirmed.committed_matrix[0], "B" * SIZE)

    def test_duplicate_frame_does_not_count_as_independent_evidence(self):
        consensus = self.ready_consensus("A")
        self.observe(5, consensus, "A")
        first = self.observe(6, consensus, "B")
        duplicate = self.committer.observe(
            consensus, matrix("B"), frame_id=6, context=(PUZZLE, GEOMETRY),
        )

        self.assertEqual(first.pending_correction_cells, SIZE * SIZE)
        self.assertEqual(
            duplicate.rejection_reason, "duplicate_or_out_of_order_frame",
        )
        self.assertEqual(duplicate.pending_correction_cells, SIZE * SIZE)
        self.assertEqual(duplicate.committed_matrix[0], "A" * SIZE)

    def test_context_reset_clears_all_committed_evidence(self):
        consensus = self.ready_consensus("A")
        self.observe(5, consensus, "A")
        self.committer.reset()
        result = self.committer.observe(
            consensus, matrix("B"), frame_id=6, context=("replacement", GEOMETRY),
        )

        self.assertTrue(result.initialized)
        self.assertEqual(result.committed_matrix[0], "A" * SIZE)
        self.assertEqual(self.committer.committed_matrix, result.committed_matrix)

    def test_configuration_rejects_invalid_hysteresis_values(self):
        for kwargs in (
            {"correction_confirmations": 0},
            {"min_letter_confidence": -0.1},
            {"min_letter_margin": 1.1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TemporalMatrixCommitConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
