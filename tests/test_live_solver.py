import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from ar_wordsearch.letter_reader import Candidate, LetterReading
from ar_wordsearch.live_solver import LiveSolver, LiveSolverConfig
from ar_wordsearch.puzzle_replacement import (
    PuzzleReplacementResult,
    ReplacementStatus,
)
from ar_wordsearch.state_machine import SolverState
from ar_wordsearch.temporal import (
    QualityRejectionReason,
    TemporalConfig,
)
from ar_wordsearch.perspective import transform_points


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "example_1.png"
WORDS = ROOT / "words.txt"


def solver_config(**overrides):
    values = {
        "detection_interval_frames": 6,
        "sharpness_threshold": 0.0,
        "temporal_config": TemporalConfig(sharpness_threshold=0.0),
        "track_recognition_interval_frames": 12,
        "replacement_check_interval_frames": 30,
    }
    values.update(overrides)
    if "sharpness_threshold" in overrides and "temporal_config" not in overrides:
        values["temporal_config"] = TemporalConfig(
            sharpness_threshold=overrides["sharpness_threshold"],
        )
    return LiveSolverConfig(**values)


def new_solver(**config):
    return LiveSolver(WORDS, config=solver_config(**config))


def replacement_result(status, *, confirmed=False, confirmations=1):
    return PuzzleReplacementResult(
        reference_available=True,
        observation_valid=True,
        status=status,
        changed_cell_count=20,
        changed_cell_fraction=0.25,
        comparable_cell_count=80,
        comparable_cell_fraction=1.0,
        changed_cells_by_quadrant=(5, 5, 5, 5),
        comparable_cells_by_quadrant=(20, 20, 20, 20),
        changed_quadrants=4,
        consecutive_replacement_confirmations=confirmations,
        replacement_confirmed=confirmed,
        rejection_reason=None,
        reset_reason=None,
        processing_time_ms=0.0,
    )


class TestLiveSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = cv2.imread(str(EXAMPLE), cv2.IMREAD_COLOR)
        cls.second_frame = cv2.imread(
            str(ROOT / "examples" / "example_2.jpg"), cv2.IMREAD_COLOR,
        )
        if cls.frame is None:
            raise RuntimeError(f"Cannot load test example: {EXAMPLE}")
        if cls.second_frame is None:
            raise RuntimeError("Cannot load second example puzzle")

    def advance_to_track(self, solver, frame=None, *, limit=24):
        image = self.frame if frame is None else frame
        results = []
        for frame_id in range(limit):
            result = solver.process_frame(
                image, frame_id=frame_id, timestamp=frame_id / 30,
            )
            results.append(result)
            if result.state is SolverState.TRACK:
                return results
        self.fail(f"Solver did not reach TRACK; last result: {results[-1]}")

    def test_example_board_reaches_track_and_exposes_canonical_geometry(self):
        solver = new_solver()
        results = self.advance_to_track(solver)
        result = results[-1]

        self.assertEqual(result.state, SolverState.TRACK)
        self.assertTrue(result.orientation_resolved)
        self.assertTrue(result.results_trusted)
        self.assertTrue(result.tracking_valid)
        self.assertEqual(result.puzzle_generation, solver.puzzle_generation)
        self.assertGreater(result.result_revision, 0)
        self.assertEqual(result.canonical_rows, len(result.recognized_matrix))
        self.assertEqual(result.canonical_cols, len(result.recognized_matrix[0]))
        self.assertEqual(
            result.canonical_board_width_px,
            result.canonical_cols * result.canonical_cell_size_px,
        )
        self.assertEqual(
            result.canonical_board_height_px,
            result.canonical_rows * result.canonical_cell_size_px,
        )
        self.assertEqual(solver.metrics_snapshot()["orientation_resolution_calls"], 1)
        self.assertEqual(solver.metrics_snapshot()["orientation_trial_searches"], 4)
        self.assertEqual(solver.metrics_snapshot()["consensus_exact_searches"], 1)
        self.assertEqual(solver.metrics_snapshot()["tolerant_search_calls"], 1)
        self.assertEqual(
            solver.replacement_detector._trusted_letter_matrix,
            result.recognized_matrix,
        )
        self.assertIsNotNone(result.frame_to_board_homography)
        self.assertIsNotNone(result.board_to_frame_homography)
        identity = (
            result.frame_to_board_homography
            @ result.board_to_frame_homography
        )
        np.testing.assert_allclose(identity / identity[2, 2], np.eye(3), atol=1e-5)
        centers = np.array([
            (
                col * result.canonical_cell_size_px
                + (result.canonical_cell_size_px - 1) / 2,
                row * result.canonical_cell_size_px
                + (result.canonical_cell_size_px - 1) / 2,
            )
            for row in range(result.canonical_rows)
            for col in range(result.canonical_cols)
        ])
        projected = transform_points(centers, result.board_to_frame_homography)
        returned = transform_points(projected, result.frame_to_board_homography)
        np.testing.assert_allclose(returned, centers, atol=1e-5)
        self.assertEqual(result.recognized_matrix, result.cache_result.consensus_matrix)
        for path in result.canonical_paths:
            for row, col in path.cells:
                self.assertGreaterEqual(row, 0)
                self.assertGreaterEqual(col, 0)
                self.assertLess(row, len(result.recognized_matrix))
                self.assertLess(col, len(result.recognized_matrix[0]))

    def test_rotated_tracking_publishes_geometry_without_building_cells(self):
        frame = np.rot90(self.frame).copy()
        solver = new_solver(detection_interval_frames=100)
        initial = self.advance_to_track(solver, frame)[-1]
        self.assertEqual(initial.orientation_angle, 90)

        with patch("ar_wordsearch.live_solver.build_cell_map") as build:
            tracked = solver.process_frame(frame)
            build.assert_not_called()

        # Compare direct projection against the actual rotated T3 cell map.
        _, _, board = solver._current_cell_maps(frame)
        self.assertTrue(tracked.results_trusted)
        self.assertEqual(tracked.result_revision, initial.result_revision)
        self.assertEqual((tracked.canonical_rows, tracked.canonical_cols), (board.rows, board.cols))
        np.testing.assert_allclose(tracked.frame_to_board_homography, board.homography)
        np.testing.assert_allclose(tracked.board_to_frame_homography, board.inverse_homography)

    def test_frame_result_distinguishes_raw_consensus_and_committed_matrices(self):
        solver = new_solver()
        result = self.advance_to_track(solver)[-1]

        self.assertIsNotNone(result.raw_letter_readings)
        self.assertIsNotNone(result.raw_letter_matrix)
        self.assertEqual(result.consensus_matrix, result.voting_result.consensus_matrix)
        self.assertEqual(result.committed_matrix, result.cache_result.consensus_matrix)
        self.assertEqual(result.recognized_matrix, result.committed_matrix)
        self.assertEqual(result.metrics["consensus_coverage"], 1.0)
        self.assertEqual(result.metrics["committed_coverage"], 1.0)

    def test_second_example_board_reaches_track(self):
        solver = new_solver(detection_interval_frames=100)
        results = self.advance_to_track(solver, self.second_frame)

        self.assertEqual(results[-1].state, SolverState.TRACK)
        self.assertTrue(results[-1].results_trusted)
        self.assertEqual(solver.metrics_snapshot()["orientation_resolution_calls"], 1)
        self.assertEqual(solver.metrics_snapshot()["consensus_exact_searches"], 1)

    def test_stable_tracking_uses_scheduled_detection_and_safe_reanchoring(self):
        solver = new_solver()
        results = self.advance_to_track(solver, limit=30)
        while len(results) < 30:
            frame_id = len(results)
            results.append(solver.process_frame(
                self.frame, frame_id=frame_id, timestamp=frame_id / 30,
            ))

        tracked = [item for item in results if item.state is SolverState.TRACK]
        self.assertTrue(tracked)
        detection_ratio = sum(item.detection_attempted for item in tracked) / len(tracked)
        self.assertLessEqual(detection_ratio, 0.20)
        self.assertTrue(any(item.reanchor_accepted for item in tracked))
        self.assertEqual(solver.metrics_snapshot()["consensus_exact_searches"], 1)
        self.assertEqual(solver.puzzle_generation, 1)
        self.assertEqual(solver.voter.accepted_observations, 5)
        self.assertIsNotNone(tracked[-1].metrics["physical_corner_motion_mean_px"])

    def test_blurry_frames_never_trigger_orientation_or_recognition(self):
        solver = new_solver(
            sharpness_threshold=1e12,
            temporal_config=TemporalConfig(sharpness_threshold=1e12),
        )
        results = []
        for frame_id in range(12):
            results.append(solver.process_frame(
                self.frame, frame_id=frame_id, timestamp=frame_id / 30,
            ))

        self.assertTrue(any(item.state is SolverState.READ for item in results))
        self.assertTrue(all(not item.orientation_resolved for item in results))
        self.assertEqual(solver.metrics_snapshot()["orientation_resolution_calls"], 0)
        self.assertEqual(solver.metrics_snapshot()["recognition_calls"], 0)
        self.assertTrue(any(
            item.quality_result is not None
            and not item.quality_result.sharp
            and item.quality_result.blur_score is not None
            for item in results
        ))

    def test_unresolved_orientation_is_not_retried_each_frame(self):
        solver = new_solver()
        unresolved = SimpleNamespace(
            resolved=False, reason="exact_word_count_tie", trials=(),
        )
        with patch(
            "ar_wordsearch.live_solver.detect_orientation",
            return_value=unresolved,
        ) as orientation:
            for frame_id in range(12):
                result = solver.process_frame(
                    self.frame, frame_id=frame_id, timestamp=frame_id / 30,
                )

        self.assertEqual(orientation.call_count, 1)
        self.assertEqual(solver.metrics_snapshot()["orientation_resolution_calls"], 1)
        self.assertFalse(result.orientation_resolved)

    def test_orientation_retries_after_cooldown_and_quality_recovery(self):
        solver = new_solver(detection_interval_frames=100)
        tie = SimpleNamespace(resolved=False, reason="exact_word_count_tie", trials=())
        with patch("ar_wordsearch.live_solver.detect_orientation",
                   side_effect=[tie, ValueError("temporary failure")]) as detect:
            for _ in range(12):
                result = solver.process_frame(self.frame)
                if detect.called:
                    break
            self.assertEqual(detect.call_count, 1)
            for _ in range(11):
                solver.process_frame(self.frame)
            self.assertEqual(detect.call_count, 1)
            poor = replace(result.quality_result, sharp=False, recognition_eligible=False)
            with patch.object(solver.quality_gate, "evaluate", return_value=poor):
                solver.process_frame(self.frame)
            self.assertEqual(detect.call_count, 1)
            solver.process_frame(self.frame)
            self.assertEqual(detect.call_count, 2)
        for _ in range(11):
            self.assertFalse(solver.process_frame(self.frame).orientation_resolved)
        self.assertTrue(solver.process_frame(self.frame).orientation_resolved)
        for _ in range(6):
            result = solver.process_frame(self.frame)
        self.assertTrue(result.results_trusted)
        self.assertEqual(result.metrics["orientation_resolution_calls"], 3)

    def test_lost_timeout_excludes_gap_before_failure(self):
        solver = new_solver(detection_interval_frames=100)
        self.advance_to_track(solver)
        blank = np.zeros_like(self.frame)
        for timestamp in (10.0, 11.999):
            result = solver.process_frame(blank, timestamp=timestamp)
            self.assertEqual(result.state, SolverState.LOST)
        self.assertEqual(solver.process_frame(blank, timestamp=12.0).state,
                         SolverState.SEARCH)

    def test_dropped_lock_and_warp_failure_clear_successful_tracking_result(self):
        solver = new_solver(detection_interval_frames=1)
        locked = solver.process_frame(self.frame)
        self.assertTrue(locked.tracking_result.valid)
        with patch("ar_wordsearch.live_solver.detect_grid", return_value=None):
            dropped = solver.process_frame(self.frame)
        self.assertFalse(dropped.tracking_valid)
        self.assertIsNone(dropped.tracking_result)

        solver = new_solver(detection_interval_frames=100)
        self.advance_to_track(solver)
        with patch.object(solver, "_current_cell_maps", side_effect=ValueError("warp")):
            lost = solver.process_frame(self.frame)
        self.assertFalse(lost.tracking_valid)
        self.assertIsNone(lost.tracking_result)

    def test_tracking_loss_withholds_stale_results_and_reacquires(self):
        solver = new_solver(detection_interval_frames=2)
        results = self.advance_to_track(solver, limit=24)
        frame_id = len(results)
        blank = np.zeros_like(self.frame)
        lost = solver.process_frame(blank, frame_id=frame_id, timestamp=frame_id / 30)

        self.assertEqual(lost.state, SolverState.LOST)
        self.assertFalse(lost.tracking_result.valid)
        self.assertIsNotNone(lost.tracking_result.failure_reason)
        self.assertIsNone(lost.tracking_result.board_corners_xy)
        self.assertGreater(lost.result_revision, results[-1].result_revision)
        self.assertFalse(lost.tracking_valid)
        self.assertIsNone(lost.canonical_rows)
        self.assertIsNone(lost.frame_to_board_homography)
        self.assertFalse(lost.results_trusted)
        self.assertIsNone(lost.cache_result)
        self.assertEqual(lost.canonical_paths, ())
        self.assertIsNone(lost.recognized_matrix)
        self.assertEqual(solver.metrics_snapshot()["tracking_failures"], 1)

        reacquired = None
        for offset in range(1, 8):
            current_id = frame_id + offset
            reacquired = solver.process_frame(
                self.frame, frame_id=current_id, timestamp=current_id / 30,
            )
            if solver.metrics_snapshot()["reacquisition_count"]:
                break
        self.assertEqual(solver.metrics_snapshot()["reacquisition_count"], 1)
        self.assertGreater(reacquired.result_revision, lost.result_revision)
        self.assertFalse(reacquired.results_trusted)
        self.assertFalse(reacquired.results_trusted)
        self.assertIsNone(reacquired.cache_result)
        self.assertGreaterEqual(reacquired.metrics["reacquisition_latencies_ms"][0], 0)

    def test_dimension_change_counts_reacquisition_at_first_valid_candidate(self):
        solver = new_solver(detection_interval_frames=1)
        first = self.advance_to_track(solver)[-1]
        detection = solver._run_detection(self.second_frame)
        self.assertNotEqual(detection.grid.rows, first.canonical_rows)
        # Simulate a new-size scheduled detection while the old LK track holds.
        with patch.object(solver, "_run_detection", return_value=detection):
            changed = solver.process_frame(self.frame, timestamp=1.0)
        self.assertEqual(changed.state, SolverState.LOCK)
        self.assertFalse(changed.tracking_valid)
        self.assertIsNone(changed.tracking_result)
        self.assertEqual(changed.metrics["reacquisition_count"], 0)
        self.assertEqual(changed.puzzle_generation, first.puzzle_generation + 1)
        for timestamp in (1.25, 1.5, 1.75):
            result = solver.process_frame(self.second_frame, timestamp=timestamp)
            self.assertTrue(result.tracking_valid)
            self.assertEqual(result.metrics["reacquisition_count"], 1)
            self.assertEqual(result.metrics["reacquisition_latencies_ms"], (250.0,))
            self.assertEqual(result.puzzle_generation, changed.puzzle_generation)

    def test_failed_scheduled_detection_keeps_usable_tracking_and_results(self):
        solver = new_solver(
            detection_interval_frames=1,
            track_recognition_interval_frames=100,
        )
        self.advance_to_track(solver)
        frame_id = solver._last_frame_id + 1
        with patch("ar_wordsearch.live_solver.detect_grid", return_value=None):
            result = solver.process_frame(
                self.frame, frame_id=frame_id, timestamp=(frame_id + 1) / 30,
            )

        self.assertTrue(result.detection_attempted)
        self.assertFalse(result.detection_succeeded)
        self.assertEqual(result.state, SolverState.TRACK)
        self.assertTrue(solver.tracker.tracking_valid)
        self.assertTrue(result.results_trusted)
        self.assertEqual(solver.metrics_snapshot()["consensus_exact_searches"], 1)

    def test_reset_clears_geometry_votes_and_cached_results(self):
        solver = new_solver()
        initial = self.advance_to_track(solver)[-1]
        generation = solver.puzzle_generation
        solver.reset()

        self.assertEqual(solver.state, SolverState.SEARCH)
        self.assertEqual(solver.puzzle_generation, generation + 1)
        self.assertFalse(solver.tracker.tracking_valid)
        self.assertEqual(solver.voter.accepted_observations, 0)
        self.assertIsNone(solver._last_cache_result)
        frame_id = solver._last_frame_id + 1
        result = solver.process_frame(
            self.frame, frame_id=frame_id, timestamp=(frame_id + 1) / 30,
        )
        self.assertTrue(result.detection_attempted)
        self.assertGreater(result.result_revision, initial.result_revision)

    def test_normal_motion_reuses_cache_and_does_not_change_generation(self):
        solver = new_solver(
            detection_interval_frames=100,
            track_recognition_interval_frames=100,
        )
        initial = self.advance_to_track(solver)[-1]
        exact_calls = solver.metrics_snapshot()["consensus_exact_searches"]
        generation = solver.puzzle_generation
        transform = np.float32([[1, 0, 1], [0, 1, 0]])
        moved = cv2.warpAffine(
            self.frame, transform, (self.frame.shape[1], self.frame.shape[0]),
        )
        frame_id = solver._last_frame_id + 1
        result = solver.process_frame(
            moved, frame_id=frame_id, timestamp=(frame_id + 1) / 30,
        )

        self.assertEqual(result.state, SolverState.TRACK)
        self.assertTrue(result.results_trusted)
        self.assertEqual(result.result_revision, initial.result_revision)
        self.assertFalse(np.allclose(
            result.frame_to_board_homography,
            initial.frame_to_board_homography,
        ))
        self.assertEqual(solver.metrics_snapshot()["consensus_exact_searches"], exact_calls)
        self.assertEqual(solver.puzzle_generation, generation)

    def sideways_sheet(self, solver):
        corners = solver._run_detection(self.frame).corners_xy
        target = np.float32([[387, 623], [350, 99], [870, 69], [903, 576]])
        frame = cv2.warpPerspective(self.frame, cv2.getPerspectiveTransform(corners, target),
                                    (1280, 720), borderValue=(58, 75, 60))
        return np.uint8(frame * .65 + 14)

    def test_fast_pan_rotation_and_motion_blur_keep_paths_on_current_cells(self):
        solver = new_solver(detection_interval_frames=1, track_recognition_interval_frames=1,
                            replacement_check_interval_frames=1, sharpness_threshold=100)
        frame = self.sideways_sheet(solver)
        first = self.advance_to_track(solver, frame)[-1]
        self.assertEqual(len(first.canonical_paths), 8)
        # A periodic letter grid can fool LK by a whole cell. Check the
        # projected location, including a frame with no visible grid outline.
        for dx, angle, blur, missed in ((90, 0, 1, False), (-60, 8, 1, False),
                                        (10, 3, 13, True), (95, 0, 17, False),
                                        (0, 0, 1, False)):
            motion = cv2.getRotationMatrix2D((625, 350), angle, 1.)
            motion[0, 2] += dx
            moved = cv2.warpAffine(frame, motion, (1280, 720), borderValue=(58, 75, 60))
            moved = cv2.blur(moved, (blur, 1))
            if missed:
                with patch("ar_wordsearch.live_solver.detect_grid", return_value=None):
                    result = solver.process_frame(moved)
            else:
                result = solver.process_frame(moved)
            self.assertTrue(result.results_trusted, result.message)
            self.assertEqual(result.canonical_paths, first.canonical_paths)
            self.assertEqual(result.occlusion_status, "clear")
            expected = cv2.transform(first.board_corners_xy[None], motion)[0]
            error = np.linalg.norm(result.board_corners_xy - expected, axis=1)
            self.assertLess(float(error.max()), 5.)

    def test_fast_reversal_recovers_from_a_smeared_frame_without_losing_the_solution(self):
        solver = new_solver(detection_interval_frames=1, track_detection_interval_frames=4,
                            track_recognition_interval_frames=4, replacement_check_interval_frames=4,
                            sharpness_threshold=100)
        frame = self.sideways_sheet(solver)
        first = self.advance_to_track(solver, frame)[-1]
        for dx, angle, blur in ((90, 0, 1), (-80, 0, 39), (0, 0, 1),
                                (95, 15, 19), (-50, -10, 17), (0, 0, 1)):
            motion = cv2.getRotationMatrix2D((625, 350), angle, 1.)
            motion[0, 2] += dx
            moved = cv2.warpAffine(frame, motion, (1280, 720), borderValue=(58, 75, 60))
            result = solver.process_frame(cv2.blur(moved, (blur, 1)))
            self.assertTrue(result.results_trusted, result.message)
            self.assertEqual(result.canonical_paths, first.canonical_paths)
            self.assertEqual(result.occlusion_status, "clear")
            expected = cv2.transform(first.board_corners_xy[None], motion)[0]
            self.assertLess(float(np.linalg.norm(result.board_corners_xy - expected, axis=1).max()), 5.)

    def test_quality_rejection_keeps_cached_results_and_revision(self):
        solver = new_solver(
            detection_interval_frames=100,
            track_recognition_interval_frames=100,
        )
        initial = self.advance_to_track(solver)[-1]
        rejected_quality = replace(
            initial.quality_result,
            recognition_eligible=False,
            sharp=False,
            rejection_reasons=(QualityRejectionReason.BLURRY,),
        )
        frame_id = initial.frame_id + 1
        with patch.object(
            solver.quality_gate, "evaluate", return_value=rejected_quality,
        ):
            result = solver.process_frame(
                self.frame, frame_id=frame_id, timestamp=frame_id / 30,
            )

        self.assertEqual(result.status, "quality_rejected")
        self.assertTrue(result.tracking_valid)
        self.assertTrue(result.results_trusted)
        self.assertIsNotNone(result.cache_result)
        self.assertEqual(result.canonical_paths, initial.canonical_paths)
        self.assertEqual(result.result_revision, initial.result_revision)

    def test_minimal_t5_consumer_uses_only_public_frame_result_fields(self):
        solver = new_solver()
        result = self.advance_to_track(solver)[-1]

        def consume(frame_result):
            if not frame_result.tracking_valid or not frame_result.results_trusted:
                return None
            geometry = (
                frame_result.canonical_rows,
                frame_result.canonical_cols,
                frame_result.canonical_cell_size_px,
                frame_result.board_to_frame_homography,
            )
            if any(value is None for value in geometry):
                return None
            found = tuple(
                item.word for item in frame_result.search_results
                if item.status == "exact"
            )
            uncertain = tuple(
                item.word for item in frame_result.search_results
                if item.status == "uncertain"
            )
            centers = np.array([
                (
                    col * frame_result.canonical_cell_size_px
                    + (frame_result.canonical_cell_size_px - 1) / 2,
                    row * frame_result.canonical_cell_size_px
                    + (frame_result.canonical_cell_size_px - 1) / 2,
                )
                for path in frame_result.canonical_paths
                for row, col in path.cells
            ])
            return {
                "revision": frame_result.result_revision,
                "found": found,
                "uncertain": uncertain,
                "projected_centers_xy": transform_points(
                    centers, frame_result.board_to_frame_homography,
                ),
            }

        overlay = consume(result)

        self.assertIsNotNone(overlay)
        self.assertEqual(overlay["revision"], result.result_revision)
        self.assertEqual(
            overlay["found"],
            tuple(item.word for item in result.search_results
                  if item.status == "exact"),
        )
        self.assertGreater(len(overlay["projected_centers_xy"]), 0)

    def test_changed_consensus_matrix_runs_new_search(self):
        solver = new_solver(
            detection_interval_frames=100,
            track_recognition_interval_frames=1,
        )
        initial = self.advance_to_track(solver)[-1]
        original = solver._last_cache_result.consensus_matrix
        changed = tuple("A" * len(original[0]) for _ in original)
        self.assertNotEqual(changed, original)
        changed_readings = tuple(
            tuple(
                LetterReading("A", 0.99, (Candidate("A", 0.99),))
                for _ in row
            )
            for row in changed
        )
        solver.reader.read_grid = Mock(return_value=changed_readings)
        start = solver._last_frame_id + 1
        result = None
        for frame_id in range(start, start + 5):
            result = solver.process_frame(
                self.frame, frame_id=frame_id, timestamp=(frame_id + 1) / 30,
            )

        self.assertIsNotNone(result)
        self.assertGreater(result.result_revision, initial.result_revision)
        self.assertEqual(solver.metrics_snapshot()["consensus_exact_searches"], 2)
        self.assertEqual(solver.metrics_snapshot()["cache_misses"], 2)
        self.assertEqual(solver._last_cache_result.consensus_matrix, changed)

    def test_rejected_reading_with_full_window_skips_commit_and_keeps_cadence(self):
        solver = new_solver(detection_interval_frames=100,
                            track_recognition_interval_frames=2)
        first = self.advance_to_track(solver)[-1]
        bad = LetterReading("A", 1.1, (Candidate("A", 1.1),))
        invalid = tuple(tuple(bad for _ in row) for row in first.recognized_matrix)
        with patch.object(solver.reader, "read_grid", return_value=invalid) as reader:
            with patch.object(solver.matrix_committer, "observe",
                              wraps=solver.matrix_committer.observe) as commit:
                for _ in range(7):
                    result = solver.process_frame(self.frame)
                self.assertEqual(reader.call_count, 3)
                self.assertTrue(result.voting_result.consensus_ready)
                self.assertEqual(result.voting_result.rejection_reason, "invalid_confidence")
                commit.assert_not_called()
        self.assertIs(result.cache_result, first.cache_result)
        self.assertEqual(result.result_revision, first.result_revision)
        self.assertEqual(result.committed_matrix, first.committed_matrix)
        self.assertTrue(result.results_trusted)
        self.assertEqual(solver.process_frame(self.frame).metrics["cache_hits"], 1)

    def test_stable_committed_matrix_reuses_search_cache(self):
        solver = new_solver(
            detection_interval_frames=100,
            track_recognition_interval_frames=1,
        )
        self.advance_to_track(solver)
        exact_calls = solver.metrics_snapshot()["consensus_exact_searches"]
        start = solver._last_frame_id + 1
        for frame_id in range(start, start + 8):
            solver.process_frame(
                self.frame, frame_id=frame_id, timestamp=(frame_id + 1) / 30,
            )

        metrics = solver.metrics_snapshot()
        self.assertEqual(metrics["consensus_exact_searches"], exact_calls)
        self.assertGreater(metrics["cache_hits"], 0)
        self.assertEqual(metrics["committed_matrix_changes"], 1)

    def shifted_cell_maps(self, solver):
        # Isolate a same-geometry swap from optical flow, keeping the real reader.
        grid, raw, board = solver._current_cell_maps(self.frame)
        shifted = np.roll(board.warped_grid, board.cell_size, axis=1)
        return grid, raw, replace(board, warped_grid=shifted)

    def test_unreliable_cells_cannot_trigger_replacement_or_change_committed_letters(self):
        solver = new_solver(detection_interval_frames=100, track_recognition_interval_frames=1,
                            replacement_check_interval_frames=1)
        first = self.advance_to_track(solver)[-1]
        weak = tuple(tuple(LetterReading("?", 0.0, ()) for _ in row)
                     for row in first.recognized_matrix)
        with patch.object(solver.reader, "read_grid", return_value=weak):
            for _ in range(6):
                result = solver.process_frame(self.frame)
                self.assertTrue(result.results_trusted)
                self.assertEqual(result.committed_matrix, first.committed_matrix)
        self.assertEqual(result.replacement_result.content_evidence_status, "insufficient_reliable_cells")
        self.assertIsNone(solver.replacement_detector._reference)

    def test_synthetic_swap_confirms_with_current_readings(self):
        solver = new_solver(detection_interval_frames=100,
                            track_recognition_interval_frames=1,
                            replacement_check_interval_frames=1,
                            replacement_verification_interval_frames=1)
        first = self.advance_to_track(solver)[-1]
        # Skip a frame ID so the old puzzle's reading is outside the age limit.
        with patch.object(solver, "_current_cell_maps",
                          return_value=self.shifted_cell_maps(solver)):
            for count in (1, 2, 3):
                result = solver.process_frame(self.frame, frame_id=first.frame_id + count + 1)
                evidence = result.replacement_result
                self.assertEqual(evidence.content_evidence_status, "changed")
                self.assertEqual(evidence.letter_observation_frame_id, result.frame_id)
                self.assertGreaterEqual(evidence.changed_letter_quadrants, 3)
                self.assertEqual(evidence.consecutive_replacement_confirmations, count)
                self.assertFalse(result.results_trusted)
                self.assertEqual(result.replacement_confirmed, count == 3)
        self.assertEqual(result.puzzle_generation, first.puzzle_generation + 1)
        self.assertEqual(result.state, SolverState.READ)
        self.assertIsNone(result.committed_matrix)
        self.assertGreater(result.result_revision, first.result_revision)

    def test_confirmed_replacement_invalidates_results_and_advances_generation(self):
        solver = new_solver(
            detection_interval_frames=100,
            track_recognition_interval_frames=100,
            replacement_check_interval_frames=1,
        )
        initial = self.advance_to_track(solver)[-1]
        self.assertTrue(solver.replacement_detector.reference_available)
        generation = solver.puzzle_generation
        confirmed = PuzzleReplacementResult(
            reference_available=True,
            observation_valid=True,
            status=ReplacementStatus.REPLACEMENT_CONFIRMED,
            changed_cell_count=20,
            changed_cell_fraction=0.5,
            comparable_cell_count=80,
            comparable_cell_fraction=0.8,
            changed_cells_by_quadrant=(5, 5, 5, 5),
            comparable_cells_by_quadrant=(20, 20, 20, 20),
            changed_quadrants=4,
            consecutive_replacement_confirmations=3,
            replacement_confirmed=True,
            rejection_reason=None,
            reset_reason=None,
            processing_time_ms=0.0,
        )
        solver.replacement_detector.observe_letters = Mock(return_value=confirmed)
        frame_id = solver._last_frame_id + 1
        result = solver.process_frame(
            self.frame, frame_id=frame_id, timestamp=(frame_id + 1) / 30,
        )

        self.assertEqual(result.state, SolverState.READ)
        self.assertGreater(result.result_revision, initial.result_revision)
        self.assertEqual(solver.puzzle_generation, generation + 1)
        self.assertTrue(result.tracking_valid)
        self.assertIsNone(result.canonical_rows)
        self.assertIsNotNone(result.frame_to_board_homography)
        self.assertFalse(result.orientation_resolved)
        self.assertTrue(result.replacement_confirmed)
        self.assertFalse(result.results_trusted)
        self.assertIsNone(result.recognized_matrix)
        self.assertIsNone(result.committed_matrix)
        self.assertEqual(result.canonical_paths, ())

    def test_trusted_results_restore_with_new_revision_after_replacement(self):
        solver = new_solver(
            detection_interval_frames=100,
            track_recognition_interval_frames=100,
            replacement_check_interval_frames=1,
        )
        initial = self.advance_to_track(solver)[-1]
        confirmed = replacement_result(
            ReplacementStatus.REPLACEMENT_CONFIRMED,
            confirmed=True,
            confirmations=3,
        )
        frame_id = initial.frame_id + 1
        with patch.object(
            solver.replacement_detector, "observe_letters", return_value=confirmed,
        ):
            invalidated = solver.process_frame(
                self.frame, frame_id=frame_id, timestamp=frame_id / 30,
            )
        self.assertFalse(invalidated.results_trusted)
        self.assertGreater(invalidated.result_revision, initial.result_revision)

        restored = None
        for current_id in range(frame_id + 1, frame_id + 21):
            restored = solver.process_frame(
                self.frame, frame_id=current_id, timestamp=current_id / 30,
            )
            if restored.results_trusted:
                break

        self.assertIsNotNone(restored)
        self.assertTrue(restored.results_trusted)
        self.assertGreater(restored.result_revision, invalidated.result_revision)

    def test_unchanged_puzzle_is_not_marked_as_replacement(self):
        solver = new_solver(
            detection_interval_frames=100,
            track_recognition_interval_frames=100,
            replacement_check_interval_frames=1,
        )
        self.advance_to_track(solver)
        frame_id = solver._last_frame_id + 1
        result = solver.process_frame(
            self.frame, frame_id=frame_id, timestamp=(frame_id + 1) / 30,
        )

        self.assertEqual(solver.metrics_snapshot()["replacement_check_calls"], 1)
        self.assertFalse(result.replacement_suspected)
        self.assertFalse(result.replacement_confirmed)
        self.assertTrue(result.results_trusted)

    def test_suspicion_requires_a_distinct_reading_to_clear(self):
        solver = new_solver(
            detection_interval_frames=100,
            track_recognition_interval_frames=100,
            replacement_check_interval_frames=1,
            replacement_verification_interval_frames=1,
        )
        self.advance_to_track(solver)
        generation = solver.puzzle_generation
        exact_searches = solver.metrics_snapshot()["consensus_exact_searches"]
        suspected = replacement_result(ReplacementStatus.SUSPECTED_REPLACEMENT)
        unchanged = replacement_result(ReplacementStatus.UNCHANGED)
        solver.replacement_detector.observe_letters = Mock(
            side_effect=(suspected, unchanged),
        )
        solver.reader.read_grid = Mock(return_value=solver._last_letter_readings)

        frame_id = solver._last_frame_id + 1
        result = solver.process_frame(
            self.frame, frame_id=frame_id, timestamp=(frame_id + 1) / 30,
        )
        self.assertTrue(result.replacement_suspected)
        result = solver.process_frame(self.frame, frame_id=frame_id + 1, timestamp=(frame_id + 2) / 30)
        metrics = solver.metrics_snapshot()

        self.assertEqual(solver.replacement_detector.observe_letters.call_count, 2)
        self.assertEqual(solver.reader.read_grid.call_count, 2)
        self.assertFalse(result.replacement_suspected)
        self.assertTrue(result.results_trusted)
        self.assertEqual(result.replacement_status, "UNCHANGED")
        self.assertEqual(result.message, "tracking board")
        self.assertEqual(metrics["replacement_verification_checks"], 1)
        self.assertEqual(metrics["replacement_verification_recognition_calls"], 1)
        self.assertEqual(metrics["replacement_suspicion_latency_frames"], (1,))
        self.assertEqual(metrics["consensus_exact_searches"], exact_searches)
        self.assertEqual(solver.puzzle_generation, generation)

    def test_malformed_verification_does_not_publish_or_commit_invalid_cells(self):
        solver = new_solver(detection_interval_frames=100, replacement_verification_interval_frames=1,
                            replacement_check_interval_frames=1)
        first = self.advance_to_track(solver)[-1]
        suspected = replacement_result(ReplacementStatus.SUSPECTED_REPLACEMENT)
        bad = tuple(tuple(object() for _ in row) for row in first.recognized_matrix)
        with patch.object(solver.replacement_detector, "observe_letters", return_value=suspected):
            solver.process_frame(self.frame)
            with patch.object(solver.reader, "read_grid", return_value=bad):
                result = solver.process_frame(self.frame)
        self.assertTrue(result.replacement_suspected)
        self.assertFalse(result.results_trusted)
        self.assertEqual(result.raw_letter_matrix, first.raw_letter_matrix)
        self.assertEqual(result.committed_matrix, first.committed_matrix)
        self.assertEqual(result.metrics["cache_hits"], first.metrics["cache_hits"])

    def test_poor_quality_defers_pending_verification_until_next_eligible_frame(self):
        solver = new_solver(
            detection_interval_frames=100,
            track_recognition_interval_frames=100,
            replacement_check_interval_frames=1,
            replacement_verification_interval_frames=2,
        )
        initial = self.advance_to_track(solver)[-1]
        suspected = replacement_result(ReplacementStatus.SUSPECTED_REPLACEMENT)
        unchanged = replacement_result(ReplacementStatus.UNCHANGED)
        solver.replacement_detector.observe_letters = Mock(
            side_effect=(suspected, unchanged),
        )
        readings = solver._last_letter_readings
        solver.reader.read_grid = Mock(
            side_effect=(readings, ValueError("temporary reader failure"), readings),
        )

        frame_id = solver._last_frame_id + 1
        pending = solver.process_frame(
            self.frame, frame_id=frame_id, timestamp=(frame_id + 1) / 30,
        )
        self.assertTrue(pending.replacement_suspected)
        frame_id += 1
        pending = solver.process_frame(self.frame, frame_id=frame_id, timestamp=(frame_id + 1) / 30)
        self.assertFalse(pending.results_trusted)
        self.assertGreater(pending.result_revision, initial.result_revision)
        self.assertEqual(solver.reader.read_grid.call_count, 2)

        good_quality = solver._quality_result
        self.assertIsNotNone(good_quality)
        poor_quality = replace(
            good_quality,
            recognition_eligible=False,
            sharp=False,
            rejection_reasons=(QualityRejectionReason.BLURRY,),
        )
        with patch.object(
            solver.quality_gate, "evaluate", return_value=poor_quality,
        ):
            for _ in range(5):
                frame_id += 1
                pending = solver.process_frame(
                    self.frame, frame_id=frame_id,
                    timestamp=(frame_id + 1) / 30,
                )
                self.assertTrue(pending.replacement_suspected)
                self.assertFalse(pending.results_trusted)
        self.assertEqual(solver.reader.read_grid.call_count, 2)
        self.assertEqual(solver.replacement_detector.observe_letters.call_count, 1)

        frame_id += 1
        resolved = solver.process_frame(
            self.frame, frame_id=frame_id, timestamp=(frame_id + 1) / 30,
        )
        metrics = solver.metrics_snapshot()
        self.assertFalse(resolved.replacement_suspected)
        self.assertTrue(resolved.results_trusted)
        self.assertEqual(solver.reader.read_grid.call_count, 3)
        self.assertEqual(solver.replacement_detector.observe_letters.call_count, 2)
        self.assertEqual(metrics["replacement_verification_recognition_calls"], 2)
        self.assertEqual(metrics["replacement_suspicion_latency_frames"], (7,))
        self.assertAlmostEqual(
            metrics["replacement_suspicion_latency_seconds"][0], 7 / 30,
        )

    def test_genuine_replacement_still_requires_and_records_confirmation(self):
        solver = new_solver(
            detection_interval_frames=100,
            track_recognition_interval_frames=100,
            replacement_check_interval_frames=1,
            replacement_verification_interval_frames=1,
        )
        self.advance_to_track(solver)
        generation = solver.puzzle_generation
        exact_searches = solver.metrics_snapshot()["consensus_exact_searches"]
        solver.replacement_detector.observe_letters = Mock(side_effect=(
            replacement_result(ReplacementStatus.SUSPECTED_REPLACEMENT),
            replacement_result(ReplacementStatus.SUSPECTED_REPLACEMENT),
            replacement_result(
                ReplacementStatus.REPLACEMENT_CONFIRMED,
                confirmed=True,
                confirmations=3,
            ),
        ))
        solver.reader.read_grid = Mock(return_value=solver._last_letter_readings)
        results = []
        for _ in range(3):
            frame_id = solver._last_frame_id + 1
            results.append(solver.process_frame(
                self.frame, frame_id=frame_id, timestamp=(frame_id + 1) / 30,
            ))

        metrics = solver.metrics_snapshot()
        self.assertTrue(results[0].replacement_suspected)
        self.assertTrue(results[2].replacement_confirmed)
        self.assertFalse(results[2].results_trusted)
        self.assertEqual(solver.puzzle_generation, generation + 1)
        self.assertEqual(metrics["replacement_suspicion_latency_frames"], (2,))
        self.assertEqual(metrics["replacement_verification_recognition_calls"], 2)
        self.assertEqual(metrics["consensus_exact_searches"], exact_searches)
        self.assertEqual(solver.reader.read_grid.call_count, 3)

    def test_replacement_diagnostics_include_fresh_letters_and_reanchor_context(self):
        solver = new_solver(
            detection_interval_frames=1,
            track_recognition_interval_frames=1,
            replacement_check_interval_frames=1,
        )
        tracked = self.advance_to_track(solver)
        frame_id = solver._last_frame_id + 1
        result = solver.process_frame(
            self.frame, frame_id=frame_id, timestamp=(frame_id + 1) / 30,
        )
        replacement = result.replacement_result

        self.assertIsNotNone(replacement)
        self.assertTrue(result.reanchor_accepted)
        self.assertEqual(replacement.reanchor_frame_id, frame_id)
        self.assertTrue(replacement.reanchor_accepted)
        self.assertIsNotNone(replacement.reanchor_max_corner_displacement_px)
        self.assertTrue(replacement.canonical_correspondence_valid)
        self.assertEqual(
            replacement.letter_observation_frame_id, frame_id,
        )
        self.assertGreater(replacement.comparable_letter_count, 0)
        self.assertEqual(replacement.content_evidence_status, "matches_reference")
        self.assertTrue(result.results_trusted)

    def test_abrupt_exposure_change_keeps_trusted_overlay(self):
        solver = new_solver(detection_interval_frames=1, track_recognition_interval_frames=1,
                            replacement_check_interval_frames=1)
        first = self.advance_to_track(solver)[-1]
        for offset in ((90, 90, 90), (0, 0, 0), (55, 15, 0)):
            result = solver.process_frame(cv2.subtract(self.frame, offset))
            self.assertTrue(result.results_trusted)
            self.assertEqual(result.occlusion_status, "clear")
            self.assertEqual(result.canonical_paths, first.canonical_paths)

    def test_rotated_hand_is_excluded_from_votes_and_clears_on_first_uncovered_frame(self):
        image = cv2.rotate(self.frame, cv2.ROTATE_90_CLOCKWISE)
        solver = new_solver(detection_interval_frames=1, track_recognition_interval_frames=1,
                            replacement_check_interval_frames=1)
        clear = self.advance_to_track(solver, image)[-1]
        self.assertFalse(clear.occluded_cells.any())
        self.assertIn(clear.orientation_angle, (90, 270))
        points = np.float32([[[3.1, 2.15], [4.9, 2.15], [4.9, 2.85], [3.1, 2.85]]])
        corners = cv2.perspectiveTransform(points * clear.canonical_cell_size_px,
                                           clear.board_to_frame_homography)[0]
        covered = image.copy()
        cv2.fillConvexPoly(covered, np.rint(corners).astype(np.int32), (80, 134, 206))
        for _ in range(7):
            result = solver.process_frame(covered)
            self.assertTrue(result.results_trusted)
            self.assertTrue(result.occluded_cells[2, 3:5].all())
            size = result.canonical_cell_size_px
            self.assertTrue(result.occluded_pixels[round(2.5*size), round(3.5*size)])
            self.assertFalse(result.occluded_pixels[round(2.03*size), round(3.5*size)])
            self.assertEqual(result.canonical_paths, clear.canonical_paths)
        self.assertEqual(result.raw_letter_matrix[2][3:5], "??")
        self.assertEqual(result.committed_matrix, clear.committed_matrix)
        result = solver.process_frame(image)
        self.assertEqual(result.occlusion_status, "clear")
        self.assertIsNone(result.occluded_pixels)
        self.assertEqual(result.canonical_paths, clear.canonical_paths)

    def test_twenty_five_percent_board_occlusion_does_not_confirm_replacement(self):
        solver = new_solver(
            detection_interval_frames=100,
            track_recognition_interval_frames=100,
            replacement_check_interval_frames=1,
        )
        tracked = self.advance_to_track(solver)
        board_width = solver._base_grid.cols * solver._base_grid.cell_size
        board_height = solver._base_grid.rows * solver._base_grid.cell_size
        board_region = np.float32([[
            [0, 0],
            [board_width / 2, 0],
            [board_width / 2, board_height / 2],
            [0, board_height / 2],
        ]])
        frame_region = cv2.perspectiveTransform(
            board_region,
            tracked[-1].board_to_frame_homography,
        )[0]
        occluded = self.frame.copy()
        cv2.fillConvexPoly(
            occluded, np.round(frame_region).astype(np.int32), (20, 20, 20),
        )

        results = []
        for offset in range(1, 5):
            frame_id = solver._last_frame_id + 1
            result = solver.process_frame(
                occluded, frame_id=frame_id, timestamp=(frame_id + 1) / 30,
            )
            results.append(result)

        self.assertTrue(solver.tracker.tracking_valid)
        self.assertTrue(all(not result.replacement_confirmed for result in results))
        self.assertTrue(all(not result.replacement_suspected for result in results))
        self.assertEqual(solver.puzzle_generation, 1)
        self.assertEqual(solver.metrics_snapshot()["consensus_exact_searches"], 1)

    def test_duplicate_frame_id_is_rejected(self):
        solver = new_solver()
        solver.process_frame(self.frame, frame_id=4, timestamp=1.0)
        with self.assertRaises(ValueError):
            solver.process_frame(self.frame, frame_id=4, timestamp=1.1)


if __name__ == "__main__":
    unittest.main()
