import unittest

from ar_wordsearch.state_machine import (
    SolverState,
    StateMachine,
    StateMachineConfig,
)


class TestStateMachine(unittest.TestCase):
    def test_constructor_rejects_invalid_configuration_type(self):
        with self.assertRaisesRegex(TypeError, "StateMachineConfig"):
            StateMachine(config=object())

    def setUp(self):
        self.machine = StateMachine()

    def enter_read(self):
        self.assertTrue(self.machine.observe_detection(valid=True, geometrically_stable=True))
        self.assertEqual(self.machine.state, SolverState.LOCK)
        for _ in range(self.machine.config.lock_confirmations):
            self.assertTrue(
                self.machine.observe_detection(valid=True, geometrically_stable=True)
            )
        self.assertEqual(self.machine.state, SolverState.READ)

    def enter_track(self):
        self.enter_read()
        for _ in range(self.machine.config.read_quality_confirmations):
            self.assertTrue(self.machine.observe_frame_quality(stable=True, sharp=True))
        self.assertTrue(self.machine.submit_recognition(success=True, consensus=True))
        self.assertEqual(self.machine.state, SolverState.TRACK)

    def test_initial_state_and_search_detection(self):
        self.assertEqual(self.machine.state, SolverState.SEARCH)
        self.assertFalse(self.machine.grid_trusted)
        self.assertFalse(self.machine.tracking_valid)
        self.assertTrue(self.machine.observe_detection(valid=False, geometrically_stable=False))
        self.assertEqual(self.machine.state, SolverState.SEARCH)
        self.assertTrue(self.machine.observe_detection(valid=True, geometrically_stable=True))
        self.assertEqual(self.machine.state, SolverState.LOCK)
        self.assertEqual(self.machine.lock_confirmation_count, 0)

    def test_lock_requires_consecutive_stable_confirmations(self):
        self.assertTrue(self.machine.observe_detection(valid=True, geometrically_stable=False))
        for _ in range(self.machine.config.lock_confirmations - 1):
            self.assertTrue(
                self.machine.observe_detection(valid=True, geometrically_stable=True)
            )
            self.assertEqual(self.machine.state, SolverState.LOCK)
        self.assertTrue(self.machine.observe_detection(valid=True, geometrically_stable=True))
        self.assertEqual(self.machine.state, SolverState.READ)
        self.assertTrue(self.machine.grid_trusted)
        self.assertTrue(self.machine.tracking_valid)

    def test_unstable_confirmation_breaks_consecutive_sequence(self):
        self.machine.observe_detection(valid=True, geometrically_stable=True)
        self.machine.observe_detection(valid=True, geometrically_stable=True)
        self.assertEqual(self.machine.lock_confirmation_count, 1)
        self.machine.observe_detection(valid=True, geometrically_stable=False)
        self.assertEqual(self.machine.lock_confirmation_count, 0)
        for _ in range(self.machine.config.lock_confirmations - 1):
            self.machine.observe_detection(valid=True, geometrically_stable=True)
            self.assertEqual(self.machine.state, SolverState.LOCK)
        self.machine.observe_detection(valid=True, geometrically_stable=True)
        self.assertEqual(self.machine.state, SolverState.READ)

    def test_invalid_lock_candidate_returns_to_search(self):
        self.machine.observe_detection(valid=True, geometrically_stable=True)
        self.machine.observe_detection(valid=True, geometrically_stable=True)
        self.assertTrue(self.machine.observe_detection(valid=False, geometrically_stable=True))
        self.assertEqual(self.machine.state, SolverState.SEARCH)
        self.assertEqual(self.machine.lock_confirmation_count, 0)
        self.assertFalse(self.machine.tracking_valid)

    def test_out_of_state_events_are_rejected_without_state_change(self):
        self.assertFalse(self.machine.observe_frame_quality(stable=True, sharp=True))
        self.assertFalse(self.machine.submit_recognition(success=True, consensus=True))
        self.assertFalse(self.machine.observe_tracking(valid=False))
        self.assertFalse(self.machine.confirm_puzzle_replacement())
        self.assertFalse(self.machine.advance_time(1.0))
        self.assertTrue(
            self.machine.observe_detection(valid=True, geometrically_stable=True)
        )
        self.assertEqual(self.machine.state, SolverState.LOCK)

    def test_read_waits_for_configured_stable_sharp_frames(self):
        self.enter_read()
        for _ in range(self.machine.config.read_quality_confirmations - 1):
            self.assertTrue(self.machine.observe_frame_quality(stable=True, sharp=True))
            self.assertFalse(self.machine.ready_for_recognition)
        self.assertTrue(self.machine.observe_frame_quality(stable=True, sharp=True))
        self.assertTrue(self.machine.ready_for_recognition)
        self.assertEqual(self.machine.state, SolverState.READ)

    def test_unstable_or_blurry_frame_resets_read_readiness(self):
        self.enter_read()
        self.machine.observe_frame_quality(stable=True, sharp=True)
        self.assertEqual(self.machine.read_quality_count, 1)
        self.assertTrue(self.machine.observe_frame_quality(stable=True, sharp=False))
        self.assertEqual(self.machine.read_quality_count, 0)
        self.machine.observe_frame_quality(stable=True, sharp=True)
        self.assertTrue(self.machine.observe_frame_quality(stable=False, sharp=True))
        self.assertFalse(self.machine.ready_for_recognition)

    def test_read_requires_readiness_and_successful_consensus(self):
        self.enter_read()
        self.assertFalse(self.machine.submit_recognition(success=True, consensus=True))
        for _ in range(self.machine.config.read_quality_confirmations):
            self.machine.observe_frame_quality(stable=True, sharp=True)
        self.assertTrue(self.machine.submit_recognition(success=False, consensus=True))
        self.assertEqual(self.machine.state, SolverState.READ)
        self.assertEqual(self.machine.read_quality_count, 0)
        for _ in range(self.machine.config.read_quality_confirmations):
            self.machine.observe_frame_quality(stable=True, sharp=True)
        self.assertTrue(self.machine.submit_recognition(success=True, consensus=False))
        self.assertEqual(self.machine.state, SolverState.READ)
        self.assertEqual(self.machine.read_quality_count, 0)

    def test_successful_read_with_consensus_enters_track(self):
        self.enter_track()
        self.assertTrue(self.machine.grid_trusted)
        self.assertTrue(self.machine.tracking_valid)

    def test_tracking_loss_from_read_enters_lost(self):
        self.enter_read()
        self.assertTrue(self.machine.observe_tracking(valid=False))
        self.assertEqual(self.machine.state, SolverState.LOST)
        self.assertFalse(self.machine.grid_trusted)
        self.assertFalse(self.machine.tracking_valid)

    def test_tracking_updates_in_track_and_loss(self):
        self.enter_track()
        self.assertTrue(self.machine.observe_tracking(valid=True))
        self.assertEqual(self.machine.state, SolverState.TRACK)
        self.assertTrue(self.machine.observe_tracking(valid=False))
        self.assertEqual(self.machine.state, SolverState.LOST)
        self.assertFalse(self.machine.tracking_valid)

    def test_puzzle_replacement_returns_to_read_and_retains_geometry(self):
        self.enter_track()
        self.assertTrue(self.machine.confirm_puzzle_replacement())
        self.assertEqual(self.machine.state, SolverState.READ)
        self.assertTrue(self.machine.grid_trusted)
        self.assertTrue(self.machine.tracking_valid)
        self.assertFalse(self.machine.ready_for_recognition)

    def test_puzzle_replacement_is_ignored_outside_track(self):
        self.enter_read()
        self.assertFalse(self.machine.confirm_puzzle_replacement())
        self.assertEqual(self.machine.state, SolverState.READ)

    def test_lost_reacquisition_requires_a_new_lock_confirmation(self):
        self.enter_track()
        self.machine.observe_tracking(valid=False)
        self.assertTrue(self.machine.observe_detection(valid=True, geometrically_stable=True))
        self.assertEqual(self.machine.state, SolverState.LOCK)
        self.assertFalse(self.machine.tracking_valid)
        for _ in range(self.machine.config.lock_confirmations - 1):
            self.machine.observe_detection(valid=True, geometrically_stable=True)
            self.assertEqual(self.machine.state, SolverState.LOCK)
        self.machine.observe_detection(valid=True, geometrically_stable=True)
        self.assertEqual(self.machine.state, SolverState.READ)
        self.assertTrue(self.machine.tracking_valid)

    def test_lost_timeout_returns_to_search_at_configured_boundary(self):
        self.enter_track()
        self.machine.observe_tracking(valid=False)
        timeout = self.machine.config.lost_timeout_seconds
        self.assertTrue(self.machine.advance_time(timeout / 2))
        self.assertEqual(self.machine.state, SolverState.LOST)
        self.assertTrue(self.machine.advance_time(timeout / 2))
        self.assertEqual(self.machine.state, SolverState.SEARCH)
        self.assertFalse(self.machine.tracking_valid)

    def test_lost_timeout_is_only_advanced_in_lost(self):
        self.assertFalse(self.machine.advance_time(1.0))
        self.enter_track()
        self.machine.observe_tracking(valid=False)
        self.assertTrue(self.machine.advance_time(0.0))
        self.assertEqual(self.machine.state, SolverState.LOST)

    def test_invalid_event_values_are_rejected(self):
        self.assertFalse(self.machine.observe_detection(valid=1, geometrically_stable=True))
        self.assertEqual(self.machine.state, SolverState.SEARCH)
        self.enter_read()
        self.assertFalse(self.machine.observe_frame_quality(stable=1, sharp=True))
        self.assertFalse(self.machine.submit_recognition(success=1, consensus=True))
        self.assertFalse(self.machine.observe_tracking(valid=1))
        self.assertEqual(self.machine.state, SolverState.READ)
        self.machine.reset()
        self.enter_track()
        self.machine.observe_tracking(valid=False)
        for invalid in (-1.0, float("nan"), float("inf"), True, "1"):
            self.assertFalse(self.machine.advance_time(invalid))
            self.assertEqual(self.machine.state, SolverState.LOST)

    def test_repeated_and_noisy_events_are_deterministic(self):
        for _ in range(5):
            self.assertTrue(self.machine.observe_detection(valid=True, geometrically_stable=False))
            self.assertEqual(self.machine.lock_confirmation_count, 0)
        for _ in range(3):
            self.machine.observe_detection(valid=True, geometrically_stable=True)
        self.assertEqual(self.machine.state, SolverState.READ)
        for _ in range(3):
            self.machine.observe_frame_quality(stable=True, sharp=True)
        self.machine.submit_recognition(success=True, consensus=True)
        self.assertEqual(self.machine.state, SolverState.TRACK)
        for _ in range(3):
            self.machine.observe_tracking(valid=True)
        self.assertEqual(self.machine.state, SolverState.TRACK)

    def test_reset_clears_state_and_all_counters(self):
        self.enter_track()
        self.machine.confirm_puzzle_replacement()
        self.machine.observe_frame_quality(stable=True, sharp=True)
        self.machine.reset()
        self.assertEqual(self.machine.state, SolverState.SEARCH)
        self.assertFalse(self.machine.grid_trusted)
        self.assertFalse(self.machine.tracking_valid)
        self.assertEqual(self.machine.lock_confirmation_count, 0)
        self.assertEqual(self.machine.read_quality_count, 0)
        self.assertEqual(self.machine.lost_elapsed_seconds, 0.0)
        self.assertFalse(self.machine.ready_for_recognition)


class TestStateMachineConfig(unittest.TestCase):
    def test_custom_thresholds(self):
        config = StateMachineConfig(
            lock_confirmations=2,
            read_quality_confirmations=1,
            lost_timeout_seconds=0.5,
        )
        machine = StateMachine(config)
        machine.observe_detection(valid=True, geometrically_stable=True)
        machine.observe_detection(valid=True, geometrically_stable=True)
        machine.observe_detection(valid=True, geometrically_stable=True)
        self.assertEqual(machine.state, SolverState.READ)
        machine.observe_frame_quality(stable=True, sharp=True)
        machine.submit_recognition(success=True, consensus=True)
        machine.observe_tracking(valid=False)
        machine.advance_time(0.5)
        self.assertEqual(machine.state, SolverState.SEARCH)

    def test_invalid_configuration_is_rejected(self):
        invalid_values = (
            {"lock_confirmations": 0},
            {"lock_confirmations": True},
            {"read_quality_confirmations": -1},
            {"read_quality_confirmations": 1.5},
            {"lost_timeout_seconds": 0},
            {"lost_timeout_seconds": float("nan")},
            {"lost_timeout_seconds": float("inf")},
            {"lost_timeout_seconds": True},
        )
        for values in invalid_values:
            with self.subTest(values=values), self.assertRaises(ValueError):
                StateMachineConfig(**values)


if __name__ == "__main__":
    unittest.main()
