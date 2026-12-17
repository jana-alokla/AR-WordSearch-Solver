import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ar_wordsearch.live_solver import LiveSolver, LiveSolverConfig
from ar_wordsearch.live_solver_debug import (
    compare_same_frame_pipelines,
    fit_display,
    panel,
    solve_snapshot,
)
from ar_wordsearch.state_machine import SolverState
from ar_wordsearch.temporal import TemporalConfig


class TestLiveSolverDebug(unittest.TestCase):
    def test_explicit_same_frame_comparison_reports_t3_and_live_geometry(self):
        root = Path(__file__).resolve().parents[1]
        frame = cv2.imread(str(root / "examples" / "example_1.png"))
        original = frame.copy()
        solver = LiveSolver(
            root / "words.txt",
            config=LiveSolverConfig(
                sharpness_threshold=0.0,
                temporal_config=TemporalConfig(sharpness_threshold=0.0),
            ),
        )
        result = None
        for frame_id in range(24):
            result = solver.process_frame(
                frame, frame_id=frame_id, timestamp=frame_id / 30,
            )
            if result.state is SolverState.TRACK:
                break
        self.assertEqual(result.state, SolverState.TRACK)

        comparison = compare_same_frame_pipelines(
            frame, root / "words.txt", solver, result.frame_id,
        )

        self.assertEqual(comparison["t3_status"], "success")
        self.assertIsNotNone(comparison["t3_grid"])
        self.assertIsNotNone(comparison["live_grid"])
        self.assertEqual(comparison["t3_grid"]["rows"], comparison["live_grid"]["rows"])
        self.assertEqual(comparison["t3_grid"]["cols"], comparison["live_grid"]["cols"])
        self.assertIsNotNone(comparison["live_unmodified_matrix"])
        self.assertIsNotNone(comparison["live_configured_lighting_matrix"])
        self.assertGreater(comparison["diagnostic_elapsed_ms"], 0)
        self.assertTrue(np.array_equal(frame, original))

    def test_snapshot_success_uses_original_pixels_and_existing_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            words = root / 'words.txt'
            words.write_text('CAMERA\n', encoding='utf-8')
            frame = np.arange(60*80*3, dtype=np.uint8).reshape(60, 80, 3)
            def fake_run(command, **kwargs):
                self.assertIn('ar_wordsearch.solver_visual_debug', command)
                source = Path(command[command.index('--source')+1])
                self.assertTrue(np.array_equal(cv2.imread(str(source)), frame))
                output = Path(command[command.index('--out')+1])
                output.mkdir()
                cv2.imwrite(str(output/'overlay.png'), frame)
                (output/'solver_result.json').write_text('{"status":"success"}')
                return subprocess.CompletedProcess(command, 0, 'ok', '')
            with patch('ar_wordsearch.live_solver_debug.subprocess.run', side_effect=fake_run):
                result = solve_snapshot(frame, words, root/'sample')
            self.assertEqual(result.returncode, 0)
            self.assertIsNotNone(result.overlay)
            self.assertTrue((result.directory/'solver.log').is_file())
            info = json.loads((result.directory/'capture_info.json').read_text())
            self.assertEqual((info['width'], info['height']), (80, 60))

    def test_failure_retains_capture_without_fake_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = np.zeros((20, 30, 3), np.uint8)
            with patch('ar_wordsearch.live_solver_debug.subprocess.run', return_value=subprocess.CompletedProcess([], 1, '', 'no grid')):
                result = solve_snapshot(frame, root/'words.txt', root/'sample')
            self.assertEqual(result.returncode, 1)
            self.assertIsNone(result.overlay)
            self.assertTrue((result.directory/'capture.png').exists())
            self.assertIn('no grid', (result.directory/'solver.log').read_text())

    def test_timeout_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch('ar_wordsearch.live_solver_debug.subprocess.run', side_effect=subprocess.TimeoutExpired([], 1)):
                result = solve_snapshot(np.zeros((20, 30, 3), np.uint8), root/'words.txt', root/'sample', 1)
            self.assertEqual(result.returncode, 124)
            self.assertIsNone(result.overlay)

    def test_panel_does_not_mutate_source(self):
        frame = np.full((100, 200, 3), 255, np.uint8)
        copy = frame.copy()
        rendered = panel(frame, ['status'])
        self.assertGreater(rendered.shape[0], frame.shape[0])
        self.assertTrue(np.array_equal(frame, copy))
        self.assertEqual(fit_display(frame, 100, 100).shape[:2], (50, 100))


if __name__ == '__main__':
    unittest.main()
