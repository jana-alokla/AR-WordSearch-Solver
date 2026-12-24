"""Exercise the package entry point with and without a display."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from ar_wordsearch import __main__ as app
from ar_wordsearch.live_solver import LiveSolver
from ar_wordsearch.printed_words import PrintedWordListReader
from ar_wordsearch.state_machine import SolverState
from tests.test_occlusion import scene
from tests.test_pose_smoothing import SCENE, observation


ROOT = Path(__file__).resolve().parents[1]


class TestApplication(unittest.TestCase):
    def test_headless_example_solves_from_the_normal_entry_point(self):
        with TemporaryDirectory() as directory:
            metrics = Path(directory) / "summary.json"
            args = ["--source", str(ROOT / "examples/example_1.png"),
                    "--no-gui", "--no-occlusion", "--sharpness-threshold", "0", "--max-frames", "24",
                    "--metrics", str(metrics)]
            with patch.object(cv2, "namedWindow") as window:
                self.assertEqual(app.main(args), 0)
                window.assert_not_called()
            summary = json.loads(metrics.read_text(encoding="utf-8"))
            self.assertEqual(summary["frames"], 24)
            self.assertEqual(summary["word_source"], "printed")
            self.assertEqual(summary["requested_words"],
                             ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER",
                              "VISION", "MATRIX", "EDGE", "ROBOT"])
            self.assertGreater(summary["trusted_frames"], 0)
            self.assertGreater(summary["median_fps"], 0)
            self.assertEqual(summary["last_word_results"]["CAMERA"], "exact")
            self.assertEqual(summary["last_word_results"]["ROBOT"], "not_found")

    def test_reads_another_printed_list_on_a_rotated_page(self):
        image = cv2.imread(str(ROOT / "examples/example_1.png"))
        image[1320:] = 250
        words = ("PIXEL", "TRAIN", "MOON", "SHELF", "MANGO", "FILTER")
        for i, word in enumerate(words):
            x, y = 110 + 350 * (i % 3), 1500 + 74 * (i // 3)
            cv2.putText(image, word, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.45, 10, 3, cv2.LINE_AA)
        cv2.putText(image, "WORDS TO FIND", (110, 1420), cv2.FONT_HERSHEY_SIMPLEX, 1.45,
                    10, 4, cv2.LINE_AA)
        frame = cv2.rotate(cv2.resize(image, None, fx=.55, fy=.55, interpolation=cv2.INTER_AREA),
                           cv2.ROTATE_90_CLOCKWISE)
        solver = LiveSolver(None)
        detection = solver._run_detection(frame)
        self.assertIsNotNone(detection)
        reader = PrintedWordListReader(solver.reader)
        self.assertEqual(reader.read(frame, detection.corners_xy), words)

    def test_reads_printed_edge_from_a_compressed_video_frame(self):
        image = cv2.imread(str(ROOT / "examples/example_1.png"))
        page = cv2.resize(cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), (942, 666),
                          interpolation=cv2.INTER_AREA)
        frame = np.full((720, 1280, 3), 85, np.uint8)
        frame[27:693, 145:1087] = page
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        self.assertTrue(ok)
        compressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        solver = LiveSolver(None)
        detection = solver._run_detection(compressed)
        self.assertIsNotNone(detection)
        words = PrintedWordListReader(solver.reader).read(compressed, detection.corners_xy)
        self.assertEqual(words, ("CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER",
                                 "VISION", "MATRIX", "EDGE", "ROBOT"))

    def test_scanning_retries_without_waiting_for_grid_quality(self):
        raw = observation(0)
        frame, _, _ = scene(raw)
        results = [replace(raw, frame_id=i, state=SolverState.READ, results_trusted=False,
                           board_corners_xy=SCENE, quality_result=None,
                           canonical_paths=(), search_results=())
                   for i in range(9)]
        words = ("ALPHA", "BETA", "GAMMA")
        with (
            patch.object(app, "LiveSolver") as solver,
            patch.object(app, "VideoSource") as source,
            patch.object(app, "PrintedWordListReader") as reader,
            patch.object(app, "_compose") as compose,
        ):
            input_stream = source.return_value.__enter__.return_value
            input_stream.mode = "video"
            input_stream.read.return_value = (True, frame)
            solver.return_value.process_frame.side_effect = results
            reader.return_value.read.side_effect = [words, (), words]
            self.assertEqual(app.main(["--source", "0", "--no-gui", "--max-frames", "9"]), 0)
            solver.return_value.set_words.assert_called_once_with(words)
            self.assertEqual(reader.return_value.read.call_count, 3)
            hints = {call.args[6].printed_words_hint for call in compose.call_args_list}
            self.assertIn("Show the full list in focus", hints)
            self.assertIn("Hold still to confirm the list", hints)

    def test_camera_controls_use_same_frame_reference_and_clear_after_reset(self):
        first = observation(0)
        frame, _, _ = scene(first)
        foreground, _, _ = scene(first, "stroke")
        solver = Mock()
        solver.process_frame.side_effect = [
            first, replace(first, frame_id=1),
            replace(first, frame_id=2, state=SolverState.SEARCH, tracking_valid=False,
                    results_trusted=False),
        ]
        frames = Mock()
        frames.mode = "camera"
        frames.read.side_effect = [(True, frame), (True, foreground), (True, frame)]
        keys = [ord("B"), ord(" "), ord("M"), ord("O"), ord("D"), ord("P"),
                ord("S"), ord("R"), ord("Q")]

        with TemporaryDirectory() as directory:
            root = Path(directory)
            truth = root / "corners.json"
            truth.write_text(json.dumps({"0": (SCENE + [2, 0]).tolist()}), encoding="utf-8")
            metrics = root / "metrics.json"
            args = ["--source", "0", "--words", str(ROOT / "words.txt"),
                    "--snapshots", str(root / "snapshots"), "--metrics", str(metrics),
                    "--corner-truth", str(truth), "--mirror", "--display-width", "0"]
            original = frame.copy()
            with (
                patch.object(app, "LiveSolver", return_value=solver),
                patch.object(app, "VideoSource") as source,
                patch.object(app, "render_hud", wraps=app.render_hud) as hud,
                patch.object(app, "_draw_debug", wraps=app._draw_debug) as debug,
                patch.object(cv2, "namedWindow"),
                patch.object(cv2, "imshow") as show,
                patch.object(cv2, "waitKey", side_effect=keys),
                patch.object(cv2, "getWindowProperty", return_value=1),
                patch.object(cv2, "destroyAllWindows") as close,
            ):
                source.return_value.__enter__.return_value = frames
                self.assertEqual(app.main(args), 0)
                close.assert_called_once()
            solver.reset.assert_called_once()
            self.assertEqual(frames.read.call_count, 3)
            self.assertEqual(solver.process_frame.call_count, 3)
            np.testing.assert_array_equal(frame, original)
            np.testing.assert_array_equal(show.call_args_list[0].args[1][:, :1280], frame[:, ::-1])
            self.assertTrue(any(call.kwargs["config"].paused for call in hud.call_args_list))
            self.assertFalse(hud.call_args.kwargs["reference_available"])
            self.assertFalse(hud.call_args.kwargs["config"].protection)
            self.assertFalse(hud.call_args.kwargs["config"].smoothing)
            self.assertTrue(debug.called)
            np.testing.assert_array_equal(hud.call_args_list[0].args[0], frame[:, ::-1])

            summary = json.loads(metrics.read_text(encoding="utf-8"))
            self.assertEqual(summary["protected_frames"], 1)
            self.assertEqual(summary["corner_measured_frames"], 1)
            self.assertAlmostEqual(summary["median_corner_reprojection_error_px"], 2.0, places=5)
            snapshots = list((root / "snapshots").glob("*_metadata.json"))
            self.assertEqual(len(snapshots), 1)
            metadata = json.loads(snapshots[0].read_text(encoding="utf-8"))
            self.assertEqual(metadata["frame_id"], 1)
            self.assertEqual(len(list((root / "snapshots").glob("*.png"))), 2)


if __name__ == "__main__":
    unittest.main()
