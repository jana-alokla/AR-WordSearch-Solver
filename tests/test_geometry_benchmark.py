import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from ar_wordsearch.geometry_benchmark import (
    GeometryBenchmark,
    _corner_error,
    _corner_errors,
    pinhole_homography,
    projected_cell_pitch,
    render_projected_board,
)


ROOT = Path(__file__).resolve().parents[1]


class TestGeometryBenchmark(unittest.TestCase):
    def test_pinhole_fronto_parallel_projection_has_requested_pitch(self):
        size = 800
        homography, corners = pinhole_homography(
            (size, size),
            cell_size_px=80,
            projected_cell_pitch_px=20,
            frame_size_wh=(1280, 960),
        )
        pitch = projected_cell_pitch(homography, 10, 10, 80)

        self.assertAlmostEqual(pitch, 20.0, delta=0.1)
        np.testing.assert_allclose(
            corners,
            [
                [540.125, 380.125], [739.875, 380.125],
                [739.875, 579.875], [540.125, 579.875],
            ],
            atol=0.1,
        )

    def test_physical_tilt_foreshortens_the_corresponding_axis(self):
        kwargs = dict(
            board_shape_hw=(800, 800),
            cell_size_px=80,
            projected_cell_pitch_px=30,
            frame_size_wh=(1280, 960),
        )
        horizontal, _ = pinhole_homography(
            **kwargs, tilt_axis="horizontal", tilt_deg=60,
        )
        vertical, _ = pinhole_homography(
            **kwargs, tilt_axis="vertical", tilt_deg=60,
        )
        center = np.array([[400.0, 400.0]])
        x_neighbor = np.array([[480.0, 400.0]])
        y_neighbor = np.array([[400.0, 480.0]])
        horizontal_y_pitch = np.linalg.norm(
            cv2.perspectiveTransform(y_neighbor[:, None, :], horizontal)[0, 0]
            - cv2.perspectiveTransform(center[:, None, :], horizontal)[0, 0]
        )
        vertical_x_pitch = np.linalg.norm(
            cv2.perspectiveTransform(x_neighbor[:, None, :], vertical)[0, 0]
            - cv2.perspectiveTransform(center[:, None, :], vertical)[0, 0]
        )
        self.assertLess(horizontal_y_pitch, 20.0)
        self.assertLess(vertical_x_pitch, 20.0)

    def test_projected_board_preserves_known_transform_and_canvas(self):
        board = np.full((800, 800, 3), 255, dtype=np.uint8)
        frame, corners, pitch, homography = render_projected_board(
            board,
            rows=10,
            cols=10,
            cell_size_px=80,
            projected_pitch_px=24,
            rotation_deg=37,
            tilt_axis="vertical",
            tilt_deg=25,
            frame_size_wh=(1280, 960),
        )

        self.assertEqual(frame.shape, (960, 1280, 3))
        self.assertEqual(corners.shape, (4, 2))
        self.assertGreater(pitch, 0)
        source_corners = np.float32([[0, 0], [799, 0], [799, 799], [0, 799]])
        projected = cv2.perspectiveTransform(
            source_corners.reshape(-1, 1, 2), homography,
        ).reshape(-1, 2)
        np.testing.assert_allclose(projected, corners, atol=1e-3)

    def test_corner_error_is_independent_of_cyclic_start_and_winding(self):
        expected = np.float64([[2, 2], [12, 2], [12, 12], [2, 12]])
        actual = np.roll(expected[::-1] + [1, -2], 2, axis=0)
        self.assertAlmostEqual(_corner_error(expected, actual), np.sqrt(5), places=5)

    def test_corner_error_array_preserves_per_corner_diagnostics(self):
        expected = np.float64([[2, 2], [12, 2], [12, 12], [2, 12]])
        actual = expected + [[1, 0], [0, 2], [-3, 0], [0, -4]]
        errors = _corner_errors(expected, actual)
        np.testing.assert_allclose(errors, [1, 2, 3, 4], atol=1e-8)

    def test_rotation_sweep_uses_solver_and_exports_results(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            benchmark = GeometryBenchmark(
                examples=(ROOT / "examples" / "example_1.png",),
                output_dir=output,
            )
            result = benchmark.run(
                "rotation",
                rotation_angles=(0,),
                pitches=(32,),
                tilt_angles=(0,),
            )

            example = result["examples"]["example_1"]
            self.assertEqual(example["runs"], 1)
            self.assertEqual(example["accepted_runs"], 1)
            row = example["rotation_acceptance_by_angle"][0]
            self.assertTrue(row["accepted"])
            self.assertGreaterEqual(row["letter_accuracy"], 0.95)
            self.assertTrue((output / "rotation_results.csv").is_file())
            self.assertTrue((output / "rotation_summary.json").is_file())
            self.assertTrue((output / "images" / "rotation_example_1_success.png").is_file())
            with (output / "rotation_results.csv").open(
                newline="", encoding="utf-8",
            ) as file:
                csv_rows = list(csv.DictReader(file))
            self.assertEqual(len(csv_rows), 1)
            self.assertTrue(csv_rows[0]["ground_truth_homography"])
            self.assertTrue(csv_rows[0]["actual_source_cell_pitch_px"])
            saved = json.loads((output / "rotation_summary.json").read_text())
            self.assertTrue(saved["synthetic_only"])

    def test_separate_modes_are_validated(self):
        with TemporaryDirectory() as temporary:
            benchmark = GeometryBenchmark(
                examples=(ROOT / "examples" / "example_1.png",),
                output_dir=Path(temporary),
            )
            with self.assertRaises(ValueError):
                benchmark.run("unknown")

    def test_tracker_sequence_reports_tracking_only_ground_truth_metrics(self):
        with TemporaryDirectory() as temporary:
            benchmark = GeometryBenchmark(
                examples=(ROOT / "examples" / "example_1.png",),
                output_dir=Path(temporary),
            )
            board = benchmark._boards["example_1"]
            frames, corners, pitches = [], [], []
            for angle in (0, 5, 10):
                frame, gt_corners, pitch, _ = render_projected_board(
                    board["board"],
                    rows=board["rows"],
                    cols=board["cols"],
                    cell_size_px=board["cell_size"],
                    projected_pitch_px=32.0,
                    rotation_deg=angle,
                )
                frames.append(frame)
                corners.append(gt_corners)
                pitches.append(pitch)
            rows, summary = benchmark._track_sequence(
                "example_1", "test_rotation", frames, corners, pitches, board,
            )

        self.assertEqual(len(rows), 3)
        self.assertEqual(summary["updates"], 2)
        self.assertEqual(summary["successful_updates"], 2)
        self.assertEqual(summary["tracking_failures"], 0)
        self.assertIsNotNone(summary["maximum_corner_error_px"])
        self.assertIsNotNone(summary["maximum_accumulated_drift_px"])
        self.assertEqual(rows[1]["mode"], "tracking")
        self.assertTrue(rows[1]["ground_truth_corner_error_px"] < 3.0)


if __name__ == "__main__":
    unittest.main()
