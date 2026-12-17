from pathlib import Path
import tempfile
import unittest

import numpy as np

from ar_wordsearch.robustness_benchmark import (
    DEFAULT_EXAMPLES,
    LIGHTING_CONDITIONS,
    RobustnessBenchmark,
    apply_lighting_condition,
    build_occlusion_mask,
    measure_occlusion,
)


class RobustnessBenchmarkTests(unittest.TestCase):
    def test_lighting_conditions_are_deterministic_and_do_not_mutate_input(self):
        image = np.full((180, 240, 3), 190, dtype=np.uint8)
        image[30:150, 70:78] = 15
        original = image.copy()
        for condition in LIGHTING_CONDITIONS:
            with self.subTest(condition=condition):
                first = apply_lighting_condition(image, condition)
                second = apply_lighting_condition(image, condition)
                self.assertEqual(first.shape, image.shape)
                self.assertEqual(first.dtype, np.uint8)
                np.testing.assert_array_equal(first, second)
                np.testing.assert_array_equal(image, original)

    def test_occlusion_masks_meet_area_targets_for_supported_grid_sizes(self):
        for grid_size in (8, 10, 12, 16):
            for fraction in (0.10, 0.15, 0.25, 0.35):
                for arrangement in ("contiguous", "distributed"):
                    for texture in ("hand", "pen"):
                        with self.subTest(
                            size=grid_size, fraction=fraction,
                            arrangement=arrangement, texture=texture,
                        ):
                            mask = build_occlusion_mask(
                                grid_size, grid_size, 40, fraction,
                                arrangement=arrangement, texture=texture,
                            )
                            measured = measure_occlusion(mask, grid_size, grid_size)
                            self.assertLessEqual(
                                abs(measured["occluded_area_fraction"] - fraction),
                                0.025,
                            )
                            self.assertGreater(measured["affected_cell_fraction"], 0)

    def test_occlusion_masks_are_repeatable_and_validation_is_explicit(self):
        first = build_occlusion_mask(10, 10, 32, 0.25, texture="hand")
        second = build_occlusion_mask(10, 10, 32, 0.25, texture="hand")
        np.testing.assert_array_equal(first, second)
        with self.assertRaises(ValueError):
            build_occlusion_mask(10, 10, 32, 1.0)
        with self.assertRaises(ValueError):
            measure_occlusion(np.zeros((10, 10), dtype=np.uint8), 0, 10)

    def test_moving_pen_occlusion_fails_safely_instead_of_publishing_drift(self):
        with tempfile.TemporaryDirectory() as output:
            benchmark = RobustnessBenchmark(
                examples=(DEFAULT_EXAMPLES[0],),
                output_dir=Path(output),
            )
            board = benchmark.boards["example_1"]
            records, summary = benchmark._run_occlusion_sequence(
                "example_1", board, "35_distributed_pen_moving",
                0.35, "distributed", "pen", True, False,
            )

        valid_errors = [
            row["ground_truth_corner_error_px"] for row in records
            if row["tracking_valid"] and row["ground_truth_corner_error_px"] is not None
        ]
        self.assertTrue(summary["initial_detection_success"])
        self.assertGreater(summary["tracking_failures"], 0)
        self.assertLess(max(valid_errors), 10.0)
        self.assertEqual(summary["reacquisition_latency_after_removal_frames"], 1)


if __name__ == "__main__":
    unittest.main()
