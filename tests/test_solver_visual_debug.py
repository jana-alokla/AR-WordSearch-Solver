import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ar_wordsearch.solver_visual_debug import EXACT, SUBSTITUTION, TOLERANT, render_diagnostic


class TestSolverVisualDebug(unittest.TestCase):
    def test_draws_reported_paths_substitution_and_status_on_input_raster(self):
        frame = np.full((300, 360, 3), 255, np.uint8)
        exact_points = [[22, 38], [52, 38]]
        tolerant_points = [[22, 89], [52, 89], [82, 89], [112, 89]]
        report = {
            "image_size_wh": [360, 300],
            "orientation": {"selected_cw": 270},
            "grid": {"rows": 2, "cols": 4, "cell_size_px": 30},
            "transforms": {
                "refined_corners_image_xy": [[10, 10], [132, 10], [132, 105], [10, 105]],
                "warped_to_original": np.eye(3).tolist(),
            },
            "words": [
                {"word": "ON", "status": "FOUND", "matches": [{
                    "cells": [[0, 0], [0, 1]], "image_points": exact_points, "substitutions": [],
                }]},
                {"word": "EDGE", "status": "FOUND_WITH_UNCERTAINTY", "matches": [{
                    "cells": [[1, 0], [1, 1], [1, 2], [1, 3]], "image_points": tolerant_points,
                    "substitutions": [{"cell": [1, 1], "recognized": "O", "selected": "D", "candidate_rank": 2}],
                }]},
                {"word": "ROBOT", "status": "NOT_FOUND", "matches": []},
            ],
        }
        with (
            patch.object(cv2, "polylines", wraps=cv2.polylines) as polylines,
            patch.object(cv2, "drawMarker", wraps=cv2.drawMarker) as marker,
            patch.object(cv2, "putText", wraps=cv2.putText) as put_text,
        ):
            image = render_diagnostic(frame, report, input_rotation=90)

        boundary, exact, tolerant = (call.args for call in polylines.call_args_list)
        self.assertTrue(boundary[2])
        np.testing.assert_array_equal(exact[1][0], exact_points)
        np.testing.assert_array_equal(tolerant[1][0], tolerant_points)
        self.assertEqual((exact[3], tolerant[3]), (EXACT, TOLERANT))
        marker.assert_called_once()
        np.testing.assert_array_equal(marker.call_args.args[1], tolerant_points[1])
        self.assertEqual(marker.call_args.args[2:4], (SUBSTITUTION, cv2.MARKER_DIAMOND))
        texts = [call.args[1] for call in put_text.call_args_list]
        self.assertIn("EDGE", texts)
        self.assertIn("EDGE: FOUND WITH UNCERTAINTY  |  O -> D (rank 2)", texts)
        self.assertIn("ROBOT: NOT FOUND", texts)
        self.assertIn("Input: 90 deg CW  |  Selected correction: 270 deg CW", texts)
        self.assertEqual(frame.min(), 255)
        self.assertTrue((image[38, 35] < 255).any())
