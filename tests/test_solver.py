import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ar_wordsearch.grid_size import GridSizeResult
from ar_wordsearch.letter_evaluation import load_truth
from ar_wordsearch.letter_reader import Candidate, LetterReading
from ar_wordsearch.solver import solve_image
from ar_wordsearch.tolerant_search import tolerant_paths
from ar_wordsearch.word_search import load_words, search_words


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
WORDS = ROOT / "words.txt"
CW_FLAGS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def rotate_input(frame, angle):
    return cv2.rotate(frame, CW_FLAGS[angle]) if angle else frame


def reading(letter, score=.96):
    return LetterReading(letter, score, (Candidate(letter, score),))


def word_item(report, word):
    return next(item for item in report["words"] if item["word"] == word)


def project(points, matrix):
    return cv2.perspectiveTransform(
        np.asarray(points, dtype=np.float64).reshape(-1, 1, 2), np.asarray(matrix)
    ).reshape(-1, 2)


class TestSolver(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.words = self.temp / "words.txt"
        self.out = self.temp / "out"
        self.words.write_text("TEST\nEDGE\nROBOT\n", encoding="utf-8")
        self.frame = np.full((128, 176, 3), 255, np.uint8)
        self.quad = np.float32([[24, 15], [136, 24], [145, 105], [16, 94]])
        self.rows, self.cols, self.cell_size = 4, 6, 16
        h, w = self.rows * self.cell_size, self.cols * self.cell_size
        rect = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        self.reference_inverse = cv2.getPerspectiveTransform(rect, self.quad)
        forward = cv2.getPerspectiveTransform(self.quad, rect)
        self.grid = GridSizeResult(
            self.rows, self.cols, self.cell_size, None, None, None, 1.,
            cv2.warpPerspective(self.frame, forward, (w, h)),
            forward, np.linalg.inv(forward),
        )
        self.uncertain_edge = [
            reading("E"), LetterReading("O", .88, (Candidate("O", .88), Candidate("D", .86))),
            reading("G"), reading("E"),
        ]

    def scripted_solve(self, patterns, *, out=None):
        trial_readings = {}
        for angle in (0, 90, 180, 270):
            rows, cols = (self.cols, self.rows) if angle in (90, 270) else (self.rows, self.cols)
            cells = [[reading("Z", .99) for _ in range(cols)] for _ in range(rows)]
            for row, pattern in patterns.get(angle, {}).items():
                cells[row][:len(pattern)] = [
                    reading(letter) if isinstance(letter, str) else letter for letter in pattern
                ]
            trial_readings[angle] = tuple(tuple(row) for row in cells)
        with (
            patch("ar_wordsearch.solver.detect_grid", return_value=self.quad),
            patch("ar_wordsearch.solver.rectify_square_cells", return_value=self.grid),
            patch("ar_wordsearch.orientation.FeatureLetterReader") as reader,
        ):
            reader.return_value.read_grid.side_effect = list(trial_readings.values())
            report = solve_image(self.frame, self.words, out)
            self.assertEqual(reader.return_value.read_grid.call_count, 4)
        return report, trial_readings

    def test_valid_image_and_json_schema(self):
        source = self.temp / "صورة.png"
        source.write_bytes((EXAMPLES / "example_1.png").read_bytes())
        report = solve_image(source, WORDS, self.out)
        self.assertEqual(report["status"], "success", report["error"])
        data = json.loads((self.out / "solver_result.json").read_text(encoding="utf-8"))
        self.assertEqual(data, report)
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(data["source"], str(source))
        self.assertIsNone(data["error"])
        self.assertEqual((data["grid"]["rows"], data["grid"]["cols"]), (10, 10))
        self.assertTrue(all(len(row) == 10 for row in data["grid"]["recognized_matrix"]))
        self.assertEqual(data["orientation"]["selected_cw"], 0)
        self.assertEqual(len(data["orientation"]["trials"]), 4)
        self.assertEqual(data["transforms"]["cell_index_base"], 0)
        self.assertEqual(data["transforms"]["pixel_coordinate_order"], "x,y")
        self.assertEqual(data["summary"], {
            "exact": 8, "tolerant": 0, "not_found": 1, "ambiguous": 0, "unresolved": 0,
        })
        self.assertEqual(set(data["timings_ms"]), {
            "image_loading", "word_loading", "preprocessing", "grid_detection", "perspective",
            "grid_size", "cell_mapping", "orientation", "letter_recognition", "exact_search",
            "tolerant_search", "result_generation", "total",
        })
        timings = data["timings_ms"]
        self.assertTrue(all(ms >= 0 for ms in timings.values()))
        self.assertGreaterEqual(timings["total"], sum(ms for key, ms in timings.items() if key != "total"))

    def test_invalid_images(self):
        corrupt = self.temp / "corrupt.png"
        corrupt.write_bytes(b"not an image")
        for source in (corrupt, self.temp / "missing.png", self.frame[:, :, 0]):
            with self.subTest(source=type(source).__name__, path=str(source) if isinstance(source, Path) else ""):
                report = solve_image(source, self.words, self.out)
                self.assertEqual(report["status"], "error")
                self.assertEqual(report["error"]["code"], "invalid_image")
                self.assertIsNone(report["timings_ms"]["preprocessing"])
                self.assertEqual(json.loads((self.out / "solver_result.json").read_text()), report)

    def test_file_coordinates_keep_encoded_axes_with_exif_rotation(self):
        success, encoded = cv2.imencode(".jpg", self.frame)
        self.assertTrue(success)
        jpeg = encoded.tobytes()
        # EXIF orientation 6 asks a viewer to rotate the encoded raster 90° CW.
        tiff = b"II" + struct.pack("<HIHHHIH2xI", 42, 8, 1, 0x0112, 3, 1, 6, 0)
        exif = b"Exif\0\0" + tiff
        jpeg = jpeg[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + jpeg[2:]
        source = self.temp / "exif.jpg"
        source.write_bytes(jpeg)
        self.assertEqual(cv2.imread(str(source)).shape[:2], self.frame.shape[:2][::-1])
        report = solve_image(source, self.words)
        self.assertEqual(report["image_size_wh"], [self.frame.shape[1], self.frame.shape[0]])

    def test_missing_words_file(self):
        report = solve_image(self.frame, self.temp / "missing.txt")
        self.assertEqual(report["error"]["code"], "invalid_words")
        self.assertEqual(report["error"]["stage"], "word_loading")
        self.assertEqual(report["words"], [])

    def test_empty_and_malformed_word_lists(self):
        for text in (" \n", "WORD-1\n"):
            with self.subTest(text=text):
                self.words.write_text(text, encoding="utf-8")
                self.assertEqual(solve_image(self.frame, self.words)["error"]["code"], "invalid_words")

    def test_grid_detection_failure(self):
        report = solve_image(self.frame, self.words)
        self.assertEqual(report["status"], "error")
        self.assertEqual(report["error"]["code"], "grid_not_found")
        self.assertIsNone(report["timings_ms"]["perspective"])
        self.assertIsNone(report["grid"])

    def test_grid_size_failure(self):
        with (
            patch("ar_wordsearch.solver.detect_grid", return_value=self.quad),
            patch("ar_wordsearch.solver.rectify_square_cells", return_value=None),
        ):
            report = solve_image(self.frame, self.words)
        self.assertEqual(report["error"]["code"], "grid_size_uncertain")
        self.assertIsNone(report["timings_ms"]["cell_mapping"])

    def test_unresolved_orientation_with_tie_or_no_evidence(self):
        for patterns, tied, reason in (
            ({0: {0: "TEST"}, 90: {0: [reading(c, .98) for c in "TEST"]}}, [0, 90], "exact_word_count_tie"),
            ({}, [0, 90, 180, 270], "no_exact_word_evidence"),
        ):
            with self.subTest(reason=reason):
                report, _ = self.scripted_solve(patterns, out=self.out)
                self.assertEqual(report["status"], "orientation_ambiguous")
                self.assertIsNone(report["orientation"]["selected_cw"])
                self.assertFalse(report["orientation"]["resolved"])
                self.assertEqual(report["orientation"]["tied_angles_cw"], tied)
                self.assertEqual(report["orientation"]["reason"], reason)
                self.assertIsNone(report["grid"]["recognized_matrix"])
                self.assertIsNone(report["transforms"])
                self.assertIsNone(report["timings_ms"]["tolerant_search"])
                self.assertEqual(report["summary"]["unresolved"], 3)
                self.assertTrue(all(w["status"] == "ORIENTATION_UNRESOLVED" and not w["matches"]
                                    for w in report["words"]))

    def test_exact_only_skips_tolerance_and_keeps_multiple_paths(self):
        self.words.write_text("TEST\n", encoding="utf-8")
        report, _ = self.scripted_solve({0: {0: "TEST", 2: "TEST"}})
        word = word_item(report, "TEST")
        self.assertEqual((word["status"], word["method"]), ("FOUND", "EXACT"))
        self.assertEqual([m["start"] for m in word["matches"]], [[0, 0], [2, 0]])
        self.assertIsNone(report["timings_ms"]["tolerant_search"])

    def test_tolerant_and_missing_word_preserve_matrix_and_reuse_exact(self):
        frame_before = self.frame.copy()
        with patch("ar_wordsearch.tolerant_search.search_words", side_effect=AssertionError("Repeated exact search")):
            report, trials = self.scripted_solve({0: {0: "TEST", 2: self.uncertain_edge}})
        match, = word_item(report, "EDGE")["matches"]
        sub, = match["substitutions"]
        self.assertEqual(word_item(report, "EDGE")["status"], "FOUND_WITH_UNCERTAINTY")
        self.assertEqual(word_item(report, "EDGE")["method"], "TOLERANT")
        self.assertEqual((sub["cell"], sub["recognized"], sub["selected"], sub["candidate_rank"]),
                         ([2, 1], "O", "D", 2))
        self.assertAlmostEqual(sub["score_gap"], .02)
        self.assertEqual(word_item(report, "ROBOT")["status"], "NOT_FOUND")
        self.assertEqual(report["grid"]["recognized_matrix"], [[cell.letter for cell in row] for row in trials[0]])
        self.assertEqual(report["grid"]["recognized_matrix"][2][1], "O")
        np.testing.assert_array_equal(self.frame, frame_before)

    def test_exact_path_takes_priority_over_tolerant_path(self):
        with patch("ar_wordsearch.tolerant_search.tolerant_paths", wraps=tolerant_paths) as paths:
            report, _ = self.scripted_solve({0: {0: "TEST", 1: "EDGE", 3: self.uncertain_edge}})
        word = word_item(report, "EDGE")
        match, = word["matches"]
        self.assertEqual((word["status"], word["method"], match["start"]), ("FOUND", "EXACT", [1, 0]))
        self.assertEqual(match["substitutions"], [])
        self.assertEqual([call.args[1] for call in paths.call_args_list], ["ROBOT"])

    def test_ambiguous_tolerant_paths_have_no_geometry(self):
        report, _ = self.scripted_solve({0: {0: "TEST", 1: self.uncertain_edge, 3: self.uncertain_edge}})
        word = word_item(report, "EDGE")
        self.assertEqual(word["status"], "AMBIGUOUS")
        self.assertEqual(word["rejected_paths"], 2)
        self.assertEqual(word["matches"], [])
        self.assertEqual(report["summary"]["ambiguous"], 1)
        self.assertEqual(report["summary"]["tolerant"], 0)

    def test_word_path_coordinates_and_homography_roundtrip(self):
        labels = np.arange(self.rows * self.cols, dtype=np.uint8).reshape(self.rows, self.cols)
        for angle in (0, 90, 180, 270):
            with self.subTest(angle=angle):
                report, _ = self.scripted_solve({angle: {1: "TEST"}})
                self.assertEqual(report["orientation"]["selected_cw"], angle)
                match, = word_item(report, "TEST")["matches"]
                self.assertEqual(match["cells"], [[1, c] for c in range(4)])
                self.assertEqual(match["direction"], [0, 1])
                rotated_labels = rotate_input(labels, angle)
                expected_image_points = []
                expected_warped_points = []
                offset = (self.cell_size - 1) / 2
                for r, c in match["cells"]:
                    base_r, base_c = divmod(int(rotated_labels[r, c]), self.cols)
                    expected_image_points.append((base_c * self.cell_size + offset, base_r * self.cell_size + offset))
                    expected_warped_points.append((c * self.cell_size + offset, r * self.cell_size + offset))
                expected_image_points = project(expected_image_points, self.reference_inverse)
                np.testing.assert_allclose(match["image_points"], expected_image_points, atol=1e-7)
                np.testing.assert_allclose(match["warped_points"], expected_warped_points, atol=1e-7)
                transforms = report["transforms"]
                self.assertEqual(transforms["warped_size_wh"],
                                 [rotated_labels.shape[1] * self.cell_size, rotated_labels.shape[0] * self.cell_size])
                warped = project(match["image_points"], transforms["original_to_warped"])
                np.testing.assert_allclose(warped, expected_warped_points, atol=1e-7)
                np.testing.assert_allclose(project(warped, transforms["warped_to_original"]),
                                           expected_image_points, atol=1e-7)

    def test_output_errors_and_input_protection(self):
        self.out.write_text("occupied", encoding="utf-8")
        report = solve_image(self.frame, self.words, self.out)
        self.assertEqual(report["error"]["code"], "output_write_failed")
        self.assertIn("grid_not_found", report["error"]["message"])
        self.assertEqual(self.out.read_text(encoding="utf-8"), "occupied")
        same_as_output = self.temp / "solver_result.json"
        same_as_output.write_text("TEST\n", encoding="utf-8")
        report = solve_image(self.frame, same_as_output, self.temp)
        self.assertEqual(report["error"]["code"], "output_write_failed")
        self.assertEqual(same_as_output.read_text(encoding="utf-8"), "TEST\n")


class TestSolverRegression(unittest.TestCase):
    def test_two_examples_at_four_full_image_rotations(self):
        totals = dict.fromkeys(("exact", "tolerant", "not_found", "ambiguous", "unresolved"), 0)
        words = load_words(WORDS)
        with TemporaryDirectory() as temp:
            for image_name, size in (("example_1.png", 10), ("example_2.jpg", 12)):
                source = EXAMPLES / image_name
                frame = cv2.imread(str(source))
                truth = load_truth(ROOT / "experiments" / "t3_ground_truth" / (source.stem + ".txt"))
                expected = {word.word: {m.cells for m in word.matches} for word in search_words(truth, words)}
                upright_paths = {}
                for angle in (0, 90, 180, 270):
                    with self.subTest(image=image_name, clockwise_input=angle):
                        rotated = rotate_input(frame, angle)
                        rotated_source = source
                        if angle:
                            rotated_source = Path(temp) / f"{source.stem}_{angle}.png"
                            self.assertTrue(cv2.imwrite(str(rotated_source), rotated))
                        report = solve_image(rotated_source, WORDS, Path(temp) / source.stem / str(angle))
                        self.assertEqual(report["status"], "success", report["error"])
                        self.assertEqual(report["orientation"]["selected_cw"], (-angle) % 360)
                        self.assertEqual(report["image_size_wh"], [rotated.shape[1], rotated.shape[0]])
                        self.assertEqual((report["grid"]["rows"], report["grid"]["cols"]), (size, size))
                        self.assertEqual(word_item(report, "ROBOT")["status"], "NOT_FOUND")
                        recovered = size == 12 and angle in (90, 270)
                        edge = word_item(report, "EDGE")
                        self.assertEqual(edge["status"], "FOUND_WITH_UNCERTAINTY" if recovered else "FOUND")
                        self.assertEqual(report["summary"]["exact"], 7 if recovered else 8)
                        if recovered:
                            sub, = edge["matches"][0]["substitutions"]
                            self.assertEqual((sub["recognized"], sub["selected"], sub["candidate_rank"]), ("O", "D", 2))
                            self.assertAlmostEqual(sub["score_gap"], {90: .0188, 270: .0180}[angle], delta=.001)
                        self.check_paths(report, expected)
                        self.check_input_rotation(report, upright_paths, angle, frame.shape[:2])
                        for key in totals:
                            totals[key] += report["summary"][key]
        self.assertEqual(totals, {"exact": 62, "tolerant": 2, "not_found": 8, "ambiguous": 0, "unresolved": 0})

    def check_paths(self, report, expected):
        width, height = report["image_size_wh"]
        transforms = report["transforms"]
        for word in report["words"]:
            self.assertEqual({tuple(map(tuple, m["cells"])) for m in word["matches"]}, expected[word["word"]])
            for match in word["matches"]:
                image_points = np.asarray(match["image_points"])
                self.assertTrue(((image_points >= 0) & (image_points < [width, height])).all())
                warped = project(image_points, transforms["original_to_warped"])
                np.testing.assert_allclose(warped, match["warped_points"], atol=1e-6)
                np.testing.assert_allclose(
                    project(warped, transforms["warped_to_original"]), image_points, atol=1e-6
                )

    def check_input_rotation(self, report, upright_paths, angle, upright_shape):
        height, width = upright_shape
        for word in report["words"]:
            for match in word["matches"]:
                key = word["word"], tuple(map(tuple, match["cells"]))
                points = np.asarray(match["image_points"])
                if angle == 0:
                    upright_paths[key] = points
                    continue
                upright = upright_paths[key]
                x, y = upright.T
                expected = {
                    90: (height - 1 - y, x), 180: (width - 1 - x, height - 1 - y), 270: (y, width - 1 - x),
                }[angle]
                drift = np.linalg.norm(points - np.column_stack(expected), axis=1)
                # Grid detection is repeated for each image, so corners can shift.
                half_step = np.linalg.norm(np.diff(upright, axis=0), axis=1).min() / 2
                self.assertLess(float(drift.max()), float(half_step), key)


if __name__ == "__main__":
    unittest.main()
