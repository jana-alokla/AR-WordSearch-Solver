import unittest
from dataclasses import replace

import numpy as np

from ar_wordsearch.live_solver import LiveFrameResult
from ar_wordsearch.overlay import CanonicalOverlayRenderer, OverlayConfig
from ar_wordsearch.result_cache import CanonicalWordPath
from ar_wordsearch.state_machine import SolverState
from ar_wordsearch.temporal import TemporalQualityGate
from ar_wordsearch.tolerant_search import SearchResult
from ar_wordsearch.word_search import DIRECTIONS


def word_path(word, start, direction, status="exact"):
    row, col = start
    dr, dc = direction
    cells = tuple((row + i * dr, col + i * dc) for i in range(len(word)))
    return CanonicalWordPath(word, status, start, direction, cells)


ACROSS = word_path("CATS", (2, 1), (0, 1))
DOWN = word_path("BAT", (1, 2), (1, 0))


def frame_result(*paths, rows=5, cols=7, size=31):
    return LiveFrameResult(
        frame_id=10, state=SolverState.TRACK, status="track", message="",
        image_width=1280, image_height=720, board_corners_xy=None,
        feature_points_xy=np.array([[10., 20.]]), tracking_result=None,
        quality_result=None, voting_result=None, matrix_commit_result=None,
        raw_letter_readings=None, raw_letter_matrix=None, consensus_matrix=None,
        committed_matrix=None, cache_result=None, replacement_result=None,
        replacement_status="NO_REFERENCE", replacement_suspected=False,
        replacement_confirmed=False, orientation_resolved=True, orientation_angle=90,
        orientation_reason=None, recognized_matrix=None, canonical_paths=paths,
        search_results=tuple(SearchResult(p.word, p.status) for p in paths),
        results_trusted=True, frame_to_board_homography=np.eye(3),
        board_to_frame_homography=np.eye(3), detection_attempted=False,
        detection_succeeded=None, reanchor_accepted=None, stage_timings_ms={},
        metrics={}, puzzle_generation=1, tracking_valid=True, canonical_rows=rows,
        canonical_cols=cols, canonical_cell_size_px=size, canonical_board_width_px=cols * size,
        canonical_board_height_px=rows * size, result_revision=4,
    )


class TestCanonicalDrawing(unittest.TestCase):
    def setUp(self):
        self.renderer = CanonicalOverlayRenderer()

    def test_all_eight_directions_on_rectangular_board(self):
        for direction in DIRECTIONS:
            with self.subTest(direction=direction):
                path = word_path("CAT", (2, 3), direction)
                image = self.renderer.render(frame_result(path))
                self.assertEqual(image.shape, (155, 217, 4))
                self.assertEqual(image.dtype, np.uint8)
                centers = image[15::31, 15::31, 3]
                self.assertEqual(set(zip(*np.nonzero(centers))), set(path.cells))
                for (r, c), (rr, cc) in zip(path.cells, path.cells[1:]):
                    self.assertGreater(image[(r + rr + 1) * 31 // 2, (c + cc + 1) * 31 // 2, 3], 0)

    def test_single_letter_center_includes_half_pixel_for_even_sizes(self):
        for size in (31, 32):
            with self.subTest(size=size):
                path = word_path("X", (1, 5), (0, 0))
                image = self.renderer.render(frame_result(path, size=size))
                alpha = image[:, :, 3]
                y, x = np.indices(alpha.shape)
                offset = (size - 1) / 2
                self.assertAlmostEqual(np.average(x, weights=alpha), 5 * size + offset, delta=.1)
                self.assertAlmostEqual(np.average(y, weights=alpha), size + offset, delta=.1)

    def test_transparent_background_and_premultiplied_color_including_edges(self):
        result = frame_result(ACROSS)
        full = self.renderer.render(result, OverlayConfig(opacity=1))
        image = self.renderer.render(result, OverlayConfig(opacity=.4))
        alpha = image[:, :, 3]
        self.assertEqual(alpha[77, 77], 102)
        self.assertTrue(np.all(image[:31] == 0))
        self.assertTrue(np.any((alpha > 0) & (alpha < 102)))
        bgr = full[77, 77, :3].astype(float)
        self.assertGreater(bgr.max(), 200)
        np.testing.assert_allclose(image[:, :, :3], alpha[:, :, None] * bgr / 255, atol=.51)
        self.assertFalse(self.renderer.render(result, OverlayConfig(opacity=0)).any())

    def test_deterministic_word_colors_independent_of_order_and_generation(self):
        result = frame_result(ACROSS, DOWN)
        first = self.renderer.render(result)
        rebuilt = self.renderer.render(replace(frame_result(DOWN, ACROSS), puzzle_generation=2))
        self.assertFalse(np.array_equal(first[77, 46], first[46, 77]))
        for y, x in ((77, 46), (46, 77)):
            np.testing.assert_array_equal(first[y, x], rebuilt[y, x])

    def test_uncertain_path_marks_each_cell_with_a_separate_dot(self):
        exact = self.renderer.render(frame_result(ACROSS))
        dotted = self.renderer.render(frame_result(replace(ACROSS, status="uncertain")))
        for col in range(1, 5):
            np.testing.assert_array_equal(dotted[77, 31 * col + 15], exact[77, 31 * col + 15])
        self.assertGreater(exact[77, 62, 3], 0)
        self.assertEqual(dotted[77, 62, 3], 0)

    def test_overlap_uses_source_over_in_supplied_order(self):
        image = self.renderer.render(frame_result(ACROSS, DOWN))
        bottom, top = image[77, 46].astype(float), image[46, 77].astype(float)
        expected = top + bottom * (1 - top[3] / 255)
        np.testing.assert_allclose(image[77, 77], expected, atol=.51)
        self.assertTrue(np.all(image[:, :, :3] <= image[:, :, 3:]))

    def test_caps_are_round_and_thickness_scales_with_cells(self):
        image = self.renderer.render(frame_result(ACROSS, size=41))
        # First center is (61, 102). The cap extends left, with clear corners.
        self.assertGreater(image[102, 51, 3], 0)
        self.assertEqual(image[92, 51, 3], 0)
        thin = self.renderer.render(frame_result(ACROSS, size=41),
                                    OverlayConfig(relative_thickness=.25))
        small = self.renderer.render(frame_result(ACROSS, size=21))
        width = np.count_nonzero(image[:, 102, 3])
        self.assertLess(np.count_nonzero(thin[:, 102, 3]), width)
        self.assertLess(np.count_nonzero(small[:, 52, 3]), width)


class TestOverlayLifecycle(unittest.TestCase):
    def setUp(self):
        self.renderer = CanonicalOverlayRenderer()
        self.result = frame_result(ACROSS)
        self.initial = self.renderer.render(self.result)
        self.assertIsNotNone(self.initial)

    def test_pose_and_rejected_observation_keep_same_raster(self):
        pose = np.array([[1., 0., 20.], [0., 1., 30.], [0., 0., 1.]])
        corners = np.float32([[0, 0], [216, 0], [216, 154], [0, 154]])
        quality = TemporalQualityGate().evaluate(
            corners, np.zeros((155, 217), np.uint8), tracking_valid=True, rows=5, cols=7,
        )
        self.assertFalse(quality.recognition_eligible)
        moved = replace(self.result, frame_id=11, board_to_frame_homography=pose,
                        frame_to_board_homography=np.linalg.inv(pose), quality_result=quality)
        self.assertIs(self.renderer.render(moved), self.initial)

    def test_generation_revision_geometry_and_config_each_trigger_rebuild(self):
        for changes in (dict(puzzle_generation=2), dict(result_revision=5),
                        dict(canonical_rows=6, canonical_board_height_px=186)):
            with self.subTest(changes=changes):
                before = self.renderer.render(self.result)
                changed = replace(self.result, **changes)
                after = self.renderer.render(changed)
                self.assertIsNotNone(after)
                self.assertIsNot(after, before)
                self.assertIs(self.renderer.render(changed), after)
        before = self.renderer.render(self.result)
        after = self.renderer.render(self.result, OverlayConfig(opacity=.6))
        self.assertIsNot(after, before)
        self.assertIs(self.renderer.render(self.result, OverlayConfig(opacity=.6)), after)

    def test_changed_paths_cannot_reuse_stale_pixels(self):
        changed = self.renderer.render(frame_result(DOWN))
        self.assertGreater(changed[46, 77, 3], 0)
        self.assertEqual(changed[77, 46, 3], 0)

    def test_multiple_occurrences_share_color_without_needing_projection(self):
        second = word_path("CATS", (4, 5), (0, -1))
        result = replace(self.result, canonical_paths=(ACROSS, second),
                         board_to_frame_homography=None, frame_to_board_homography=None)
        image = self.renderer.render(result)
        self.assertGreater(image[139, 170, 3], 0)
        np.testing.assert_array_equal(image[77, 46], image[139, 170])

    def test_trust_tracking_orientation_and_replacement_clear_before_lookup(self):
        for changes in (dict(tracking_valid=False), dict(results_trusted=False),
                        dict(orientation_resolved=False), dict(replacement_suspected=True),
                        dict(replacement_confirmed=True), dict(canonical_paths=())):
            with self.subTest(changes=changes):
                before = self.renderer.render(self.result)
                self.assertIsNone(self.renderer.render(replace(self.result, **changes)))
                restored = self.renderer.render(self.result)
                self.assertIsNot(restored, before)
                np.testing.assert_array_equal(restored, before)

    def test_invalid_or_inconsistent_geometry_and_identity(self):
        for field, value in (
            ("canonical_rows", None), ("canonical_cols", 0), ("canonical_rows", True),
            ("canonical_cell_size_px", -1), ("canonical_cell_size_px", 31.0),
            ("canonical_board_width_px", 218), ("canonical_board_height_px", 154),
            ("result_revision", -1), ("puzzle_generation", None),
        ):
            with self.subTest(field=field, value=value):
                self.assertIsNone(self.renderer.render(replace(self.result, **{field: value})))
        derived = replace(self.result, canonical_board_width_px=None,
                          canonical_board_height_px=None)
        self.assertEqual(self.renderer.render(derived).shape, (155, 217, 4))
        self.assertIsNone(self.renderer.render(frame_result(ACROSS, size=10**9)))

    def test_invalid_configuration(self):
        for field in ("opacity", "relative_thickness"):
            for value in (True, "1", -1, 1.01, np.inf, np.nan):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    OverlayConfig(**{field: value})
        with self.assertRaises(ValueError):
            OverlayConfig(relative_thickness=0)
        with self.assertRaises(TypeError):
            self.renderer.render(self.result, {})

    def test_invalid_path_rejects_entire_snapshot(self):
        for path in (
            word_path("ABC", (-1, 1), (1, 0)), word_path("ABC", (1, 5), (0, 1)),
            word_path("ABC", (3, 1), (1, 0)), word_path("ABC", (1, 1), (0, 2)),
            replace(ACROSS, start=(1, 1)), replace(ACROSS, cells=()),
            replace(ACROSS, cells=((2, 1), (3, 2), (2, 3), (2, 4))),
            replace(ACROSS, cells=((2, 1.0),) + ACROSS.cells[1:]),
            replace(ACROSS, cells=((2,),) + ACROSS.cells[1:]),
            replace(ACROSS, status="ambiguous"), replace(ACROSS, status="not_found"),
            replace(ACROSS, status="unknown"), replace(ACROSS, word="CAT"),
        ):
            with self.subTest(path=path):
                self.assertIsNone(self.renderer.render(frame_result(DOWN, path)))

    def test_incomplete_or_contradictory_snapshots_clear_cached_content(self):
        for changes in (dict(orientation_angle=None), dict(orientation_angle=45),
                        dict(canonical_paths=None), dict(search_results=None),
                        dict(search_results=(None,)), dict(search_results=(
                            SearchResult("CATS", "ambiguous"), SearchResult("CATS", "exact"),
                        ))):
            with self.subTest(changes=changes):
                before = self.renderer.render(self.result)
                self.assertIsNone(self.renderer.render(replace(self.result, **changes)))
                self.assertIsNot(self.renderer.render(self.result), before)

    def test_missing_and_ambiguous_search_results_have_no_strokes(self):
        for status in ("not_found", "ambiguous"):
            before = self.renderer.render(self.result)
            missing = SearchResult("BAT", status)
            mixed = replace(self.result, search_results=self.result.search_results + (missing,))
            self.assertIs(self.renderer.render(mixed), before)
            self.assertIsNone(self.renderer.render(replace(mixed, canonical_paths=(ACROSS, DOWN))))

    def test_inputs_unchanged_and_cached_raster_read_only(self):
        result = frame_result(DOWN)
        expected = frame_result(DOWN)
        image = self.renderer.render(result)
        for name, value in vars(expected).items():
            np.testing.assert_equal(getattr(result, name), value)
        with self.assertRaises(ValueError):
            image[0, 0] = 255


if __name__ == "__main__":
    unittest.main()
