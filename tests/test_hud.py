"""Semantic and pixel checks for the stateless T5.5 panel."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ar_wordsearch.hud import HudConfig, render_hud
from ar_wordsearch.live_solver import LiveSolver
from ar_wordsearch.occlusion import BoardOcclusionDetector, OcclusionResult, apply_occlusion
from ar_wordsearch.overlay import CanonicalOverlayRenderer, word_bgr
from ar_wordsearch.projection import project_and_composite
from ar_wordsearch.result_cache import WordSearchResultCache
from ar_wordsearch.state_machine import SolverState
from ar_wordsearch.tolerant_search import SearchResult
from tests.test_overlay import frame_result, word_path
from tests.test_result_cache import consensus


WORDS = ("CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "ROBOT")
MODES = HudConfig(smoothing=True, protection=True, show_hints=True)


def sample_result(width=1280):
    """Synthetic 10 x 12 board shared with the documented visual preview."""
    raw = frame_result(
        word_path("CAMERA", (1, 1), (0, 1)),
        word_path("PIXEL", (3, 1), (1, 1)),
        word_path("KERNEL", (7, 10), (-1, 0)),
        word_path("FILTER", (8, 8), (0, -1)),
        word_path("CORNER", (2, 8), (1, -1)),
        word_path("VISION", (9, 0), (-1, 0)),
        word_path("EDGE", (4, 8), (1, 0), "uncertain"),
        rows=10, cols=12, size=60,
    )
    forward = np.array([[1., 0., (width - 720) / 2], [0., 1., 60.], [0., 0., 1.]])
    return replace(raw, image_width=width, orientation_angle=0,
                   board_to_frame_homography=forward, frame_to_board_homography=np.linalg.inv(forward),
                   search_results=raw.search_results + (SearchResult("MATRIX", "ambiguous"),
                                                        SearchResult("ROBOT", "not_found")))


class TestHud(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.raw = sample_result()

    def draw(self, raw=None, words=WORDS, **options):
        # Observe the real text, colors and bounds while still rasterizing each call.
        with patch.object(cv2, "putText", wraps=cv2.putText) as put:
            display = render_hud(self.frame, raw or self.raw, words, **options)
        self.labels = [call.args[1] for call in put.call_args_list]
        self.calls = [call.args for call in put.call_args_list]
        return display

    def test_native_viewport_and_independent_storage(self):
        rng = np.random.default_rng(55)
        for h, w in ((1, 1), (239, 320), (480, 640), (720, 1280), (1080, 1920), (960, 540)):
            with self.subTest(size=(h, w)):
                source = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                frame = source[:, ::-1]
                expected = frame.copy()
                frame.setflags(write=False)
                out = render_hud(frame, replace(self.raw, image_height=h, image_width=w),
                                 WORDS, config=MODES)
                self.assertEqual(out.shape, (max(480, h), w + 368, 3))
                self.assertEqual(out.dtype, np.uint8)
                self.assertFalse(np.shares_memory(frame, out))
                top = (len(out) - h) // 2
                np.testing.assert_array_equal(out[top:top + h, :w], expected)
                np.testing.assert_array_equal(frame, expected)

    def test_inputs_stay_unchanged(self):
        words = list(WORDS)
        mask = np.zeros(self.frame.shape[:2], np.uint8)
        mask[10:20] = 255
        before = mask.copy()
        matrix = self.raw.board_to_frame_homography.copy()
        self.draw(words=words, occlusion=OcclusionResult("foreground", mask), config=MODES)
        np.testing.assert_array_equal(mask, before)
        np.testing.assert_array_equal(self.raw.board_to_frame_homography, matrix)
        self.assertEqual(words, list(WORDS))
        self.assertEqual(self.raw.metrics, {})
        self.assertEqual(self.raw.search_results, sample_result().search_results)

    def test_invalid_images(self):
        for frame in (None, self.frame[:0], self.frame[:, :, 0], np.zeros((5, 6, 3))):
            with self.assertRaises(ValueError):
                render_hud(frame, self.raw, WORDS)

    def test_state_and_guidance(self):
        for state, cue in ((SolverState.SEARCH, "Fit"), (SolverState.LOCK, "Hold"),
                           (SolverState.READ, "Reading"), (SolverState.TRACK, "Following"),
                           (SolverState.LOST, "Bring")):
            with self.subTest(state=state):
                valid = state not in (SolverState.LOST, SolverState.SEARCH)
                self.draw(replace(self.raw, state=state, tracking_valid=valid,
                                  results_trusted=state is SolverState.TRACK))
                self.assertIn(state.name, self.labels)
                self.assertTrue(any(label.startswith(cue) for label in self.labels))
                self.assertIn("Valid" if valid else "Invalid", self.labels)
                self.assertIn("10 x 12" if valid else "--", self.labels)

    def test_actual_solver_without_detection_or_metrics(self):
        solver = LiveSolver(WORDS)
        raw = solver.process_frame(self.frame)
        self.draw(replace(raw, metrics={}, stage_timings_ms={}), solver.words)
        for text in ("SEARCH", "Invalid", "--", "9 pending", "CAMERA"):
            self.assertIn(text, self.labels)
        self.assertNotIn("Not found", self.labels)

    def test_word_order_labels_colors_and_counts(self):
        self.draw(replace(self.raw, search_results=self.raw.search_results[::-1]))
        self.assertIn("Words (9)", self.labels)
        self.assertIn("6 exact / 1 uncertain", self.labels)
        self.assertEqual([s for s in self.labels if s in WORDS], list(WORDS))
        colors = {a[1]: a[5] for a in self.calls}
        for word, label in zip(WORDS, ["Exact"] * 6 + ["Ambiguous", "Uncertain", "Not found"]):
            self.assertEqual(self.labels[self.labels.index(word) + 1], label)
            if label in ("Exact", "Uncertain"):
                self.assertEqual(colors[word], word_bgr(word))
        b, g, r = colors["Exact"]
        self.assertGreater(g, max(b, r))
        b, g, r = colors["Uncertain"]
        self.assertTrue(r > g > b)
        b, g, r = colors["Not found"]
        self.assertGreater(r, max(b, g))
        self.assertGreater(colors["Ambiguous"][0], colors["Ambiguous"][1])

    def test_pending_for_absent_or_unknown_status(self):
        self.draw(replace(self.raw, search_results=(SearchResult("CAT", "unknown"),)),
                  ("CAT", "DOG"))
        self.assertIn("2 pending", self.labels)
        self.assertEqual(self.labels.count("Pending"), 2)
        self.assertNotIn("Not found", self.labels)
        self.assertNotIn("CAMERA", self.labels)

    def test_stale_results_suppressed_even_with_unchanged_revision(self):
        self.draw()
        self.assertIn("Exact", self.labels)
        for change in (dict(results_trusted=False), dict(state=SolverState.LOST),
                       dict(tracking_valid=False), dict(replacement_suspected=True),
                       dict(replacement_confirmed=True), dict(orientation_resolved=False)):
            with self.subTest(change=change):
                self.draw(replace(self.raw, **change))
                self.assertIn("9 pending", self.labels)
                self.assertEqual(self.labels.count("Pending"), 10)  # Trust plus nine rows.
                self.assertFalse({"Exact", "Uncertain", "Ambiguous", "Not found"} & set(self.labels))
                for args in self.calls:
                    if args[1] == "Pending":
                        self.assertLess(max(args[5]) - min(args[5]), 25)

    def test_generation_change_and_restoration(self):
        cache = WordSearchResultCache().process(
            consensus(("CAT", "XXX", "XXX")), ("CAT",), puzzle_generation=1,
            orientation_angle=0, canonical_cell_identity="cells")
        raw = replace(self.raw, cache_result=cache, search_results=cache.search_results)
        self.draw(raw, ("CAT",))
        self.assertIn("Exact", self.labels)
        self.draw(replace(raw, puzzle_generation=2), ("CAT",))
        self.assertIn("1 pending", self.labels)
        self.assertNotIn("Exact", self.labels)
        self.draw(replace(self.raw, puzzle_generation=2,
                          search_results=(SearchResult("CAT", "not_found"),)), ("CAT",))
        self.assertIn("Not found", self.labels)

    def test_fps_comes_only_from_caller(self):
        raw = replace(self.raw, metrics={"processing_time_ms": 10}, stage_timings_ms={"total_ms": 10})
        for fps in (None, float("nan"), float("inf"), -1):
            self.draw(raw, fps=fps)
            self.assertIn("-- FPS", self.labels)
        self.draw(raw, fps=18.76)
        self.assertIn("18.8 FPS", self.labels)

    def test_empty_words(self):
        self.draw(words=())
        self.assertIn("No words requested", self.labels)
        self.assertNotIn("Exact", self.labels)

    def test_overflow_and_text_bounds(self):
        words = ["W" * 10000] + ["A" * i for i in range(1, 1000)]
        for height in (240, 480, 720, 1080):
            self.frame = np.zeros((height, 640, 3), np.uint8)
            raw = replace(self.raw, message="long diagnostic " * 1000, results_trusted=False)
            out = self.draw(raw, words, config=MODES)
            self.assertTrue(any(s.startswith("W") and s.endswith("...") for s in self.labels))
            visible = self.labels.count("Pending") - 1
            self.assertGreater(visible, 0)
            self.assertIn(f"+ {len(words) - visible} more words", self.labels)
            previous = {}
            for _, text, (x, y), font, scale, _, weight, _ in self.calls:
                (w, h), base = cv2.getTextSize(text, font, scale, weight)
                self.assertGreaterEqual(x, previous.get(y, 0))
                previous[y] = x + w
                self.assertLessEqual(x + w, 368)
                self.assertTrue(0 <= y - h < y + base < len(out))
                if text == "Pending":
                    self.assertLess(y + base, len(out) - 144)

    def test_modes_and_opt_in_hints(self):
        for smooth, protect in ((False, True), (True, False)):
            self.draw(config=HudConfig(smoothing=smooth, protection=protect))
            for name, enabled in (("Smoothing", smooth), ("Occlusion", protect)):
                self.assertEqual(self.labels[self.labels.index(name) + 1], "ON" if enabled else "OFF")
            self.assertNotIn("Space", self.labels)
        self.draw(config=MODES)
        self.assertTrue({"B", "S", "O", "M", "R", "Space", "Q / Esc"} <= set(self.labels))

    def test_missing_masks_and_reference(self):
        for status, reason in (("no_reference", "No reference"), ("invalid_result", "Board unavailable"),
                               ("insufficient_view", "Too little visible"),
                               ("excessive_change", "Too much change")):
            ready = status in ("insufficient_view", "excessive_change")
            self.draw(config=MODES, reference_available=ready, occlusion=OcclusionResult(status))
            self.assertIn("Ready" if ready else "None", self.labels)
            self.assertIn("None - " + reason, self.labels)
            self.assertEqual(self.labels[self.labels.index("Occlusion") + 1], "ON")

    def test_malformed_or_stale_mask_cannot_report_foreground(self):
        for mask in (None, self.frame, self.frame[:10, :, 0], np.zeros((720, 1280), np.float32)):
            self.draw(config=MODES, reference_available=True, occlusion=OcclusionResult("foreground", mask))
            self.assertIn("Unavailable", self.labels)
        finding = OcclusionResult("foreground", np.full((720, 1280), 255, np.uint8))
        self.draw(reference_available=False, occlusion=finding)
        self.assertIn("Unavailable", self.labels)
        self.draw(replace(self.raw, results_trusted=False), reference_available=True, occlusion=finding)
        self.assertIn("Unavailable", self.labels)
        self.draw(reference_available=True, occlusion=finding)
        self.assertIn("Foreground detected", self.labels)
        self.assertEqual(self.labels[self.labels.index("Occlusion") + 1], "OFF")

    def test_actual_t5_composite_and_clear_mask(self):
        detector = BoardOcclusionDetector()
        self.assertTrue(detector.capture_reference(self.frame, self.raw))
        finding = detector.update(self.frame, self.raw)
        layer = CanonicalOverlayRenderer().render(self.raw)
        ar = project_and_composite(self.frame, layer, self.raw)
        self.frame = apply_occlusion(self.frame, ar, finding.mask)
        self.assertTrue(self.frame.any())
        out = self.draw(config=MODES, reference_available=detector.reference_available,
                        occlusion=finding)
        np.testing.assert_array_equal(out[:, :1280], ar)
        self.assertIn("Ready", self.labels)
        self.assertIn("Clear", self.labels)


if __name__ == "__main__":
    unittest.main()
