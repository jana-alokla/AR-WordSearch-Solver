"""Deterministic camera-space truth for T5.4, independent of detector warps."""
from dataclasses import replace
import unittest

import cv2
import numpy as np

from ar_wordsearch.occlusion import BoardOcclusionDetector, OcclusionConfig, apply_occlusion
from ar_wordsearch.overlay import CanonicalOverlayRenderer
from ar_wordsearch.pose_smoothing import DisplayPoseSmoother
from ar_wordsearch.projection import project_and_composite
from ar_wordsearch.temporal import TemporalQualityGate
from tests.test_pose_smoothing import SCENE, observation


TILT = np.float32([[254, 154], [906, 72], [957, 554], [331, 624]])
PAPER = np.full((480, 576, 3), 220, np.uint8)
for row in range(10):
    for col in range(12):
        letter = chr(65 + (row * 12 + col) % 26)
        cv2.putText(PAPER, letter, (48 * col + 11, 48 * row + 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (18, 18, 18), 3, cv2.LINE_AA)


def scene(result, kind="clean"):
    """Render a tilted page, then place opaque objects using a separate label map."""
    h = result.board_to_frame_homography
    size = (result.image_width, result.image_height)
    frame = cv2.warpPerspective(PAPER, h, size, borderValue=(75, 75, 75))
    labels = np.zeros(PAPER.shape[:2], np.uint8)
    color = (65, 128, 207)
    if kind in ("short_pen", "short_color"):
        cv2.line(labels, (87, 90), (102, 100), 255, 8)
        color = (26, 26, 26) if kind == "short_pen" else (50, 150, 230)
    elif kind == "pen":
        cv2.line(labels, (80, 35), (375, 427), 255, 12)
        color = (26, 26, 26)
    elif kind in ("stroke", "weak"):
        cv2.rectangle(labels, (118, 45), (155, 232), 255, -1)
        if kind == "weak":
            color = (175, 192, 218)
    elif kind == "rounded":
        cv2.line(labels, (120, 42), (191, 230), 255, 42)
        color = (175, 192, 218)
    elif kind == "large":
        cv2.ellipse(labels, (303, 235), (207, 176), 17, 0, 360, 255, -1)
    elif kind in ("color", "shadow", "pale"):
        cv2.ellipse(labels, (290, 244), (95, 137), -20, 0, 360, 255, -1)
        # Nearly equal luminance to the paper, but strong chroma contrast.
        color = (210, 210, 210) if kind == "pale" else (72, 245, 230)
    elif kind == "severe":
        labels[:, :480] = 255
        color = (28, 28, 28)
    elif kind != "clean":
        raise ValueError(kind)
    truth = cv2.warpPerspective(labels, h, size, flags=cv2.INTER_NEAREST)
    board = cv2.warpPerspective(np.full_like(labels, 255), h, size, flags=cv2.INTER_NEAREST)
    if kind == "shadow":
        frame[truth != 0] = cv2.subtract(frame, (38, 38, 38))[truth != 0]
        truth.fill(0)
    else:
        frame[truth != 0] = color
        if kind == "rounded":
            pixels = frame[truth != 0]
            noise = np.random.default_rng(54).normal(0, 5, pixels.shape)
            frame[truth != 0] = np.clip(pixels + noise, 0, 255).astype(np.uint8)
    return frame, truth, board


def scores(mask, truth):
    overlap = cv2.countNonZero(cv2.bitwise_and(mask, truth))
    predicted, actual = cv2.countNonZero(mask), cv2.countNonZero(truth)
    return overlap / max(1, predicted), overlap / actual, overlap / (predicted + actual - overlap)


def deform_print(xx, yy, amplitude):
    """Displace the printed letters while keeping the page corners fixed."""
    dx = amplitude * np.sin(np.pi * xx / 575) * np.sin(2 * np.pi * yy / 479)
    dy = amplitude * np.sin(np.pi * yy / 479) * np.sin(2 * np.pi * xx / 575)
    return cv2.remap(PAPER, xx + dx, yy + dy, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


class TestBoardOcclusion(unittest.TestCase):
    def setUp(self):
        self.detector = BoardOcclusionDetector()
        self.raw = observation(0)
        self.frame, _, _ = scene(self.raw)
        self.assertTrue(self.detector.capture_reference(self.frame, self.raw))

    def test_clean_mask_distinct_from_missing_reference(self):
        result = self.detector.update(self.frame, self.raw)
        self.assertEqual(result.status, "clear")
        self.assertEqual(result.mask.dtype, np.uint8)
        self.assertEqual(result.mask.shape, self.frame.shape[:2])
        self.assertFalse(result.mask.any())
        self.detector.reset()
        result = self.detector.update(self.frame, self.raw)
        self.assertEqual(result.status, "no_reference")
        self.assertIsNone(result.mask)

    def test_colored_object_dark_pen_and_partial_coverage_under_perspective(self):
        raw = observation(1, TILT)
        for kind in ("color", "pen", "stroke", "large"):
            with self.subTest(kind=kind):
                frame, truth, _ = scene(raw, kind)
                result = self.detector.update(frame, raw)
                self.assertEqual(result.status, "foreground")
                self.assertEqual(result.mask.dtype, np.uint8)
                self.assertEqual(result.mask.shape, truth.shape)
                np.testing.assert_array_equal(np.unique(result.mask), [0, 255])
                precision, recall, iou = scores(result.mask, truth)
                self.assertGreater(precision, .70)
                self.assertGreater(recall, .85)
                self.assertGreater(iou, .65)

    def test_weak_objects_hide_print_and_restore_the_word_crossing(self):
        raw = observation(1, TILT)
        layer = CanonicalOverlayRenderer().render(raw)
        for kind in ("weak", "rounded", "pale"):
            with self.subTest(kind=kind):
                frame, truth, _ = scene(raw, kind)
                result = self.detector.update(frame, raw)
                self.assertEqual(result.status, "foreground")
                precision, recall, iou = scores(result.mask, truth)
                self.assertGreater(precision, .88)
                self.assertGreater(recall, .95)
                self.assertGreater(iou, .86)
                if kind != "pale":
                    ar = project_and_composite(frame, layer, raw)
                    output = apply_occlusion(frame, ar, result.mask)
                    crossing = (truth != 0) & np.any(ar != frame, axis=2)
                    self.assertGreater(crossing.sum(), 1000)
                    leaked = crossing & np.any(output != frame, axis=2)
                    self.assertLess(leaked.sum(), .05 * crossing.sum())

    def test_weak_changes_without_missing_print_do_not_spread(self):
        raw = observation(1, TILT)
        shadow, _, board = scene(raw, "shadow")
        for offset in (0, 1, 2):
            with self.subTest(offset=offset):
                shifted = observation(1 + offset, TILT + [offset, -offset])
                mask = self.detector.update(shadow, shifted).mask
                self.assertLess(cv2.countNonZero(mask), .005 * cv2.countNonZero(board))

    def test_softened_print_does_not_trigger_widespread_growth(self):
        raw = observation(1, TILT)
        frame, _, board = scene(raw)
        blurred = cv2.GaussianBlur(frame, (0, 0), 3.5)
        mask = self.detector.update(blurred, raw).mask
        self.assertLess(cv2.countNonZero(mask), .005 * cv2.countNonZero(board))

    def test_weak_change_far_from_missing_edges_is_ignored(self):
        raw = observation(1, TILT)
        frame, truth, _ = scene(raw, "weak")
        # A separate shadow still contains the original printed edges.
        frame[:, 700:] = cv2.subtract(frame[:, 700:], (30, 30, 30))
        mask = self.detector.update(frame, raw).mask
        self.assertGreater(scores(mask, truth)[1], .95)
        self.assertFalse(mask[:, 700:].any())

    def test_brightness_shadow_and_small_registration_error(self):
        raw = observation(1, TILT)
        frame, _, board = scene(raw)
        for image, result in ((frame, raw), (cv2.add(frame, (32, 32, 32)), raw),
                              (cv2.subtract(frame, (40, 40, 40)), raw),
                              (scene(raw, "shadow")[0], raw),
                              (frame, observation(2, TILT + [1, -1]))):
            mask = self.detector.update(image, result).mask
            self.assertLess(cv2.countNonZero(mask), .005 * cv2.countNonZero(board))

    def test_registration_drift_on_clear_board_preserves_overlay(self):
        raw = observation(1, TILT)
        frame, _, board = scene(raw)
        poses = (TILT + [4, -4], TILT + [8, -8],
                 TILT + [[0, 0], [0, 0], [12, -12], [0, 0]])
        for i, corners in enumerate(poses, 2):
            with self.subTest(corners=corners):
                shifted = observation(i, corners)
                result = self.detector.update(frame, shifted)
                self.assertIsNotNone(result.mask)
                self.assertLess(cv2.countNonZero(result.mask), .005 * cv2.countNonZero(board))
                layer = CanonicalOverlayRenderer().render(shifted)
                ar = project_and_composite(frame, layer, shifted)
                stroke = np.any(ar != frame, axis=2)
                self.assertGreater(stroke.sum(), 1000)
                self.assertLess(np.count_nonzero(stroke & (result.mask != 0)), .005 * stroke.sum())

    def test_local_deformation_does_not_hide_clear_print_or_real_objects(self):
        raw = observation(1, TILT)
        _, _, board = scene(raw)
        yy, xx = np.indices(PAPER.shape[:2], dtype=np.float32)
        # Shift the printed locations smoothly within the page, while keeping
        # the outer corners fixed. The true foreground is added independently.
        for amplitude, shade in ((6, 0), (9, 0), (9, 65)):
            paper = deform_print(xx, yy, amplitude)
            # Darken one side smoothly, as when a tilted sheet catches less light.
            shadow = np.clip(1 - xx / 500 + .2 * np.sin(np.pi * yy / 479), 0, 1)
            gain = 1 - (shade / 220) * shadow
            paper = np.rint(paper * gain[:, :, None]).astype(np.uint8)
            clear = cv2.warpPerspective(paper, raw.board_to_frame_homography,
                                        (1280, 720), borderValue=(75, 75, 75))
            with self.subTest(amplitude=amplitude, shade=shade, kind="clear"):
                finding = self.detector.update(clear, raw)
                self.assertIsNotNone(finding.mask)
                self.assertLess(cv2.countNonZero(finding.mask), .01 * cv2.countNonZero(board))
            for kind in ("weak", "rounded", "pen", "color"):
                with self.subTest(amplitude=amplitude, shade=shade, kind=kind):
                    frame, truth, _ = scene(raw, kind)
                    covered = clear.copy()
                    covered[truth != 0] = frame[truth != 0]
                    finding = self.detector.update(covered, raw)
                    self.assertEqual(finding.status, "foreground")
                    precision, recall, iou = scores(finding.mask, truth)
                    self.assertGreater(precision, .75)
                    self.assertGreater(recall, .85)
                    self.assertGreater(iou, .70)

    def test_registration_drift_preserves_real_occluders(self):
        raw = observation(1, TILT)
        shifted = observation(2, TILT + [8, -8])
        for kind in ("weak", "pen", "color"):
            with self.subTest(kind=kind):
                frame, truth, _ = scene(raw, kind)
                result = self.detector.update(frame, shifted)
                self.assertEqual(result.status, "foreground")
                precision, recall, iou = scores(result.mask, truth)
                self.assertGreater(precision, .75)
                self.assertGreater(recall, .85)
                self.assertGreater(iou, .70)

    def test_reflection_on_bent_paper_preserves_print_and_detects_objects(self):
        raw = observation(1, TILT)
        yy, xx = np.indices(PAPER.shape[:2], dtype=np.float32)
        paper = deform_print(xx, yy, 9)
        reflection = .7 * np.exp(-.5 * ((xx - 175) / 96) ** 2 - .5 * ((yy - 130) / 75) ** 2)
        paper = np.rint(paper + reflection[:, :, None] * (255 - paper)).astype(np.uint8)
        clear = cv2.warpPerspective(paper, raw.board_to_frame_homography,
                                    (1280, 720), borderValue=(75, 75, 75))
        finding = self.detector.update(clear, raw)
        self.assertEqual(finding.status, "clear")
        layer = CanonicalOverlayRenderer().render(raw)
        ar = project_and_composite(clear, layer, raw)
        np.testing.assert_array_equal(apply_occlusion(clear, ar, finding.mask), ar)

        for kind in ("pale", "pen", "rounded"):
            with self.subTest(kind=kind):
                frame, truth, _ = scene(raw, kind)
                covered = clear.copy()
                covered[truth != 0] = frame[truth != 0]
                finding = self.detector.update(covered, raw)
                self.assertEqual(finding.status, "foreground")
                precision, recall, iou = scores(finding.mask, truth)
                self.assertGreater(precision, .70)
                self.assertGreater(recall, .88)
                self.assertGreater(iou, .65)

    def test_strong_overexposure_preserves_alignment_to_the_visible_print(self):
        raw = observation(1, TILT)
        _, _, board = scene(raw)
        yy, xx = np.indices(PAPER.shape[:2], dtype=np.float32)
        paper = deform_print(xx, yy, 9).astype(np.float32)
        for glare in (.55, .70, .85):
            with self.subTest(glare=glare):
                bright = np.rint(paper + glare * (255 - paper)).astype(np.uint8)
                frame = cv2.warpPerspective(bright, raw.board_to_frame_homography,
                                            (1280, 720), borderValue=(75, 75, 75))
                finding = self.detector.update(frame, raw)
                self.assertIsNotNone(finding.mask)
                self.assertLess(cv2.countNonZero(finding.mask), .02 * cv2.countNonZero(board))
                for kind in ("pen", "pale"):
                    with self.subTest(kind=kind):
                        cover, truth, _ = scene(raw, kind)
                        covered = frame.copy()
                        covered[truth != 0] = cover[truth != 0]
                        finding = self.detector.update(covered, raw)
                        self.assertEqual(finding.status, "foreground")
                        _, recall, iou = scores(finding.mask, truth)
                        self.assertGreater(recall, .88)
                        self.assertGreater(iou, .40)

    def test_isolated_small_pen_and_colored_marks_remain_foreground(self):
        raw = observation(1, TILT)
        for kind in ("short_pen", "short_color"):
            with self.subTest(kind=kind):
                frame, truth, _ = scene(raw, kind)
                finding = self.detector.update(frame, raw)
                self.assertEqual(finding.status, "foreground")
                _, recall, iou = scores(finding.mask, truth)
                self.assertGreater(recall, .95)
                self.assertGreater(iou, .60)

    def test_repeated_foreground_and_revision_do_not_train_reference(self):
        raw = observation(1, TILT)
        frame, truth, _ = scene(raw, "stroke")
        initial = self.detector.update(frame, raw).mask
        self.assertGreater(scores(initial, truth)[1], .9)
        for i in range(2, 14):
            changed = replace(raw, frame_id=i, result_revision=i + 5, canonical_paths=())
            np.testing.assert_array_equal(self.detector.update(frame, changed).mask, initial)
        self.assertEqual(self.detector.update(self.frame, observation(14)).status, "clear")

    def test_offscreen_pixels_are_excluded_and_cannot_be_enrolled(self):
        raw = observation(1, TILT - [490, 0])
        clean, _, board = scene(raw)
        self.assertFalse(self.detector.capture_reference(clean, raw))
        mask = self.detector.update(clean, raw).mask
        self.assertLess(cv2.countNonZero(mask), .005 * cv2.countNonZero(board))
        frame, truth, _ = scene(raw, "color")
        mask = self.detector.update(frame, raw).mask
        self.assertGreater(scores(mask, truth)[2], .9)
        self.assertFalse(mask[board == 0].any())

    def test_insufficient_view_and_severe_change_withhold_ar(self):
        for raw, kind, expected in ((observation(1, SCENE - [900, 0]), "clean", "insufficient_view"),
                                    (observation(2), "severe", "excessive_change")):
            frame, _, _ = scene(raw, kind)
            result = self.detector.update(frame, raw)
            self.assertEqual(result.status, expected)
            self.assertIsNone(result.mask)
            self.assertTrue(self.detector.reference_available)
            np.testing.assert_array_equal(apply_occlusion(frame, 255 - frame, result.mask), frame)
        self.assertEqual(self.detector.update(self.frame, observation(3)).status, "clear")

    def test_quality_rejection_preserves_trusted_reference(self):
        quality = TemporalQualityGate().evaluate(
            SCENE, np.zeros((480, 576), np.uint8), tracking_valid=True, rows=10, cols=12,
        )
        self.assertFalse(quality.recognition_eligible)
        raw = observation(1, quality_result=quality, status="quality_rejected")
        self.assertFalse(self.detector.capture_reference(255 - self.frame, raw))
        self.assertEqual(self.detector.update(self.frame, raw).status, "clear")

    def test_large_gray_object_is_not_compensated_as_exposure(self):
        raw = observation(1, TILT)
        frame, truth, _ = scene(raw, "severe")
        frame[truth != 0] = 155
        self.assertEqual(self.detector.update(frame, raw).status, "excessive_change")

    def test_invalid_results_reject_capture_and_clear_state(self):
        for change in (dict(tracking_valid=False), dict(results_trusted=False),
                       dict(replacement_suspected=True), dict(replacement_confirmed=True),
                       dict(orientation_resolved=False), dict(orientation_angle=27),
                       dict(canonical_board_width_px=570), dict(canonical_rows=None),
                       dict(image_width=640), dict(board_to_frame_homography=None),
                       dict(board_to_frame_homography=np.zeros((3, 3))),
                       dict(board_to_frame_homography=np.full((3, 3), np.nan)),
                       dict(board_to_frame_homography=np.diag([1., .001, 1.])),
                       dict(board_to_frame_homography=np.array([[1, 0, 0], [0, 1, 0], [-.01, 0, 1]]))):
            with self.subTest(change=change):
                self.assertTrue(self.detector.capture_reference(self.frame, self.raw))
                bad = replace(self.raw, **change)
                result = self.detector.update(self.frame, bad)
                self.assertEqual(result.status, "invalid_result")
                self.assertIsNone(result.mask)
                self.assertFalse(self.detector.reference_available)
                self.assertFalse(self.detector.capture_reference(self.frame, bad))
                self.assertEqual(self.detector.update(self.frame, self.raw).status, "no_reference")

    def test_context_changes_prevent_stale_reuse_even_on_return(self):
        for change in (dict(puzzle_generation=2), dict(orientation_angle=180),
                       dict(canonical_rows=9, canonical_board_height_px=432),
                       dict(canonical_cols=11, canonical_board_width_px=528),
                       dict(canonical_cell_size_px=40, canonical_board_width_px=480,
                            canonical_board_height_px=400)):
            with self.subTest(change=change):
                self.assertTrue(self.detector.capture_reference(self.frame, self.raw))
                result = self.detector.update(self.frame, observation(1, **change))
                self.assertEqual(result.status, "no_reference")
                self.assertFalse(self.detector.reference_available)
                self.assertIsNone(self.detector.update(self.frame, observation(2)).mask)

    def test_smoothed_word_crossing_restores_only_raw_foreground(self):
        renderer = CanonicalOverlayRenderer()
        smoother = DisplayPoseSmoother()
        overlay = renderer.render(self.raw)
        smoother.update(self.raw, timestamp=0)
        raw = observation(1, SCENE + [3, 0])
        pose = smoother.update(raw, timestamp=.03)
        self.assertIs(renderer.render(raw), overlay)
        self.assertFalse(np.allclose(raw.board_to_frame_homography, pose.board_to_frame_homography))
        frame, truth, _ = scene(raw, "stroke")
        display = project_and_composite(frame, overlay, pose)
        inputs = [frame, display, overlay, raw.board_to_frame_homography, raw.frame_to_board_homography]
        copies = [a.copy() for a in inputs]
        mask = self.detector.update(frame, raw).mask
        before = mask.copy()
        output = apply_occlusion(frame, display, mask)
        stroke = np.any(display != frame, axis=2)
        crossing = stroke & (truth != 0)
        self.assertGreater(crossing.sum(), 500)
        self.assertGreater(np.count_nonzero(stroke & (mask == 0)), 1500)
        self.assertTrue(np.all(mask[crossing] == 255))
        np.testing.assert_array_equal(output[mask == 255], frame[mask == 255])
        np.testing.assert_array_equal(output[mask == 0], display[mask == 0])
        for original, copy in zip(inputs + [mask], copies + [before]):
            np.testing.assert_array_equal(original, copy)

    def test_capture_is_independent_of_camera_buffer(self):
        original = self.frame.copy()
        self.assertTrue(self.detector.capture_reference(self.frame, self.raw))
        np.testing.assert_array_equal(self.frame, original)
        self.frame.fill(0)
        self.assertEqual(self.detector.update(original, self.raw).status, "clear")

    def test_soft_composite_all_weights(self):
        mask = np.arange(256, dtype=np.uint8)[None, :]
        frame = np.full((1, 256, 3), (255, 23, 71), np.uint8)
        display = 255 - frame
        expected = np.rint((frame * mask[..., None].astype(float)
                            + display * (255. - mask[..., None])) / 255)
        output = apply_occlusion(frame, display, mask)
        np.testing.assert_array_equal(output, expected)
        self.assertFalse(np.shares_memory(output, display))

    def test_bad_images_and_config(self):
        with self.assertRaises(ValueError):
            OcclusionConfig(luminance_threshold=0)
        with self.assertRaises(ValueError):
            self.detector.capture_reference(self.frame[:, :, 0], self.raw)
        with self.assertRaises(ValueError):
            apply_occlusion(self.frame, self.frame[:-1], None)
        for mask in (self.frame, self.frame[0], np.zeros(self.frame.shape[:2], float)):
            with self.assertRaises(ValueError):
                apply_occlusion(self.frame, self.frame, mask)
