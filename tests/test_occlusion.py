"""Deterministic camera-space truth for T5.4, independent of detector warps."""
from dataclasses import replace
import unittest

import cv2
import numpy as np

from ar_wordsearch.occlusion import detect_occluded_cells, detect_occlusion
from ar_wordsearch.overlay import CanonicalOverlayRenderer
from ar_wordsearch.pose_smoothing import DisplayPoseSmoother
from ar_wordsearch.projection import project_and_composite, project_occluded_cells
from tests.test_overlay import frame_result, word_path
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


def deform_print(xx, yy, amplitude):
    """Displace the printed letters while keeping the page corners fixed."""
    dx = amplitude * np.sin(np.pi * xx / 575) * np.sin(2 * np.pi * yy / 479)
    dy = amplitude * np.sin(np.pi * yy / 479) * np.sin(2 * np.pi * xx / 575)
    return cv2.remap(PAPER, xx + dx, yy + dy, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def measure(raw, kind):
    frame, truth, _ = scene(raw, kind)
    board = cv2.warpPerspective(frame, raw.frame_to_board_homography, (576, 480))
    cells = detect_occluded_cells(board, 10, 12)
    covered = cv2.warpPerspective(truth, raw.frame_to_board_homography, (576, 480))
    fraction = covered.reshape(10, 48, 12, 48).mean((1, 3)) / 255
    return frame, replace(raw, occluded_cells=cells), fraction


class TestBoardOcclusion(unittest.TestCase):
    def test_shaded_fingers_and_light_nails_block_only_the_covered_line(self):
        yy, xx = np.indices(PAPER.shape[:2])
        light = 1 - .19 * (1 - xx / 576) + .06 * np.cos(yy / 70)
        sheet = np.clip(PAPER * light[:, :, None] + [23, 3, 7], 0, 255).astype(np.uint8)
        tips = [(366, 118), (424, 189), (403, 260), (335, 331)]
        truth = np.zeros(sheet.shape[:2], np.uint8)
        cv2.ellipse(truth, (60, 237), (154, 154), 0, 0, 360, 1, -1)
        shade = 1 - .20 * (1 - xx / 576) + .12 * np.cos(yy / 12)
        hand = np.uint8(shade[:, :, None] * [174, 171, 182])
        hand[:165] = np.uint8(shade[:165, :, None] * [149, 168, 201])
        for x, y in tips:
            cv2.line(truth, (0, y + 19), (x, y), 1, 66)
            cv2.ellipse(hand, (x - 4, y), (23, 19), 0, 0, 360, (192, 179, 187), -1)
        hand[truth == 0] = sheet[truth == 0]
        view = cv2.GaussianBlur(hand, (5, 5), 1)

        raw = frame_result(word_path("VERTICAL", (1, 5), (1, 0)), rows=10, cols=12, size=48)
        renderer = CanonicalOverlayRenderer()
        clear = renderer.render(raw)
        cells, pixels = detect_occlusion(view, 10, 12)
        layer = renderer.render(replace(raw, occluded_cells=cells, occluded_pixels=pixels))
        for x, y in tips:
            self.assertTrue(pixels[y, x])
            self.assertTrue(clear[y, 264, 3])
            self.assertFalse(layer[y, 264, 3])
        inside = cv2.erode(truth, np.ones((9, 9), np.uint8)).astype(bool)
        outside = cv2.dilate(truth, np.ones((15, 15), np.uint8)) == 0
        self.assertFalse(layer[inside].any())
        np.testing.assert_array_equal(layer[outside], clear[outside])
        self.assertIsNone(detect_occlusion(sheet, 10, 12)[1])

    def test_hand_covering_most_of_board_keeps_exposed_print_visible(self):
        board = PAPER.copy()
        board[:, :360] = (135, 140, 175)
        cells, pixels = detect_occlusion(board, 10, 12)
        self.assertTrue(cells[:, :7].all())
        self.assertFalse(cells[:, 8:].any())
        self.assertTrue(pixels[12:-12, 12:350].all())
        self.assertFalse(pixels[:, 370:].any())

    def test_warm_light_gradient_over_print_is_not_a_hand(self):
        ramp = np.linspace(0, 1, PAPER.shape[1])[:, None]
        for strength in (20, 30, 40):
            tint = [23, 3, 7] + ramp * [-strength, 0, .4 * strength]
            board = np.clip(PAPER + tint, 0, 255).astype(np.uint8)
            self.assertIsNone(detect_occlusion(board, 10, 12)[1])

    def test_warm_corner_shadow_keeps_letters_visible_and_pen_blocked(self):
        y, x = np.indices(PAPER.shape[:2])
        falloff = np.clip(1 - x / 480 - y / 235, 0, 1)
        rng = np.random.default_rng(42)
        for strength in (.7, 1., 1.3, 1.5):
            tint = [22, 4, 8] + strength * falloff[:, :, None] * [-67, -41, -24]
            board = np.clip(PAPER + tint, 0, 255).astype(np.uint8)
            self.assertIsNone(detect_occlusion(board, 10, 12)[1])
            noisy = np.clip(board + rng.normal(0, 4, board.shape), 0, 255).astype(np.uint8)
            _, jpg = cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 80])
            self.assertIsNone(detect_occlusion(cv2.imdecode(jpg, 1), 10, 12)[1])
        cv2.line(board, (40, 72), (200, 72), (20, 20, 20), 8)
        _, pixels = detect_occlusion(board, 10, 12)
        self.assertTrue(pixels[72, 50:190].all())
        self.assertFalse(pixels[24, 50:190].any())

    def test_partial_pen_clips_only_the_crossing_in_board_and_camera_space(self):
        raw = observation(0, TILT)
        renderer = CanonicalOverlayRenderer()
        clear = renderer.render(raw)
        for color in ((25, 25, 25), (65, 128, 207)):
            with self.subTest(color=color):
                board = PAPER.copy()
                cv2.line(board, (120, 45), (120, 280), color, 8)
                cells, pixels = detect_occlusion(board, 10, 12)
                self.assertTrue(cells[2, 2])
                self.assertFalse(pixels.flags.writeable)
                blocked = replace(raw, occluded_cells=cells, occluded_pixels=pixels)
                layer = renderer.render(blocked)
                self.assertFalse(layer[120, 117:124].any())
                for x in (100, 140):
                    self.assertGreater(layer[120, x, 3], 0)
                np.testing.assert_array_equal(renderer.render(blocked, protect=False), clear)
                frame = cv2.warpPerspective(board, raw.board_to_frame_homography,
                                            (raw.image_width, raw.image_height))
                mask = project_occluded_cells(blocked)
                out = project_and_composite(frame, layer, blocked, blocked_pixels=mask)
                points = np.float32([[[100, 120], [120, 120], [140, 120]]])
                left, center, right = cv2.perspectiveTransform(
                    points, raw.board_to_frame_homography)[0].round().astype(int)
                self.assertTrue(mask[center[1], center[0]])
                np.testing.assert_array_equal(out[mask], frame[mask])
                for x, y in (left, right):
                    self.assertTrue(np.any(out[y, x] != frame[y, x]))
                self.assertIsNone(detect_occlusion(PAPER, 10, 12)[1])
                np.testing.assert_array_equal(renderer.render(raw), clear)

    def test_motion_streaks_do_not_cover_print_or_hide_real_pen(self):
        for length in (31, 37, 43):
            blurred = cv2.blur(PAPER, (length, 1))
            self.assertFalse(detect_occluded_cells(blurred, 10, 12).any())
        cv2.line(blurred, (55, 120), (230, 120), (25, 25, 25), 9)
        self.assertTrue(detect_occluded_cells(blurred, 10, 12)[2, 1:5].all())

    def test_pen_touching_inset_border_only_hides_crossed_cells(self):
        board = PAPER.copy()
        cv2.line(board, (8, 8), (8, 472), (18, 18, 18), 4)
        self.assertFalse(detect_occluded_cells(board, 10, 12).any())
        cv2.line(board, (0, 120), (120, 125), (18, 18, 18), 10)
        expected = np.zeros((10, 12), bool)
        expected[2, :3] = True
        np.testing.assert_array_equal(detect_occluded_cells(board, 10, 12), expected)

    def test_detects_stationary_objects_on_first_frame_at_different_poses(self):
        for corners in (SCENE, TILT):
            for kind in ("stroke", "weak", "rounded", "pen", "large", "color", "severe"):
                with self.subTest(kind=kind, pose=corners[0]):
                    _, raw, fraction = measure(observation(0, corners), kind)
                    self.assertTrue(raw.occluded_cells[fraction > .10].all())
                    self.assertFalse(raw.occluded_cells[fraction == 0].any())
                    self.assertFalse(raw.occluded_cells.flags.writeable)

    def test_short_marks_and_paper_colored_object(self):
        for kind in ("short_pen", "short_color", "pale"):
            _, raw, fraction = measure(observation(1, TILT), kind)
            self.assertTrue(raw.occluded_cells.any())
            self.assertFalse(raw.occluded_cells[fraction == 0].any())
            self.assertTrue(raw.occluded_cells[fraction > .85].all())

    def test_illumination_and_bending_alone_keep_strokes(self):
        xx, yy = np.meshgrid(np.arange(576, dtype=np.float32), np.arange(480, dtype=np.float32))
        for amplitude in (0, 9, 15):
            paper = deform_print(xx, yy, amplitude)
            gradient = np.uint8(xx / 575 * 95)
            for view in (paper, cv2.subtract(paper, (90, 90, 90)),
                         cv2.subtract(paper, (55, 15, 0)),
                         cv2.subtract(paper, cv2.merge([gradient] * 3)),
                         cv2.addWeighted(paper, .3, np.full_like(paper, 255), .7, 0)):
                self.assertFalse(detect_occluded_cells(view, 10, 12).any())
        _, raw, _ = measure(observation(1, TILT), "shadow")
        self.assertEqual(raw.occlusion_status, "clear")

    def test_hand_stops_then_leaves_without_changing_solution(self):
        renderer = CanonicalOverlayRenderer()
        smoother = DisplayPoseSmoother()
        for i, kind in enumerate(("clean", "stroke", "stroke", "clean")):
            frame, raw, _ = measure(observation(i, SCENE + (min(i, 1) * 2, 0)), kind)
            layer = renderer.render(raw)
            ar = renderer.render(raw, protect=False)
            pose = smoother.update(raw, timestamp=i / 30)
            mask = project_occluded_cells(raw)
            output = project_and_composite(frame, layer, pose, blocked_pixels=mask)
            if kind == "clean":
                self.assertIsNone(mask)
                np.testing.assert_array_equal(layer, ar)
                self.assertTrue(layer[120, 120, 3])
            else:
                self.assertTrue(raw.occluded_cells[2, 2])
                self.assertFalse(layer[96:144, 96:144].any())
                self.assertTrue(ar[120, 120, 3])
                self.assertTrue(layer[120, 72, 3] and layer[120, 216, 3])
                np.testing.assert_array_equal(output[mask], frame[mask])
                self.assertTrue(np.any(output[~mask] != frame[~mask]))

    def test_diagonal_crossing_and_dots_leave_whole_cell_empty(self):
        raw = frame_result(word_path("HELLO", (0, 0), (1, 1)),
                           word_path("WORLD", (0, 4), (1, -1)),
                           word_path("CATS", (2, 0), (0, 1), "uncertain"),
                           rows=5, cols=5, size=32)
        renderer = CanonicalOverlayRenderer()
        full = renderer.render(raw)
        cells = np.zeros((5, 5), bool)
        cells[2, 2] = True
        partial = renderer.render(replace(raw, occluded_cells=cells))
        pixels = cells.repeat(32, 0).repeat(32, 1)
        self.assertTrue(full[pixels].any())
        self.assertFalse(partial[pixels].any())
        np.testing.assert_array_equal(full[~pixels], partial[~pixels])
        np.testing.assert_array_equal(full, renderer.render(raw))

    def test_invalid_images_and_shapes(self):
        for bad in (None, PAPER[:0], PAPER.astype(float), PAPER[:, :, :2]):
            with self.assertRaises(ValueError):
                detect_occluded_cells(bad, 10, 12)
        with self.assertRaises(ValueError):
            CanonicalOverlayRenderer().render(observation(0, occluded_cells=np.zeros((12, 10), bool)))


if __name__ == "__main__":
    unittest.main()
