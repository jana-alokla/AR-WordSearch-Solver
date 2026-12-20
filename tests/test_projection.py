import unittest
from dataclasses import replace

import numpy as np

from ar_wordsearch.overlay import CanonicalOverlayRenderer
from ar_wordsearch.projection import project_and_composite
from ar_wordsearch.temporal import TemporalQualityGate
from tests.test_overlay import ACROSS, frame_result


def translation(x, y):
    return np.array([[1., 0., x], [0., 1., y], [0., 0., 1.]])


class TestProjection(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((72, 96, 3), (10, 80, 200), np.uint8)
        self.overlay = np.zeros((32, 48, 4), np.uint8)
        self.overlay[10, 16] = (120, 45, 80, 255)
        self.result = replace(frame_result(ACROSS, rows=4, cols=6, size=8),
                              image_width=96, image_height=72)

    def project(self, matrix):
        result = replace(self.result, board_to_frame_homography=matrix)
        return project_and_composite(self.frame, self.overlay, result)

    def test_identity_and_no_second_orientation_correction(self):
        self.assertEqual(self.result.orientation_angle, 90)
        actual = project_and_composite(self.frame, self.overlay, self.result)
        expected = self.frame.copy()
        expected[10, 16] = (120, 45, 80)
        self.assertEqual(actual.dtype, np.uint8)
        self.assertEqual(actual.shape, self.frame.shape)
        np.testing.assert_array_equal(actual, expected)

    def test_forward_translation_uses_board_to_frame(self):
        result = replace(self.result, board_to_frame_homography=translation(11, 6),
                         frame_to_board_homography=translation(-11, -6))
        expected = self.frame.copy()
        expected[16, 27] = (120, 45, 80)
        np.testing.assert_array_equal(
            project_and_composite(self.frame, self.overlay, result), expected,
        )

    def test_clockwise_rotation_with_scale_two(self):
        actual = self.project(np.array([[0, -2, 70], [2, 0, 3], [0, 0, 1]]))
        np.testing.assert_array_equal(actual[35, 50], (120, 45, 80))
        np.testing.assert_array_equal(actual[10, 16], self.frame[10, 16])
        self.assertTrue(np.any(actual[35, 51] != self.frame[35, 51]))
        np.testing.assert_array_equal(actual[35, 52], self.frame[35, 52])

    def test_perspective_known_correspondences(self):
        self.overlay[16, 32] = (40, 100, 220, 255)
        self.overlay[3, 0] = (5, 6, 7, 255)
        # (x', y') = (2x + 8, 2y + 4) / (1 + x/16).
        actual = self.project(np.array([[2., 0., 8.], [0., 2., 4.], [1/16, 0., 1.]]))
        np.testing.assert_array_equal(actual[12, 20], (120, 45, 80))
        np.testing.assert_array_equal(actual[12, 24], (40, 100, 220))
        np.testing.assert_array_equal(actual[10, 8], (5, 6, 7))

    def test_inverse_horizon_outside_board_cannot_repeat_origin_color(self):
        self.overlay[0, 0] = (45, 39, 78, 255)
        actual = self.project(np.array([[1., 0., 0.], [0., 1., 0.], [1/16, 0., 1.]]))
        np.testing.assert_array_equal(actual[0, 0], (45, 39, 78))
        np.testing.assert_array_equal(actual[5, 8], (120, 45, 80))
        np.testing.assert_array_equal(actual[:, 16:], self.frame[:, 16:])

    def test_partial_and_complete_offscreen_projection(self):
        self.overlay[1, 1] = (50, 20, 10, 255)
        expected = self.frame.copy()
        expected[2, 1] = (120, 45, 80)
        np.testing.assert_array_equal(self.project(translation(-15, -8)), expected)
        np.testing.assert_array_equal(self.project(translation(100, 80)), self.frame)

    def test_premultiplied_color_is_added_once(self):
        self.overlay[10, 16] = (100, 50, 20, 128)
        actual = self.project(np.eye(3))
        # (100, 50, 20) + (10, 80, 200) * 127/255.
        np.testing.assert_array_equal(actual[10, 16], (105, 90, 120))
        self.overlay.fill(0)
        np.testing.assert_array_equal(self.project(np.eye(3)), self.frame)

    def test_all_background_and_alpha_bytes_match_float_reference(self):
        alpha, background = np.indices((256, 256), dtype=np.uint8)
        frame = np.stack([background] * 3, axis=2)
        overlay = np.stack([alpha, alpha // 2, alpha // 3, alpha], axis=2)
        result = replace(frame_result(ACROSS, rows=16, cols=16, size=16),
                         image_width=256, image_height=256)
        expected = overlay[:, :, :3] + (1 - alpha[:, :, None] / 255.) * frame
        expected = np.clip(np.rint(expected), 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(project_and_composite(frame, overlay, result), expected)

    def test_half_pixel_edges_have_no_dark_halo(self):
        self.frame.fill(255)
        self.overlay[10, 16] = (0, 0, 255, 255)
        actual = self.project(translation(.5, 0))
        for x in (16, 17):
            np.testing.assert_array_equal(actual[10, x], (127, 127, 255))
        self.assertTrue(np.all(actual[:, :, 2] == 255))

    def test_homogeneous_scale_equivalence(self):
        matrix = np.array([[2., 0., 8.], [0., 2., 4.], [1/16, 0., 1.]])
        expected = self.project(matrix)
        self.assertFalse(np.array_equal(expected, self.frame))
        for scale in (-1., 1e-200, -1e-200, 1e200, -1e200):
            with self.subTest(scale=scale):
                np.testing.assert_array_equal(self.project(matrix * scale), expected)

    def test_missing_nonfinite_malformed_and_degenerate_mappings(self):
        for matrix in (None, np.eye(2), np.zeros((3, 3)), np.ones((3, 3)),
                       np.eye(3, dtype=object), np.eye(3, dtype=complex),
                       np.diag([1., np.nan, 1.]), np.diag([np.inf, 1., 1.]),
                       np.diag([1., 1e-20, 1.])):
            with self.subTest(matrix=matrix):
                np.testing.assert_array_equal(self.project(matrix), self.frame)

    def test_projective_denominator_crosses_or_touches_board(self):
        self.overlay[:] = (100, 50, 20, 128)
        for last_row in ((-1., 0., 20.), (0., -1., 31.), (-1., -1., 70.),
                         (-1., 0., 47. + 1e-12)):
            matrix = np.eye(3)
            matrix[2] = last_row
            with self.subTest(last_row=last_row):
                np.testing.assert_array_equal(self.project(matrix), self.frame)

    def test_frame_and_board_geometry_must_agree(self):
        for field, value in (("canonical_rows", None), ("canonical_cols", 5),
                             ("canonical_cell_size_px", 0), ("canonical_rows", 4.0),
                             ("canonical_board_width_px", 49), ("canonical_board_height_px", None),
                             ("image_width", 95), ("image_height", 71)):
            with self.subTest(field=field):
                result = replace(self.result, **{field: value})
                actual = project_and_composite(self.frame, self.overlay, result)
                np.testing.assert_array_equal(actual, self.frame)
        actual = project_and_composite(self.frame, self.overlay[:-1], self.result)
        np.testing.assert_array_equal(actual, self.frame)

    def test_invalid_images_and_mirror_option(self):
        for frame in (None, self.frame[:0], self.frame[:, :, 0], self.frame.astype(float),
                      self.overlay):
            with self.assertRaises(ValueError):
                project_and_composite(frame, self.overlay, self.result)
        for overlay in (self.frame, self.overlay[:, :0], self.overlay.astype(float),
                        self.overlay[:, :, 0], "invalid"):
            with self.assertRaises(ValueError):
                project_and_composite(self.frame, overlay, self.result)
        self.overlay[0, 0] = (0, 0, 80, 40)
        with self.assertRaises(ValueError):
            project_and_composite(self.frame, self.overlay, self.result)
        with self.assertRaises(TypeError):
            project_and_composite(self.frame, None, self.result, mirror="false")

    def test_no_stale_pixels_after_loss_or_replacement(self):
        first = self.project(np.eye(3))
        self.assertFalse(np.array_equal(first, self.frame))
        self.frame.fill(39)
        for changes in (dict(tracking_valid=False), dict(results_trusted=False),
                        dict(orientation_resolved=False), dict(replacement_suspected=True),
                        dict(replacement_confirmed=True)):
            with self.subTest(changes=changes):
                result = replace(self.result, **changes)
                clean = project_and_composite(self.frame, self.overlay, result)
                np.testing.assert_array_equal(clean, self.frame)
                self.assertFalse(np.shares_memory(clean, self.frame))
        np.testing.assert_array_equal(
            project_and_composite(self.frame, None, self.result), self.frame,
        )

    def test_mirror_flips_whole_display_even_when_untrusted(self):
        self.frame[:, :5] = 255
        for trusted in (True, False):
            result = replace(self.result, results_trusted=trusted)
            normal = project_and_composite(self.frame, self.overlay, result)
            mirrored = project_and_composite(self.frame, self.overlay, result, mirror=True)
            np.testing.assert_array_equal(mirrored, normal[:, ::-1])

    def test_pose_updates_reuse_cached_overlay_despite_quality_rejection(self):
        renderer = CanonicalOverlayRenderer()
        overlay = renderer.render(self.result)
        self.assertIsNotNone(overlay)
        corners = np.float32([[0, 0], [47, 0], [47, 31], [0, 31]])
        quality = TemporalQualityGate().evaluate(
            corners, np.zeros((32, 48), np.uint8), tracking_valid=True, rows=4, cols=6,
        )
        self.assertFalse(quality.recognition_eligible)
        moved = replace(self.result, frame_id=11, quality_result=quality,
                        board_to_frame_homography=translation(40, 20))
        self.assertIs(renderer.render(moved), overlay)
        before = project_and_composite(self.frame, overlay, self.result)
        after = project_and_composite(self.frame, overlay, moved)
        self.assertFalse(np.array_equal(before, self.frame))
        np.testing.assert_array_equal(after[20:52, 40:88], before[:32, :48])
        np.testing.assert_array_equal(after[:, :40], self.frame[:, :40])

    def test_read_only_inputs_are_preserved(self):
        matrix = translation(2, 3)
        matrix[2, 0] = .01
        self.overlay[0, 0] = (1, 2, 3, 4)
        inputs = (self.frame, self.overlay, matrix)
        copies = [array.copy() for array in inputs]
        for array in inputs:
            array.setflags(write=False)
        output = self.project(matrix)
        output.fill(0)
        for array, expected in zip(inputs, copies):
            np.testing.assert_array_equal(array, expected)


if __name__ == "__main__":
    unittest.main()
