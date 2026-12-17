import unittest

import cv2
import numpy as np

from ar_wordsearch.preprocessing import apply_motion_blur
from ar_wordsearch.letter_reader import Candidate, LetterReading
from ar_wordsearch.puzzle_replacement import (
    PuzzleReplacementConfig,
    PuzzleReplacementDetector,
    ReplacementStatus,
)
from ar_wordsearch.temporal import FrameQualityResult, QualityRejectionReason


ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def frame_quality(*, stable=True, sharp=True, tracking=True):
    eligible = stable and sharp and tracking
    reasons = ()
    if not tracking:
        reasons = (QualityRejectionReason.TRACKING_LOST,)
    elif not stable:
        reasons = (QualityRejectionReason.UNSTABLE_MOTION,)
    elif not sharp:
        reasons = (QualityRejectionReason.BLURRY,)
    return FrameQualityResult(
        tracking_valid=tracking,
        geometrically_stable=stable,
        sharp=sharp,
        mean_corner_displacement_px=0.0 if stable else 4.0,
        max_corner_displacement_px=0.0 if stable else 8.0,
        normalized_mean_motion=0.0 if stable else 0.2,
        normalized_max_motion=0.0 if stable else 0.4,
        cumulative_mean_displacement_px=0.0 if stable else 4.0,
        cumulative_max_displacement_px=0.0 if stable else 8.0,
        cumulative_normalized_mean_motion=0.0 if stable else 0.2,
        cumulative_normalized_max_motion=0.0 if stable else 0.4,
        cell_pitch_px=20.0,
        blur_score=4000.0 if sharp else 100.0,
        consecutive_quality_confirmation_count=3 if eligible else 0,
        recognition_eligible=eligible,
        rejection_reasons=reasons,
    )


def render_cell(letter, *, size=48):
    image = np.full((size, size), 238, dtype=np.uint8)
    if letter is not None:
        scale = 1.0 if size >= 40 else 0.7
        thickness = 2 if size >= 40 else 1
        (width, height), baseline = cv2.getTextSize(
            letter, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness,
        )
        x = (size - width) // 2
        y = (size + height - baseline) // 2 + height
        cv2.putText(
            image, letter, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
            scale, 25, thickness, cv2.LINE_AA,
        )
    return image


def letter_board(seed=1, size=8):
    letters = letter_matrix(seed, size)
    return tuple(
        tuple(render_cell(letters[row][col]) for col in range(size))
        for row in range(size)
    )


def letter_matrix(seed=1, size=8):
    rng = np.random.default_rng(seed)
    letters = rng.choice(list(ALPHABET), size=(size, size))
    return tuple("".join(row.tolist()) for row in letters)


def letter_readings(matrix, *, unreliable=()):
    unreliable_cells = set(unreliable)
    return tuple(
        tuple(
            LetterReading(
                "?" if (row, col) in unreliable_cells else letter,
                0.30 if (row, col) in unreliable_cells else 0.95,
                () if (row, col) in unreliable_cells else (
                    Candidate(letter, 0.95),
                    Candidate("Z" if letter != "Z" else "Y", 0.20),
                ),
            )
            for col, letter in enumerate(line)
        )
        for row, line in enumerate(matrix)
    )


def occlude_cells(board, cells):
    result = [list(row) for row in board]
    for row, col in cells:
        result[row][col] = None
    return tuple(tuple(row) for row in result)


class TestPuzzleReplacementDetector(unittest.TestCase):
    def setUp(self):
        self.detector = PuzzleReplacementDetector()
        self.reference = letter_board(11)
        self.reference_matrix = letter_matrix(11)
        self.frame_id = 0
        initialized = self.detector.initialize_reference(
            self.reference,
            quality=frame_quality(),
            trusted=True,
            orientation_angle=0,
            canonical_cell_identity="canonical-0",
            trusted_letter_matrix=self.reference_matrix,
        )
        self.assertEqual(initialized.status, ReplacementStatus.REFERENCE_INITIALIZED)

    def observe(self, cells, **kwargs):
        frame_id = kwargs.pop("frame_id", self.frame_id)
        self.frame_id = max(self.frame_id, frame_id + 1)
        matrix = kwargs.pop("letters", self.reference_matrix)
        readings = kwargs.pop("letter_readings", letter_readings(matrix))
        return self.detector.observe(
            cells,
            quality=kwargs.pop("quality", frame_quality()),
            orientation_angle=kwargs.pop("orientation_angle", 0),
            canonical_cell_identity=kwargs.pop(
                "canonical_cell_identity", "canonical-0",
            ),
            letter_readings=readings,
            letter_observation_frame_id=frame_id,
            current_frame_id=frame_id,
            max_letter_observation_age_frames=0,
            **kwargs,
        )

    def test_identical_puzzle_is_unchanged(self):
        result = self.observe(self.reference)
        self.assertEqual(result.status, ReplacementStatus.UNCHANGED)
        self.assertEqual(result.changed_cell_count, 0)
        self.assertEqual(result.changed_cell_fraction, 0.0)
        self.assertEqual(result.comparable_cell_count, 64)
        self.assertEqual(result.comparable_cell_fraction, 1.0)
        self.assertTrue(result.observation_valid)
        self.assertFalse(result.replacement_confirmed)

    def test_different_puzzle_at_same_geometry_is_suspected_then_confirmed(self):
        replacement = letter_board(29)
        results = [
            self.observe(replacement, letters=letter_matrix(29))
            for _ in range(3)
        ]
        self.assertEqual(results[0].status, ReplacementStatus.SUSPECTED_REPLACEMENT)
        self.assertEqual(results[0].consecutive_replacement_confirmations, 1)
        self.assertEqual(results[1].consecutive_replacement_confirmations, 2)
        self.assertEqual(results[2].status, ReplacementStatus.REPLACEMENT_CONFIRMED)
        self.assertTrue(results[2].replacement_confirmed)
        self.assertEqual(results[2].consecutive_replacement_confirmations, 3)
        self.assertGreaterEqual(results[2].changed_cell_fraction, 0.35)
        self.assertGreaterEqual(results[2].changed_quadrants, 3)

    def test_changed_cells_are_spatially_distributed(self):
        replacement = letter_board(29)
        result = self.observe(replacement)
        self.assertEqual(result.changed_quadrants, 4)
        self.assertTrue(all(count > 0 for count in result.changed_cells_by_quadrant))

    def test_localized_appearance_changes_do_not_confirm_replacement(self):
        changed = [list(row) for row in self.reference]
        for row, col in ((0, 0), (1, 1), (2, 2), (3, 3)):
            changed[row][col] = render_cell("Z")
        for _ in range(4):
            result = self.observe(tuple(tuple(row) for row in changed))

        self.assertEqual(result.status, ReplacementStatus.UNCHANGED)
        self.assertEqual(result.consecutive_replacement_confirmations, 0)
        self.assertLess(result.changed_cell_fraction, 0.35)

    def test_global_brightness_and_contrast_changes_remain_unchanged(self):
        adjusted = tuple(
            tuple(np.clip(cell.astype(np.float32) * 0.62 + 63, 0, 255).astype(np.uint8)
                  for cell in row)
            for row in self.reference
        )
        result = self.observe(adjusted)
        self.assertEqual(result.status, ReplacementStatus.UNCHANGED)
        self.assertLess(result.changed_cell_fraction, 0.10)

    def test_uneven_illumination_and_shadow_remain_unchanged(self):
        shaded = []
        for row in self.reference:
            shaded_row = []
            for image in row:
                height, width = image.shape
                light = np.linspace(0.62, 1.0, width, dtype=np.float32)[None, :]
                shadow = np.ones((height, width), dtype=np.float32)
                shadow[height // 3:2 * height // 3, width // 3:2 * width // 3] *= 0.82
                result = np.clip(image.astype(np.float32) * light * shadow + 20, 0, 255)
                shaded_row.append(result.astype(np.uint8))
            shaded.append(tuple(shaded_row))
        result = self.observe(tuple(shaded))
        self.assertEqual(result.status, ReplacementStatus.UNCHANGED)
        self.assertLess(result.changed_cell_fraction, 0.20)

    def test_small_rectification_translation_is_tolerated(self):
        moved = tuple(
            tuple(cv2.warpAffine(
                cell,
                np.float32([[1, 0, 1], [0, 1, -1]]),
                (cell.shape[1], cell.shape[0]),
                borderValue=238,
            ) for cell in row)
            for row in self.reference
        )
        result = self.observe(moved)
        self.assertEqual(result.status, ReplacementStatus.UNCHANGED)
        self.assertLess(result.changed_cell_fraction, 0.15)

    def test_minor_reanchor_motion_and_photometric_changes_are_not_replacement(self):
        moved = tuple(
            tuple(cv2.warpAffine(
                cell,
                np.float32([[1, 0, 2], [0, 1, -2]]),
                (cell.shape[1], cell.shape[0]),
                borderValue=238,
            ) for cell in row)
            for row in self.reference
        )
        adjusted = tuple(
            tuple(np.clip(
                cell.astype(np.float32) * 0.72 + 38, 0, 255,
            ).astype(np.uint8) for cell in row)
            for row in moved
        )
        result = self.observe(
            adjusted,
            reanchor_frame_id=17,
            reanchor_accepted=True,
            reanchor_max_corner_displacement_px=4.2,
            canonical_correspondence_valid=True,
        )

        self.assertEqual(result.status, ReplacementStatus.UNCHANGED)
        self.assertEqual(result.changed_cell_count, 0)
        self.assertEqual(result.reanchor_frame_id, 17)
        self.assertTrue(result.reanchor_accepted)
        self.assertAlmostEqual(result.reanchor_max_corner_displacement_px, 4.2)
        self.assertEqual(
            result.canonical_cell_identity, "'canonical-0'",
        )
        self.assertTrue(result.canonical_correspondence_valid)
        self.assertIsNotNone(result.similarity_median)
        self.assertLessEqual(result.similarity_min, result.similarity_median)
        self.assertLessEqual(result.similarity_median, result.similarity_max)

    def test_letter_content_contradicts_large_fingerprint_shift(self):
        shifted = tuple(
            tuple(cv2.warpAffine(
                cell,
                np.float32([[1, 0, 4], [0, 1, -4]]),
                (cell.shape[1], cell.shape[0]),
                borderValue=238,
            ) for cell in row)
            for row in self.reference
        )
        result = self.observe(shifted)

        self.assertGreaterEqual(result.changed_cell_fraction, 0.35)
        self.assertEqual(result.status, ReplacementStatus.UNCHANGED)
        self.assertEqual(result.content_evidence_status, "matches_reference")
        self.assertEqual(result.consecutive_replacement_confirmations, 0)

    def test_unreliable_letter_observations_cannot_confirm_replacement(self):
        replacement_cells = [list(row) for row in self.reference]
        matrix_rows = [list(row) for row in self.reference_matrix]
        changed_cells = []
        for region_row in range(2):
            for region_col in range(2):
                selected = 0
                for row in range(region_row * 4, region_row * 4 + 4):
                    for col in range(region_col * 4, region_col * 4 + 4):
                        if self.reference_matrix[row][col] != "Z" and selected < 8:
                            replacement_cells[row][col] = render_cell("Z")
                            matrix_rows[row][col] = "Z"
                            changed_cells.append((row, col))
                            selected += 1
        replacement = tuple(tuple(row) for row in replacement_cells)
        matrix = tuple("".join(row) for row in matrix_rows)
        readings = letter_readings(matrix, unreliable=changed_cells)
        results = [
            self.observe(
                replacement,
                letters=matrix,
                letter_readings=readings,
            )
            for _ in range(4)
        ]

        self.assertTrue(all(not result.replacement_confirmed for result in results))
        self.assertTrue(all(
            result.changed_letter_count == 0 for result in results
        ))
        self.assertTrue(all(
            result.content_evidence_status == "matches_reference"
            for result in results
        ))

    def test_reused_letter_frame_never_advances_confirmation(self):
        replacement = letter_board(29)
        matrix = letter_matrix(29)
        frame_id = self.frame_id
        readings = letter_readings(matrix)
        results = [
            self.observe(
                replacement,
                letters=matrix,
                letter_readings=readings,
                frame_id=frame_id,
            )
            for _ in range(3)
        ]

        self.assertEqual(results[0].consecutive_content_confirmations, 1)
        self.assertEqual(results[1].content_evidence_status, "reused")
        self.assertEqual(results[1].consecutive_content_confirmations, 0)
        self.assertFalse(any(result.replacement_confirmed for result in results))

    def test_future_letter_id_does_not_block_next_current_reading(self):
        board = letter_board(29)
        letters = letter_matrix(29)
        future = self.detector.observe(
            board, quality=frame_quality(), orientation_angle=0,
            canonical_cell_identity="canonical-0",
            letter_readings=letter_readings(letters),
            letter_observation_frame_id=100, current_frame_id=10,
            max_letter_observation_age_frames=2,
        )
        self.assertEqual(future.content_evidence_status, "stale")
        current = self.observe(board, letters=letters, frame_id=11)
        self.assertEqual(current.content_evidence_status, "changed")
        self.assertEqual(current.consecutive_content_confirmations, 1)

    def test_stale_letter_observations_do_not_count_as_change(self):
        replacement = letter_board(29)
        matrix = letter_matrix(29)
        results = [
            self.detector.observe(
                replacement,
                quality=frame_quality(),
                orientation_angle=0,
                canonical_cell_identity="canonical-0",
                letter_readings=letter_readings(matrix),
                letter_observation_frame_id=frame_id,
                current_frame_id=10,
                max_letter_observation_age_frames=2,
            )
            for frame_id in (1, 2, 3)
        ]

        self.assertTrue(all(result.content_evidence_status == "stale"
                            for result in results))
        self.assertTrue(all(result.changed_letter_count == 0 for result in results))
        self.assertTrue(all(result.consecutive_content_confirmations == 0
                            for result in results))
        self.assertFalse(any(result.replacement_confirmed for result in results))

    def test_appearance_change_without_letter_evidence_does_not_confirm(self):
        replacement = letter_board(29)
        results = [
            self.detector.observe(
                replacement,
                quality=frame_quality(),
                orientation_angle=0,
                canonical_cell_identity="canonical-0",
            )
            for _ in range(4)
        ]

        self.assertTrue(all(
            result.status is ReplacementStatus.SUSPECTED_REPLACEMENT
            for result in results
        ))
        self.assertTrue(all(
            result.consecutive_replacement_confirmations == 0
            for result in results
        ))
        self.assertTrue(all(not result.replacement_confirmed for result in results))

    def test_quarter_board_occlusion_is_not_replacement_evidence(self):
        occluded = occlude_cells(
            self.reference,
            [(row, col) for row in range(4) for col in range(4)],
        )
        result = self.observe(occluded)
        self.assertEqual(result.status, ReplacementStatus.UNCHANGED)
        self.assertEqual(result.comparable_cell_count, 48)
        self.assertEqual(result.changed_cell_count, 0)
        self.assertEqual(result.consecutive_replacement_confirmations, 0)

    def test_quarter_board_occlusion_during_replacement_still_requires_distribution(self):
        replacement = letter_board(29)
        partially_occluded = occlude_cells(
            replacement,
            [(row, col) for row in range(4) for col in range(4)],
        )
        result = self.observe(
            partially_occluded, letters=letter_matrix(29),
        )
        self.assertEqual(result.status, ReplacementStatus.SUSPECTED_REPLACEMENT)
        self.assertEqual(result.comparable_cell_count, 48)
        self.assertGreaterEqual(result.changed_quadrants, 3)

    def test_moving_occlusion_does_not_accumulate_false_confirmations(self):
        for offset in range(3):
            cells = [
                (row, (col + offset) % 8)
                for row in range(2)
                for col in range(8)
            ]
            result = self.observe(occlude_cells(self.reference, cells))
            self.assertEqual(result.status, ReplacementStatus.UNCHANGED)
            self.assertEqual(result.consecutive_replacement_confirmations, 0)

    def test_unstable_and_blurry_observations_do_not_count_as_replacement(self):
        replacement = letter_board(29)
        unstable = self.observe(replacement, quality=frame_quality(stable=False))
        blurry_images = tuple(
            tuple(cv2.GaussianBlur(cell, (9, 9), 2.0) for cell in row)
            for row in replacement
        )
        blurry = self.observe(blurry_images, quality=frame_quality(sharp=False))
        motion_blurred = tuple(
            tuple(apply_motion_blur(cell, kernel_size=11) for cell in row)
            for row in replacement
        )
        motion = self.observe(motion_blurred, quality=frame_quality(sharp=False))

        for result in (unstable, blurry, motion):
            self.assertEqual(result.status, ReplacementStatus.INSUFFICIENT_EVIDENCE)
            self.assertFalse(result.observation_valid)
            self.assertEqual(result.consecutive_replacement_confirmations, 0)
        self.assertEqual(unstable.rejection_reason, "unstable_frame")
        self.assertEqual(blurry.rejection_reason, "blurry_frame")

    def test_unavailable_or_low_information_cells_are_excluded(self):
        invalid = [list(row) for row in self.reference]
        for row in range(4):
            for col in range(8):
                invalid[row][col] = np.zeros((48, 48), dtype=np.uint8)
        result = self.observe(tuple(tuple(row) for row in invalid))

        self.assertEqual(result.status, ReplacementStatus.INSUFFICIENT_EVIDENCE)
        self.assertEqual(result.comparable_cell_count, 32)
        self.assertEqual(result.changed_cell_count, 0)
        self.assertEqual(result.rejection_reason, "insufficient_comparable_cells")

    def test_invalid_images_and_ragged_grids_are_handled_safely(self):
        cells = [list(row) for row in self.reference]
        cells[0][0] = np.zeros((10, 10, 3), dtype=np.uint8)
        result = self.observe(tuple(tuple(row) for row in cells))
        self.assertEqual(result.status, ReplacementStatus.UNCHANGED)
        self.assertEqual(result.comparable_cell_count, 63)

        invalid = self.observe((self.reference[0], self.reference[1][:-1]))
        self.assertEqual(invalid.status, ReplacementStatus.INVALID_OBSERVATION)
        self.assertEqual(invalid.rejection_reason, "invalid_cell_grid")

    def test_grid_dimensions_and_canonical_orientation_are_explicit_mismatches(self):
        other_size = letter_board(11, size=9)
        dimensions = self.observe(other_size)
        self.assertEqual(dimensions.status, ReplacementStatus.GRID_DIMENSION_CHANGED)
        self.assertEqual(dimensions.rejection_reason, "grid_dimensions_changed")

        orientation = self.observe(self.reference, orientation_angle=90)
        self.assertEqual(orientation.status, ReplacementStatus.CANONICAL_MISMATCH)
        self.assertEqual(
            orientation.rejection_reason,
            "canonical_orientation_or_cell_identity_changed",
        )
        identity = self.observe(self.reference, canonical_cell_identity="cells-2")
        self.assertEqual(identity.status, ReplacementStatus.CANONICAL_MISMATCH)

    def test_reset_and_explicit_new_reference_initialization(self):
        reset = self.detector.reset(reason="tracking_loss")
        self.assertFalse(reset.reference_available)
        self.assertEqual(reset.reset_reason, "tracking_loss")
        self.assertEqual(self.detector.replacement_confirmed, False)

        unavailable = self.observe(self.reference)
        self.assertEqual(unavailable.status, ReplacementStatus.NO_REFERENCE)
        initialized = self.detector.initialize_reference(
            self.reference,
            quality=frame_quality(),
            trusted=True,
            orientation_angle=0,
            canonical_cell_identity="canonical-0",
        )
        self.assertEqual(initialized.status, ReplacementStatus.REFERENCE_INITIALIZED)

    def test_reference_requires_trusted_stable_sharp_observation(self):
        detector = PuzzleReplacementDetector()
        untrusted = detector.initialize_reference(
            self.reference,
            quality=frame_quality(),
            trusted=False,
            orientation_angle=0,
            canonical_cell_identity="canonical-0",
        )
        self.assertFalse(untrusted.reference_available)
        self.assertEqual(untrusted.rejection_reason, "reference_requires_trusted_board")

        blurry = detector.initialize_reference(
            self.reference,
            quality=frame_quality(sharp=False),
            trusted=True,
            orientation_angle=0,
            canonical_cell_identity="canonical-0",
        )
        self.assertFalse(blurry.reference_available)
        self.assertEqual(blurry.rejection_reason, "blurry_frame")

    def test_reference_is_not_contaminated_by_suspected_replacement(self):
        replacement = letter_board(29)
        first = self.observe(replacement, letters=letter_matrix(29))
        second = self.observe(replacement, letters=letter_matrix(29))
        self.assertEqual(first.consecutive_replacement_confirmations, 1)
        self.assertEqual(second.consecutive_replacement_confirmations, 2)
        self.assertFalse(second.replacement_confirmed)

        reverted = self.observe(self.reference)
        self.assertEqual(reverted.status, ReplacementStatus.UNCHANGED)
        self.assertEqual(reverted.consecutive_replacement_confirmations, 0)

    def test_confirmed_signal_persists_until_reference_is_explicitly_reinitialized(self):
        replacement = letter_board(29)
        for _ in range(3):
            result = self.observe(replacement, letters=letter_matrix(29))
        self.assertTrue(result.replacement_confirmed)

        persistent = self.observe(self.reference, quality=frame_quality(sharp=False))
        self.assertEqual(persistent.status, ReplacementStatus.REPLACEMENT_CONFIRMED)
        self.assertTrue(persistent.replacement_confirmed)

        initialized = self.detector.initialize_reference(
            replacement,
            quality=frame_quality(),
            trusted=True,
            orientation_angle=0,
            canonical_cell_identity="canonical-0",
            trusted_letter_matrix=letter_matrix(29),
        )
        self.assertEqual(initialized.status, ReplacementStatus.REFERENCE_INITIALIZED)
        self.assertFalse(self.detector.replacement_confirmed)
        unchanged = self.observe(replacement)
        self.assertEqual(unchanged.status, ReplacementStatus.UNCHANGED)

    def test_input_images_are_not_modified(self):
        source = letter_board(29)
        copies = tuple(tuple(cell.copy() for cell in row) for row in source)
        self.observe(source)
        for row in range(8):
            for col in range(8):
                np.testing.assert_array_equal(source[row][col], copies[row][col])

    def test_supported_grid_sizes_from_eight_through_sixteen(self):
        for size in (8, 10, 12, 16):
            detector = PuzzleReplacementDetector()
            board = letter_board(3, size=size)
            reference = detector.initialize_reference(
                board,
                quality=frame_quality(),
                trusted=True,
                orientation_angle=0,
                canonical_cell_identity="grid",
            )
            result = detector.observe(
                board,
                quality=frame_quality(),
                orientation_angle=0,
                canonical_cell_identity="grid",
            )
            self.assertEqual(reference.status, ReplacementStatus.REFERENCE_INITIALIZED)
            self.assertEqual(result.status, ReplacementStatus.UNCHANGED)
            self.assertEqual(result.comparable_cell_count, size * size)

    def test_threshold_configuration_validation(self):
        with self.assertRaises(ValueError):
            PuzzleReplacementConfig(replacement_confirmations=0)
        with self.assertRaises(ValueError):
            PuzzleReplacementConfig(min_changed_regions=5)


if __name__ == "__main__":
    unittest.main()
