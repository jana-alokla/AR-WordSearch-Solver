"""Live letter-based puzzle changes and offline appearance benchmarks."""
from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from enum import Enum, auto
import math
from numbers import Real
from time import perf_counter

import cv2
import numpy as np

from .letter_reader import Candidate, LetterReading
from .temporal import FrameQualityResult


@dataclass(frozen=True)
class PuzzleReplacementConfig:
    """Provisional image and temporal thresholds; calibrate with camera data.

    The 0.78 normalized-correlation cutoff, 0.35 changed-cell fraction, and
    three-of-four quadrant requirement favor broad glyph-pattern changes over
    local marks. Requiring 65% comparable cells permits roughly 25% unavailable
    cells while retaining evidence. Three eligible confirmations reject a
    transient appearance change. These are synthetic-test starting points, not
    camera-calibrated guarantees.
    """

    min_grid_size: int = 8
    max_grid_size: int = 16
    cell_border_fraction: float = 0.10
    fingerprint_size: int = 28
    alignment_tolerance_px: int = 2
    min_cell_standard_deviation: float = 5.0
    min_reference_cell_fraction: float = 0.65
    min_comparable_cell_fraction: float = 0.65
    changed_similarity_threshold: float = 0.78
    min_changed_cell_fraction: float = 0.35
    min_changed_cells: int = 8
    min_changed_region_fraction: float = 0.25
    min_changed_cells_per_region: int = 3
    min_changed_regions: int = 3
    replacement_confirmations: int = 3
    min_letter_confidence: float = 0.65
    min_letter_margin: float = 0.05
    min_content_comparable_cell_fraction: float = 0.50
    min_content_changed_cell_fraction: float = 0.35
    min_content_changed_cells: int = 8
    min_content_changed_regions: int = 3
    max_content_unchanged_cell_fraction: float = 0.10

    def __post_init__(self) -> None:
        if (type(self.min_grid_size) is not int or type(self.max_grid_size) is not int
                or self.min_grid_size < 1 or self.max_grid_size < self.min_grid_size):
            raise ValueError("grid-size bounds must be positive and ordered")
        if (type(self.fingerprint_size) is not int or self.fingerprint_size < 8
                or type(self.alignment_tolerance_px) is not int
                or self.alignment_tolerance_px < 0
                or 2 * self.alignment_tolerance_px >= self.fingerprint_size):
            raise ValueError("invalid fingerprint size or alignment tolerance")
        if (isinstance(self.cell_border_fraction, bool)
                or not isinstance(self.cell_border_fraction, Real)
                or not math.isfinite(float(self.cell_border_fraction))
                or not 0 <= self.cell_border_fraction < 0.4):
            raise ValueError("cell_border_fraction must be in [0,0.4)")
        if (isinstance(self.min_cell_standard_deviation, bool)
                or not isinstance(self.min_cell_standard_deviation, Real)
                or not math.isfinite(float(self.min_cell_standard_deviation))
                or self.min_cell_standard_deviation <= 0):
            raise ValueError("min_cell_standard_deviation must be positive")
        for name in (
            "min_reference_cell_fraction",
            "min_comparable_cell_fraction",
            "min_changed_region_fraction",
            "min_content_comparable_cell_fraction",
        ):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(float(value)) or not 0 < value <= 1):
                raise ValueError(f"{name} must be in (0,1]")
        for name in (
            "changed_similarity_threshold",
            "min_changed_cell_fraction",
            "min_content_changed_cell_fraction",
            "max_content_unchanged_cell_fraction",
            "min_letter_confidence", "min_letter_margin",
        ):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(float(value)) or not 0 <= value <= 1):
                raise ValueError(f"{name} must be in [0,1]")
        for name in ("min_changed_cells", "min_changed_cells_per_region",
                     "min_changed_regions", "replacement_confirmations",
                     "min_content_changed_cells", "min_content_changed_regions"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.min_changed_regions > 4 or self.min_content_changed_regions > 4:
            raise ValueError("changed-region limits cannot exceed four quadrants")


class ReplacementStatus(Enum):
    REFERENCE_INITIALIZED = auto()
    NO_REFERENCE = auto()
    INSUFFICIENT_EVIDENCE = auto()
    UNCHANGED = auto()
    SUSPECTED_REPLACEMENT = auto()
    REPLACEMENT_CONFIRMED = auto()
    GRID_DIMENSION_CHANGED = auto()
    CANONICAL_MISMATCH = auto()
    INVALID_OBSERVATION = auto()


@dataclass(frozen=True)
class PuzzleReplacementResult:
    reference_available: bool
    observation_valid: bool
    status: ReplacementStatus
    changed_cell_count: int
    changed_cell_fraction: float | None
    comparable_cell_count: int
    comparable_cell_fraction: float
    changed_cells_by_quadrant: tuple[int, int, int, int]
    comparable_cells_by_quadrant: tuple[int, int, int, int]
    changed_quadrants: int
    consecutive_replacement_confirmations: int
    replacement_confirmed: bool
    rejection_reason: str | None
    reset_reason: str | None
    processing_time_ms: float
    similarity_min: float | None = None
    similarity_p10: float | None = None
    similarity_median: float | None = None
    similarity_p90: float | None = None
    similarity_max: float | None = None
    changed_letter_count: int = 0
    changed_letter_fraction: float | None = None
    comparable_letter_count: int = 0
    comparable_letter_fraction: float = 0.0
    changed_letters_by_quadrant: tuple[int, int, int, int] = (0, 0, 0, 0)
    changed_letter_quadrants: int = 0
    consecutive_content_confirmations: int = 0
    content_evidence_status: str = "unavailable"
    letter_observation_frame_id: int | None = None
    reanchor_frame_id: int | None = None
    reanchor_accepted: bool | None = None
    reanchor_max_corner_displacement_px: float | None = None
    canonical_cell_identity: str | None = None
    canonical_correspondence_valid: bool | None = None


class PuzzleReplacementDetector:
    """Track changes to reliable letters in live mode.

    The separate image API supports historical appearance benchmarks.

    Each cell is mean/contrast normalized and compared by normalized
    cross-correlation, with optional small-translation search. The correlation
    tolerates linear brightness/contrast changes and slight rectification
    shifts, but similar glyphs, severe shadows, blur, or large cell misalignment
    can still cause errors.
    """

    def __init__(self, config: PuzzleReplacementConfig | None = None) -> None:
        if config is not None and not isinstance(config, PuzzleReplacementConfig):
            raise TypeError("config must be a PuzzleReplacementConfig")
        self.config = config if config is not None else PuzzleReplacementConfig()
        self._clear_reference(None)

    @property
    def reference_available(self) -> bool:
        return self._reference is not None or self._trusted_letter_matrix is not None

    @property
    def replacement_confirmed(self) -> bool:
        return self._confirmed_result is not None

    def reset(self, *, reason: str = "manual") -> PuzzleReplacementResult:
        """Discard the reference and all confirmation state."""
        started = perf_counter()
        if not isinstance(reason, str) or not reason:
            raise ValueError("reason must be a nonempty string")
        self._clear_reference(reason)
        return self._result(started, observation_valid=False, status=ReplacementStatus.NO_REFERENCE,
                            rejection_reason=reason)

    def _clear_reference(self, reason: str | None) -> None:
        self._reference = None
        self._rows = None
        self._cols = None
        self._orientation_angle = None
        self._canonical_cell_identity = None
        self._trusted_letter_matrix = None
        self._last_reset_reason = reason
        self._consecutive_confirmations = 0
        self._last_content_frame_id = None
        self._confirmed_result = None

    def initialize_letters(self, matrix: tuple[str, ...]) -> PuzzleReplacementResult:
        """Keep only the first trusted letter consensus for this puzzle."""
        started = perf_counter()
        self._clear_reference(None)
        self._trusted_letter_matrix = matrix
        self._rows, self._cols = len(matrix), len(matrix[0])
        return self._result(started, observation_valid=True,
                            status=ReplacementStatus.REFERENCE_INITIALIZED)

    def observe_letters(self, readings, frame_id: int, *, reanchor_frame_id=None,
                        reanchor_accepted=None, reanchor_max_corner_displacement_px=None,
                        canonical_cell_identity=None) -> PuzzleReplacementResult:
        """Require distributed changes in consecutive distinct, eligible reads."""
        started = perf_counter()
        if self._confirmed_result is not None:
            return self._confirmed_result
        if self._trusted_letter_matrix is None:
            return self._result(started, observation_valid=False, status=ReplacementStatus.NO_REFERENCE)
        matches, reason, content = self._letter_content_evidence(
            readings, letter_observation_frame_id=frame_id, current_frame_id=frame_id,
            max_observation_age=0, rows=self._rows, cols=self._cols,
        )
        if content["content_evidence_status"] == "changed":
            self._consecutive_confirmations += 1
            status = (ReplacementStatus.REPLACEMENT_CONFIRMED
                      if self._consecutive_confirmations >= self.config.replacement_confirmations
                      else ReplacementStatus.SUSPECTED_REPLACEMENT)
        else:
            self._consecutive_confirmations = 0
            status = ReplacementStatus.UNCHANGED if matches else ReplacementStatus.INSUFFICIENT_EVIDENCE
        result = self._result(
            started, observation_valid=status is not ReplacementStatus.INSUFFICIENT_EVIDENCE,
            status=status, rejection_reason=reason, letter_observation_frame_id=frame_id,
            reanchor_frame_id=reanchor_frame_id, reanchor_accepted=reanchor_accepted,
            reanchor_max_corner_displacement_px=reanchor_max_corner_displacement_px,
            canonical_cell_identity=repr(canonical_cell_identity),
            canonical_correspondence_valid=canonical_cell_identity is not None, **content,
        )
        if result.replacement_confirmed:
            self._confirmed_result = result
        return result

    def initialize_reference(
        self,
        cell_images: Sequence[Sequence[np.ndarray | None]],
        *,
        quality: FrameQualityResult,
        trusted: bool,
        orientation_angle: int,
        canonical_cell_identity: Hashable,
        trusted_letter_matrix: Sequence[str] | None = None,
    ) -> PuzzleReplacementResult:
        """Set a trusted stable reference; invalid input leaves prior state intact."""
        started = perf_counter()
        if type(trusted) is not bool or not trusted:
            return self._initialization_rejection(started, "reference_requires_trusted_board")
        reason = self._quality_rejection(quality)
        if reason is not None:
            return self._initialization_rejection(started, reason)
        if not self._valid_context(orientation_angle, canonical_cell_identity):
            return self._initialization_rejection(
                started,
                "invalid_canonical_orientation_or_cell_identity",
                status=ReplacementStatus.CANONICAL_MISMATCH,
            )

        fingerprints, rows, cols, error = self._fingerprint_grid(
            cell_images, check_reference_dimensions=False,
        )
        if error is not None:
            return self._initialization_rejection(
                started, error, status=ReplacementStatus.INVALID_OBSERVATION,
            )
        letter_matrix, letter_error = self._normalize_letter_matrix(
            trusted_letter_matrix, rows, cols,
        )
        if letter_error is not None:
            return self._initialization_rejection(
                started, letter_error, status=ReplacementStatus.INVALID_OBSERVATION,
            )
        valid_count = sum(feature is not None for row in fingerprints for feature in row)
        total = rows * cols
        fraction = valid_count / total
        if fraction < self.config.min_reference_cell_fraction:
            return self._initialization_rejection(
                started,
                "insufficient_reference_cells",
                comparable_cell_count=valid_count,
                comparable_cell_fraction=fraction,
            )

        self._clear_reference(None)
        self._reference = fingerprints
        self._rows, self._cols = rows, cols
        self._orientation_angle = orientation_angle
        self._canonical_cell_identity = canonical_cell_identity
        self._trusted_letter_matrix = letter_matrix
        return self._result(
            started,
            observation_valid=True,
            status=ReplacementStatus.REFERENCE_INITIALIZED,
            comparable_cell_count=valid_count,
            comparable_cell_fraction=fraction,
        )

    def observe(
        self,
        cell_images: Sequence[Sequence[np.ndarray | None]],
        *,
        quality: FrameQualityResult,
        orientation_angle: int,
        canonical_cell_identity: Hashable,
        letter_readings: Sequence[Sequence[LetterReading | None]] | None = None,
        letter_observation_frame_id: int | None = None,
        current_frame_id: int | None = None,
        max_letter_observation_age_frames: int | None = None,
        reanchor_frame_id: int | None = None,
        reanchor_accepted: bool | None = None,
        reanchor_max_corner_displacement_px: float | None = None,
        canonical_correspondence_valid: bool | None = None,
    ) -> PuzzleReplacementResult:
        """Compare one stable, sharp canonical cell grid to the fixed reference."""
        started = perf_counter()
        if self._confirmed_result is not None:
            return replace(self._confirmed_result, processing_time_ms=(perf_counter() - started) * 1000)

        def reject(status, reason, **context):
            # A broken evidence sequence cannot contribute to replacement.
            self._consecutive_confirmations = 0
            return self._result(started, observation_valid=False, status=status,
                                rejection_reason=reason, **context)

        reason = self._quality_rejection(quality)
        if reason is not None:
            return reject(ReplacementStatus.INSUFFICIENT_EVIDENCE, reason)
        if not self._valid_context(orientation_angle, canonical_cell_identity):
            return reject(ReplacementStatus.CANONICAL_MISMATCH,
                          "invalid_canonical_orientation_or_cell_identity")
        if self.reference_available and (
            orientation_angle != self._orientation_angle
            or canonical_cell_identity != self._canonical_cell_identity
        ):
            return reject(ReplacementStatus.CANONICAL_MISMATCH,
                          "canonical_orientation_or_cell_identity_changed")

        fingerprints, rows, cols, error = self._fingerprint_grid(cell_images)
        if error == "grid_dimensions_changed":
            return reject(ReplacementStatus.GRID_DIMENSION_CHANGED, error)
        if error is not None:
            return reject(ReplacementStatus.INVALID_OBSERVATION, error)
        if self._reference is None:
            valid = sum(cell is not None for row in fingerprints for cell in row)
            if valid / (rows * cols) < self.config.min_comparable_cell_fraction:
                return reject(ReplacementStatus.INSUFFICIENT_EVIDENCE, "insufficient_comparable_cells")
            return self._result(started, observation_valid=True, status=ReplacementStatus.NO_REFERENCE,
                                rejection_reason="reference_unavailable")

        context = {
            "reanchor_frame_id": reanchor_frame_id,
            "reanchor_accepted": reanchor_accepted,
            "reanchor_max_corner_displacement_px": reanchor_max_corner_displacement_px,
            "canonical_cell_identity": repr(canonical_cell_identity),
            "canonical_correspondence_valid": canonical_correspondence_valid,
        }
        if canonical_correspondence_valid is False:
            return reject(ReplacementStatus.CANONICAL_MISMATCH,
                          "canonical_correspondence_untrusted", **context)

        values = []
        changed_by_region = [0, 0, 0, 0]
        comparable_by_region = [0, 0, 0, 0]
        similarities = self._similarity_grid(self._reference, fingerprints)
        for row in range(rows):
            for col in range(cols):
                region = self._region(row, col, rows, cols)
                similarity = similarities[row][col]
                if similarity is None:
                    continue
                values.append(similarity)
                comparable_by_region[region] += 1
                if similarity < self.config.changed_similarity_threshold:
                    changed_by_region[region] += 1

        comparable_count = len(values)
        changed_count = sum(changed_by_region)
        comparable_fraction = comparable_count / (rows * cols)
        changed_fraction = (
            changed_count / comparable_count if comparable_count else None
        )
        matches, rejection_reason, content = self._letter_content_evidence(
            letter_readings,
            letter_observation_frame_id=letter_observation_frame_id,
            current_frame_id=current_frame_id,
            max_observation_age=max_letter_observation_age_frames,
            rows=rows,
            cols=cols,
        )
        config = self.config
        changed_regions = sum(
            changed >= max(config.min_changed_cells_per_region,
                           math.ceil(comparable * config.min_changed_region_fraction))
            for changed, comparable in zip(changed_by_region, comparable_by_region)
        )
        global_change = (changed_count >= config.min_changed_cells
                         and changed_fraction is not None
                         and changed_fraction >= config.min_changed_cell_fraction)

        # Only distributed appearance change backed by fresh changed letters
        # advances the streak. Matching letters veto even a large visual shift.
        confirmations = 0
        if comparable_fraction < config.min_comparable_cell_fraction:
            status = ReplacementStatus.INSUFFICIENT_EVIDENCE
            rejection_reason = "insufficient_comparable_cells"
        elif not global_change:
            status = ReplacementStatus.UNCHANGED
        elif matches:
            status = ReplacementStatus.UNCHANGED
            rejection_reason = "letter_content_matches_reference"
        else:
            status = ReplacementStatus.SUSPECTED_REPLACEMENT
            if (changed_regions >= config.min_changed_regions
                    and content["content_evidence_status"] == "changed"):
                confirmations = self._consecutive_confirmations + 1
                if confirmations >= config.replacement_confirmations:
                    status = ReplacementStatus.REPLACEMENT_CONFIRMED
        self._consecutive_confirmations = confirmations

        result = self._result(
            started,
            observation_valid=True,
            status=status,
            changed_cell_count=changed_count,
            changed_cell_fraction=changed_fraction,
            comparable_cell_count=comparable_count,
            comparable_cell_fraction=comparable_fraction,
            changed_cells_by_quadrant=tuple(changed_by_region),
            comparable_cells_by_quadrant=tuple(comparable_by_region),
            changed_quadrants=changed_regions,
            rejection_reason=rejection_reason,
            letter_observation_frame_id=letter_observation_frame_id,
            **self._similarity_summary(np.asarray(values, dtype=np.float64)),
            **content,
            **context,
        )
        if result.replacement_confirmed:
            self._confirmed_result = result
        return result

    def _initialization_rejection(
        self,
        started: float,
        reason: str,
        *,
        status: ReplacementStatus = ReplacementStatus.INSUFFICIENT_EVIDENCE,
        comparable_cell_count: int = 0,
        comparable_cell_fraction: float = 0.0,
    ) -> PuzzleReplacementResult:
        if self._confirmed_result is not None:
            return replace(
                self._confirmed_result,
                rejection_reason=reason,
                processing_time_ms=(perf_counter() - started) * 1000,
            )
        return self._result(
            started,
            observation_valid=False,
            status=status,
            comparable_cell_count=comparable_cell_count,
            comparable_cell_fraction=comparable_cell_fraction,
            rejection_reason=reason,
        )

    def _fingerprint_grid(
        self,
        cell_images: Sequence[Sequence[np.ndarray | None]],
        *,
        check_reference_dimensions: bool = True,
    ) -> tuple[
        tuple[tuple[np.ndarray | None, ...], ...] | None,
        int | None,
        int | None,
        str | None,
    ]:
        try:
            cells = tuple(tuple(row) for row in cell_images)
        except (TypeError, ValueError):
            return None, None, None, "invalid_cell_grid"
        rows = len(cells)
        cols = len(cells[0]) if rows else 0
        if not rows or not cols or any(len(row) != cols for row in cells):
            return None, rows or None, cols or None, "invalid_cell_grid"
        if not (self.config.min_grid_size <= rows <= self.config.max_grid_size
                and self.config.min_grid_size <= cols <= self.config.max_grid_size):
            return None, rows, cols, "unsupported_grid_dimensions"
        if (check_reference_dimensions and self._rows is not None
                and (rows, cols) != (self._rows, self._cols)):
            return None, rows, cols, "grid_dimensions_changed"
        fingerprints = tuple(
            tuple(self._fingerprint_cell(image) for image in row)
            for row in cells
        )
        return fingerprints, rows, cols, None

    @staticmethod
    def _normalize_letter_matrix(
        matrix: Sequence[str] | None,
        rows: int,
        cols: int,
    ) -> tuple[tuple[str, ...] | None, str | None]:
        if matrix is None:
            return None, None
        try:
            normalized = tuple(matrix)
        except TypeError:
            return None, "invalid_trusted_letter_matrix"
        if (len(normalized) != rows
                or any(not isinstance(row, str) or len(row) != cols
                       for row in normalized)
                or any(letter != "?" and not ("A" <= letter <= "Z")
                       for row in normalized for letter in row)):
            return None, "invalid_trusted_letter_matrix"
        return normalized, None

    def _letter_content_evidence(
        self,
        readings: Sequence[Sequence[LetterReading | None]] | None,
        *,
        letter_observation_frame_id: int | None,
        current_frame_id: int | None,
        max_observation_age: int | None,
        rows: int,
        cols: int,
    ) -> tuple[bool, str | None, dict[str, object]]:
        def unavailable(status, reason):
            return False, reason, {"content_evidence_status": status}

        reference = self._trusted_letter_matrix
        if reference is None:
            return unavailable("reference_unavailable", "trusted_letter_reference_unavailable")
        if readings is None or letter_observation_frame_id is None:
            return unavailable("unavailable", "content_evidence_unavailable")
        if type(letter_observation_frame_id) is not int or letter_observation_frame_id < 0:
            return unavailable("invalid_frame_id", "invalid_letter_observation_frame_id")
        if (self._last_content_frame_id is not None
                and letter_observation_frame_id <= self._last_content_frame_id):
            return unavailable("reused", "letter_observation_reused")
        if (type(current_frame_id) is not int or current_frame_id < 0
                or type(max_observation_age) is not int or max_observation_age < 0):
            return unavailable("invalid_freshness", "letter_observation_freshness_unavailable")
        age = current_frame_id - letter_observation_frame_id
        # A future ID cannot have been observed yet. Do not let it block
        # subsequent real frames, even though it fails the same age check.
        if age >= 0:
            self._last_content_frame_id = letter_observation_frame_id
        if age < 0 or age > max_observation_age:
            return unavailable("stale", "letter_observation_stale")
        try:
            current = tuple(tuple(row) for row in readings)
        except TypeError:
            current = ()
        if len(current) != rows or any(len(row) != cols for row in current):
            return unavailable("invalid_readings", "invalid_letter_observation_grid")

        comparable, changes = self._letter_differences(reference, current)
        count = sum(changes)
        fraction = count / comparable if comparable else None
        coverage = comparable / (rows * cols)
        regions = sum(n > 0 for n in changes)
        config = self.config
        sufficient = coverage >= config.min_content_comparable_cell_fraction
        matches = sufficient and fraction <= config.max_content_unchanged_cell_fraction
        reason = None
        if not sufficient:
            status = "insufficient_reliable_cells"
            reason = "insufficient_reliable_letter_evidence"
        elif (count >= config.min_content_changed_cells
              and fraction >= config.min_content_changed_cell_fraction
              and regions >= config.min_content_changed_regions):
            status = "changed"
        elif matches:
            status = "matches_reference"
        else:
            status = "mixed"
            reason = "letter_content_change_not_widespread"
        return matches, reason, {
            "changed_letter_count": count,
            "changed_letter_fraction": fraction,
            "comparable_letter_count": comparable,
            "comparable_letter_fraction": coverage,
            "changed_letters_by_quadrant": tuple(changes),
            "changed_letter_quadrants": regions,
            "content_evidence_status": status,
        }

    def _letter_differences(self, reference, current) -> tuple[int, list[int]]:
        """Compare a validated reading grid against known reference letters."""
        rows, cols = len(reference), len(reference[0])
        comparable_count = 0
        changed_by_quadrant = [0, 0, 0, 0]
        for row in range(rows):
            for col in range(cols):
                reference_letter = reference[row][col]
                reading = current[row][col]
                if reference_letter == "?" or not self._reliable_reading(reading):
                    continue
                comparable_count += 1
                if reading.letter != reference_letter:
                    changed_by_quadrant[self._region(row, col, rows, cols)] += 1
        return comparable_count, changed_by_quadrant

    def _reliable_reading(self, reading: LetterReading | None) -> bool:
        if not isinstance(reading, LetterReading):
            return False
        if (isinstance(reading.confidence, bool)
                or not isinstance(reading.confidence, Real)):
            return False
        if (not isinstance(reading.letter, str)
                or not isinstance(reading.candidates, tuple)
                or len(reading.letter) != 1
                or not ("A" <= reading.letter <= "Z")
                or not math.isfinite(float(reading.confidence))
                or reading.confidence < self.config.min_letter_confidence):
            return False
        candidate_scores: dict[str, float] = {}
        for candidate in reading.candidates:
            if (not isinstance(candidate, Candidate)
                    or not isinstance(candidate.letter, str)
                    or isinstance(candidate.score, bool)
                    or not isinstance(candidate.score, Real)
                    or len(candidate.letter) != 1
                    or not "A" <= candidate.letter <= "Z"
                    or not math.isfinite(float(candidate.score))):
                continue
            candidate_scores[candidate.letter] = max(
                candidate_scores.get(candidate.letter, -1.0),
                float(candidate.score),
            )
        if reading.letter not in candidate_scores:
            return False
        alternatives = [
            score for letter, score in candidate_scores.items()
            if letter != reading.letter
        ]
        if not alternatives:
            return False
        margin = candidate_scores[reading.letter] - max(alternatives)
        return margin >= self.config.min_letter_margin

    @staticmethod
    def _similarity_summary(values: np.ndarray) -> dict[str, float | None]:
        if not values.size:
            return {}
        p10, median, p90 = np.percentile(values, [10, 50, 90])
        return {
            "similarity_min": float(np.min(values)),
            "similarity_p10": float(p10),
            "similarity_median": float(median),
            "similarity_p90": float(p90),
            "similarity_max": float(np.max(values)),
        }

    def _fingerprint_cell(self, image: np.ndarray | None) -> np.ndarray | None:
        if (not isinstance(image, np.ndarray) or image.ndim != 2
                or image.dtype != np.uint8 or min(image.shape, default=0) < 8
                or image.size == 0):
            return None
        height, width = image.shape
        border_y = int(round(height * self.config.cell_border_fraction))
        border_x = int(round(width * self.config.cell_border_fraction))
        y1 = height - border_y
        x1 = width - border_x
        roi = image[border_y:y1, border_x:x1]
        if roi.size == 0:
            return None
        interpolation = (
            cv2.INTER_AREA if max(roi.shape) > self.config.fingerprint_size
            else cv2.INTER_LINEAR
        )
        try:
            resized = cv2.resize(
                roi,
                (self.config.fingerprint_size, self.config.fingerprint_size),
                interpolation=interpolation,
            )
        except cv2.error:
            return None
        values = resized.astype(np.float32)
        deviation = float(values.std())
        if not math.isfinite(deviation) or deviation < self.config.min_cell_standard_deviation:
            return None
        normalized = (values - float(values.mean())) / deviation
        if not np.isfinite(normalized).all():
            return None
        return np.ascontiguousarray(normalized, dtype=np.float32)

    def _similarity_grid(
        self,
        reference_grid: tuple[tuple[np.ndarray | None, ...], ...],
        current_grid: tuple[tuple[np.ndarray | None, ...], ...],
    ) -> list[list[float | None]]:
        rows = len(reference_grid)
        cols = len(reference_grid[0])
        output: list[list[float | None]] = [
            [None for _ in range(cols)] for _ in range(rows)
        ]
        locations = [
            (row, col)
            for row in range(rows)
            for col in range(cols)
            if reference_grid[row][col] is not None
            and current_grid[row][col] is not None
        ]
        if not locations:
            return output
        reference = np.stack(
            [reference_grid[row][col] for row, col in locations],
        )
        current = np.stack(
            [current_grid[row][col] for row, col in locations],
        )
        tolerance = self.config.alignment_tolerance_px
        if tolerance:
            templates = reference[:, tolerance:-tolerance, tolerance:-tolerance]
        else:
            templates = reference
        count, patch_height, patch_width = templates.shape
        template_vectors = templates.reshape(count, -1)
        template_vectors = template_vectors - template_vectors.mean(axis=1, keepdims=True)
        template_norms = np.linalg.norm(template_vectors, axis=1)
        epsilon = np.finfo(np.float32).eps
        best = np.full(count, -1.0, dtype=np.float32)
        for y in range(2 * tolerance + 1):
            for x in range(2 * tolerance + 1):
                patches = current[
                    :, y:y + patch_height, x:x + patch_width
                ].reshape(count, -1)
                centered = patches - patches.mean(axis=1, keepdims=True)
                norms = np.linalg.norm(centered, axis=1)
                denominator = template_norms * norms
                numerator = np.sum(template_vectors * centered, axis=1)
                scores = np.divide(
                    numerator,
                    denominator,
                    out=np.full(count, -1.0, dtype=np.float32),
                    where=denominator > epsilon,
                )
                best = np.maximum(best, scores)
        for (row, col), score, template_norm in zip(
            locations, best, template_norms,
        ):
            if np.isfinite(score) and template_norm > epsilon:
                output[row][col] = float(np.clip(score, -1.0, 1.0))
        return output

    @staticmethod
    def _region(row: int, col: int, rows: int, cols: int) -> int:
        region_row = min(1, (2 * row) // rows)
        region_col = min(1, (2 * col) // cols)
        return region_row * 2 + region_col

    @staticmethod
    def _quality_rejection(quality: FrameQualityResult) -> str | None:
        if not isinstance(quality, FrameQualityResult):
            return "invalid_frame_quality"
        if quality.tracking_valid is not True:
            return "tracking_lost"
        if quality.geometrically_stable is not True:
            return "unstable_frame"
        if quality.sharp is not True:
            return "blurry_frame"
        if quality.recognition_eligible is not True:
            details = ",".join(reason.name.lower() for reason in quality.rejection_reasons)
            return f"frame_not_eligible:{details}" if details else "frame_not_eligible"
        return None

    @staticmethod
    def _valid_context(orientation_angle: int, cell_identity: Hashable) -> bool:
        if type(orientation_angle) is not int or orientation_angle not in (0, 90, 180, 270):
            return False
        try:
            hash(cell_identity)
        except TypeError:
            return False
        return True

    def _result(
        self,
        started: float,
        *,
        observation_valid: bool,
        status: ReplacementStatus,
        changed_cell_count: int = 0,
        changed_cell_fraction: float | None = None,
        comparable_cell_count: int = 0,
        comparable_cell_fraction: float = 0.0,
        changed_cells_by_quadrant: tuple[int, int, int, int] = (0, 0, 0, 0),
        comparable_cells_by_quadrant: tuple[int, int, int, int] = (0, 0, 0, 0),
        changed_quadrants: int = 0,
        rejection_reason: str | None = None,
        **diagnostics,
    ) -> PuzzleReplacementResult:
        return PuzzleReplacementResult(
            reference_available=self.reference_available,
            observation_valid=observation_valid,
            status=status,
            changed_cell_count=changed_cell_count,
            changed_cell_fraction=changed_cell_fraction,
            comparable_cell_count=comparable_cell_count,
            comparable_cell_fraction=comparable_cell_fraction,
            changed_cells_by_quadrant=changed_cells_by_quadrant,
            comparable_cells_by_quadrant=comparable_cells_by_quadrant,
            changed_quadrants=changed_quadrants,
            consecutive_replacement_confirmations=self._consecutive_confirmations,
            consecutive_content_confirmations=self._consecutive_confirmations,
            replacement_confirmed=status is ReplacementStatus.REPLACEMENT_CONFIRMED,
            rejection_reason=rejection_reason,
            reset_reason=self._last_reset_reason,
            processing_time_ms=(perf_counter() - started) * 1000,
            **diagnostics,
        )
