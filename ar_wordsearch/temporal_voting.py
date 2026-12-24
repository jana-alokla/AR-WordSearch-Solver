"""Bounded temporal voting for per-cell T3 letter readings."""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
import math
from numbers import Real

from .letter_reader import Candidate, LetterReading
from .temporal import FrameQualityResult


@dataclass(frozen=True)
class TemporalVotingConfig:
    """Provisional voting thresholds; validate them with camera data."""

    window_size: int = 5
    min_agreement: float = 0.60
    min_grid_size: int = 8
    max_grid_size: int = 16
    candidate_limit: int = 3

    def __post_init__(self) -> None:
        if type(self.window_size) is not int or self.window_size < 1:
            raise ValueError("window_size must be a positive integer")
        if (isinstance(self.min_agreement, bool)
                or not isinstance(self.min_agreement, Real)
                or not math.isfinite(float(self.min_agreement))
                or not 0 < self.min_agreement <= 1):
            raise ValueError("min_agreement must be in (0,1]")
        if (type(self.min_grid_size) is not int
                or type(self.max_grid_size) is not int
                or self.min_grid_size < 1
                or self.max_grid_size < self.min_grid_size):
            raise ValueError("grid-size bounds must be positive and ordered")
        if type(self.candidate_limit) is not int or not 1 <= self.candidate_limit <= 3:
            raise ValueError("candidate_limit must be between 1 and 3")


@dataclass(frozen=True)
class CandidateEvidence:
    """Aggregated T3 similarity evidence, not a probability."""

    letter: str
    observations: int
    top1_observations: int
    mean_similarity: float

    def as_candidate(self) -> Candidate:
        return Candidate(self.letter, self.mean_similarity)


@dataclass(frozen=True)
class CellVoteResult:
    letter: str
    agreement: float | None
    vote_count: int
    votes: tuple[tuple[str, int], ...]
    candidates: tuple[CandidateEvidence, ...]


@dataclass(frozen=True)
class TemporalVotingResult:
    consensus_matrix: tuple[str, ...]
    cells: tuple[tuple[CellVoteResult, ...], ...]
    consensus_readings: tuple[tuple[LetterReading, ...], ...]
    accepted_observations: int
    unresolved_cells: int
    consensus_ready: bool
    consensus_matrix_changed: bool
    rejection_reason: str | None

    @property
    def agreement(self) -> tuple[tuple[float | None, ...], ...]:
        return tuple(tuple(cell.agreement for cell in row) for row in self.cells)

    @property
    def vote_counts(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(cell.vote_count for cell in row) for row in self.cells)

    @property
    def candidate_evidence(
        self,
    ) -> tuple[tuple[tuple[CandidateEvidence, ...], ...], ...]:
        return tuple(tuple(cell.candidates for cell in row) for row in self.cells)


@dataclass(frozen=True)
class TemporalMatrixCommitConfig:
    """Conservative per-cell hysteresis after sliding-window voting."""

    correction_confirmations: int = 3
    min_letter_confidence: float = 0.65
    min_letter_margin: float = 0.05
    unanimous_min_letter_margin: float | None = None

    def __post_init__(self) -> None:
        if type(self.correction_confirmations) is not int or self.correction_confirmations < 1:
            raise ValueError("correction_confirmations must be a positive integer")
        for name in ("min_letter_confidence", "min_letter_margin"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(float(value)) or not 0 <= value <= 1):
                raise ValueError(f"{name} must be in [0,1]")
        margin = self.unanimous_min_letter_margin
        if margin is not None and (
            isinstance(margin, bool) or not isinstance(margin, Real)
            or not math.isfinite(float(margin)) or not 0 <= margin <= self.min_letter_margin
        ):
            raise ValueError("unanimous_min_letter_margin must be between zero and min_letter_margin")


@dataclass(frozen=True)
class TemporalMatrixCommitResult:
    consensus_matrix: tuple[str, ...]
    committed_matrix: tuple[str, ...] | None
    supporting_readings: tuple[tuple[LetterReading, ...], ...] | None
    consensus_coverage: float
    raw_recognition_coverage: float
    committed_coverage: float
    committed_matrix_changed: bool
    initialized: bool
    changed_cell_count: int
    pending_correction_cells: int
    rejection_reason: str | None
    _vote: TemporalVotingResult

    @property
    def cache_input(self) -> TemporalVotingResult | None:
        """Build the historical per-cell diagnostic view only when requested."""
        if self.committed_matrix is None:
            return None
        cells = []
        observations = self._vote.accepted_observations
        for source_row, readings in zip(self._vote.cells, self.supporting_readings):
            row = []
            for source, reading in zip(source_row, readings):
                letter = reading.letter
                agreement = None
                if letter != "?" and observations:
                    agreement = dict(source.votes).get(letter, 0) / observations
                candidates = tuple(
                    CandidateEvidence(c.letter, 1, int(c.letter == letter), float(c.score))
                    for c in reading.candidates
                )
                row.append(replace(source, letter=letter, agreement=agreement, candidates=candidates))
            cells.append(tuple(row))
        return TemporalVotingResult(
            self.committed_matrix, tuple(cells), self.supporting_readings, observations,
            sum(row.count("?") for row in self.committed_matrix),
            True, self.committed_matrix_changed, None,
        )


class TemporalMatrixCommitter:
    """Hold trusted letters through uncertain reads and confirm corrections."""

    def __init__(
        self,
        config: TemporalMatrixCommitConfig | None = None,
    ) -> None:
        if config is not None and not isinstance(config, TemporalMatrixCommitConfig):
            raise TypeError("config must be a TemporalMatrixCommitConfig")
        self.config = config if config is not None else TemporalMatrixCommitConfig()
        self.reset()

    @property
    def committed_matrix(self) -> tuple[str, ...] | None:
        return self._matrix

    def reset(self) -> None:
        self._matrix: tuple[str, ...] | None = None
        self._support: tuple[tuple[LetterReading, ...], ...] | None = None
        self._pending: dict[tuple[int, int], tuple[str, int]] = {}
        self._last_frame_id: int | None = None
        self._context: Hashable | None = None

    def observe(
        self,
        consensus: TemporalVotingResult,
        raw_readings: Sequence[Sequence[LetterReading | None]],
        *,
        frame_id: int,
        context: Hashable,
    ) -> TemporalMatrixCommitResult:
        if not isinstance(consensus, TemporalVotingResult):
            raise ValueError("consensus must be a TemporalVotingResult")
        if type(frame_id) is not int or frame_id < 0:
            raise ValueError("frame_id must be a nonnegative integer")
        try:
            hash(context)
            raw = tuple(tuple(row) for row in raw_readings)
        except TypeError as exc:
            raise ValueError("context and raw_readings must be valid") from exc
        rows = len(consensus.consensus_matrix)
        cols = len(consensus.consensus_matrix[0]) if rows else 0
        if (not rows or not cols
                or any(len(row) != cols for row in consensus.consensus_matrix)
                or len(raw) != rows
                or any(len(row) != cols for row in raw)):
            raise ValueError("consensus and raw readings must have matching shapes")
        reason = None
        changed_count = 0
        initialized = False
        if not consensus.consensus_ready:
            reason = "consensus_incomplete"
        elif self._last_frame_id is not None and frame_id <= self._last_frame_id:
            reason = "duplicate_or_out_of_order_frame"
        else:
            if self._context is not None and context != self._context:
                self.reset()
            self._context = context
            self._last_frame_id = frame_id
            if self._matrix is None:
                initialized = True
                self._matrix = tuple(consensus.consensus_matrix)
                self._support = tuple(tuple(row) for row in consensus.consensus_readings)
                changed_count = sum(len(row) - row.count("?") for row in self._matrix)
            else:
                changed_count = self._correct_letters(consensus, raw)

        total = rows * cols
        known = sum(rd is not None and rd.letter != "?" for row in raw for rd in row)
        coverage = 0.0
        if self._matrix is not None:
            coverage = 1.0 - sum(row.count("?") for row in self._matrix) / total
        return TemporalMatrixCommitResult(
            consensus_matrix=tuple(consensus.consensus_matrix),
            committed_matrix=self._matrix,
            supporting_readings=self._support,
            consensus_coverage=1.0 - consensus.unresolved_cells / total,
            raw_recognition_coverage=known / total,
            committed_coverage=coverage,
            committed_matrix_changed=initialized or changed_count > 0,
            initialized=initialized,
            changed_cell_count=changed_count,
            pending_correction_cells=len(self._pending),
            rejection_reason=reason,
            _vote=consensus,
        )

    def _correct_letters(self, consensus: TemporalVotingResult, raw) -> int:
        """Fill unknowns from the window. Require consecutive reads to overwrite."""
        matrix = [list(row) for row in self._matrix]
        support = [list(row) for row in self._support]
        changed = 0
        for r, row in enumerate(raw):
            for c, reading in enumerate(row):
                previous, count = self._pending.pop((r, c), (None, 0))
                committed = matrix[r][c]
                if committed == "?":
                    reading = consensus.consensus_readings[r][c]
                if not self._reliable(reading):
                    if committed == "?" or not self._unanimous_correction(consensus, r, c, reading):
                        continue
                if reading.letter != committed:
                    if committed != "?":
                        count = count + 1 if previous == reading.letter else 1
                        if count < self.config.correction_confirmations:
                            self._pending[r, c] = (reading.letter, count)
                            continue
                    matrix[r][c] = reading.letter
                    changed += 1
                support[r][c] = reading
        if changed:
            self._matrix = tuple("".join(row) for row in matrix)
        self._support = tuple(tuple(row) for row in support)
        return changed

    def _unanimous_correction(self, consensus: TemporalVotingResult, row: int, col: int,
                              reading: LetterReading | None) -> bool:
        margin = self.config.unanimous_min_letter_margin
        cell = consensus.cells[row][col]
        if (margin is None or reading is None or cell.letter != reading.letter
                or cell.agreement != 1.0 or cell.vote_count != consensus.accepted_observations
                or consensus.accepted_observations < 5):
            return False
        # A close template match can eventually correct an old character when
        # every recent observation backs the same strongly matching letter.
        threshold = max(.87, self.config.min_letter_confidence)
        voted = consensus.consensus_readings[row][col]
        return (self._reliable(reading, margin=margin, confidence=threshold)
                and self._reliable(voted, margin=margin, confidence=threshold))

    def _reliable(self, reading: LetterReading | None, *, margin: float | None = None,
                  confidence: float | None = None) -> bool:
        threshold = self.config.min_letter_confidence if confidence is None else confidence
        min_margin = self.config.min_letter_margin if margin is None else margin
        if (not isinstance(reading, LetterReading)
                or reading.letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                or reading.confidence < threshold):
            return False
        scores = {
            candidate.letter: float(candidate.score)
            for candidate in reading.candidates
        }
        primary_score = scores.get(reading.letter)
        if primary_score is None:
            return False
        alternatives = [
            score for letter, score in scores.items()
            if letter != reading.letter
        ]
        return not alternatives or (
            primary_score - max(alternatives) >= min_margin
        )

class TemporalLetterVoter:
    """Vote independently per cell across eligible, uniquely identified frames.

    Frame identifiers must increase for the lifetime of this voter, including
    across resets. A context change clears the window and rejects that frame;
    the next valid frame starts a fresh window.
    """

    def __init__(self, config: TemporalVotingConfig | None = None) -> None:
        if config is not None and not isinstance(config, TemporalVotingConfig):
            raise TypeError("config must be a TemporalVotingConfig")
        self.config = config if config is not None else TemporalVotingConfig()
        self._observations = deque(maxlen=self.config.window_size)
        self._last_frame_id: int | None = None
        self._context: tuple[Hashable, int, int, int, Hashable] | None = None
        self._published_matrix: tuple[str, ...] | None = None
        self._last_reset_reason = "initial"

    @property
    def accepted_observations(self) -> int:
        return len(self._observations)

    @property
    def last_reset_reason(self) -> str:
        return self._last_reset_reason

    def reset(self, *, reason: str = "manual") -> None:
        """Discard votes after tracking loss, replacement, or geometry changes.

        The reset preserves the frame-ID high-water mark to prevent replaying a
        frame and records ``reason`` for diagnostics.
        """
        if not isinstance(reason, str) or not reason:
            raise ValueError("reason must be a nonempty string")
        self._observations.clear()
        self._context = None
        self._published_matrix = None
        self._last_reset_reason = reason

    def observe(
        self,
        frame_id: int,
        readings: Sequence[Sequence[LetterReading | None]],
        quality: FrameQualityResult,
        *,
        puzzle_generation: Hashable,
        orientation_angle: int,
        orientation_resolved: bool,
        canonical_geometry_id: Hashable,
    ) -> TemporalVotingResult:
        """Add one recognition observation if its frame quality is eligible.

        ``canonical_geometry_id`` should change whenever row/column-to-board
        correspondence changes. Similarity scores are retained only as
        candidate evidence and are never treated as calibrated probabilities.
        """
        if type(frame_id) is not int or frame_id < 0:
            raise ValueError("frame_id must be a nonnegative integer")
        if self._last_frame_id is not None and frame_id <= self._last_frame_id:
            return self._snapshot(rejection_reason="duplicate_or_out_of_order_frame")
        self._last_frame_id = frame_id

        parsed, rows, cols, error = self._validate_readings(readings)
        def reject(reason, *, reset=None):
            if reset is not None:
                self.reset(reason=reset)
            return self._snapshot(rows=rows, cols=cols, rejection_reason=reason)

        if error is not None:
            if (self._context is not None and rows is not None and cols is not None
                    and (rows, cols) != self._context[1:3]):
                self.reset(reason="grid_dimensions_changed")
            return reject(error)
        if not isinstance(quality, FrameQualityResult):
            return reject("invalid_frame_quality")
        if quality.tracking_valid is not True:
            return reject("tracking_lost", reset="tracking_loss")
        if quality.recognition_eligible is not True:
            detail = ",".join(reason.name.lower() for reason in quality.rejection_reasons)
            suffix = f":{detail}" if detail else ""
            return reject(f"frame_not_eligible{suffix}")
        if orientation_resolved is not True:
            return reject("orientation_unresolved", reset="orientation_unresolved")
        if type(orientation_angle) is not int or orientation_angle not in (0, 90, 180, 270):
            return reject("invalid_orientation", reset="invalid_orientation")

        context = (puzzle_generation, rows, cols, orientation_angle, canonical_geometry_id)
        try:
            hash(context)
        except TypeError:
            return reject("invalid_context_identifier")
        if self._context is not None and context != self._context:
            return reject("voting_context_changed", reset="voting_context_changed")
        self._context = context
        self._observations.append(parsed)
        return self._snapshot()

    def _snapshot(
        self,
        *,
        rows: int | None = None,
        cols: int | None = None,
        rejection_reason: str | None = None,
    ) -> TemporalVotingResult:
        if self._context is not None:
            rows, cols = self._context[1], self._context[2]
        if rows is None or cols is None:
            rows = cols = 0

        cells: list[list[CellVoteResult]] = []
        readings: list[list[LetterReading]] = []
        matrix_rows: list[str] = []
        unresolved = 0
        ready = len(self._observations) == self.config.window_size
        for r in range(rows):
            cell_results = []
            cell_readings = []
            letters = []
            for c in range(cols):
                counts: Counter[str] = Counter()
                candidate_scores: dict[str, list[float]] = {}
                sources: dict[str, LetterReading] = {}
                for observation in self._observations:
                    reading = observation[r][c]
                    if reading is None or reading.letter == "?":
                        continue
                    counts[reading.letter] += 1
                    # Observations are oldest first. Equal confidence keeps
                    # the earliest real candidate tuple for tolerant search.
                    best = sources.get(reading.letter)
                    if best is None or reading.confidence > best.confidence:
                        sources[reading.letter] = reading
                    for candidate in reading.candidates:
                        candidate_scores.setdefault(candidate.letter, []).append(
                            float(candidate.score)
                        )

                vote_count = sum(counts.values())
                ordered_votes = tuple(sorted(counts.items()))
                agreement = None
                letter = "?"
                if vote_count:
                    ranked = counts.most_common()
                    winner_count = ranked[0][1]
                    tied = len(ranked) > 1 and ranked[1][1] == winner_count
                    # Unknown/missing cells remain in the denominator to avoid
                    # inflating agreement from sparse evidence.
                    agreement = winner_count / len(self._observations)
                    if (ready and not tied
                            and agreement >= self.config.min_agreement):
                        letter = ranked[0][0]
                evidence = [
                    CandidateEvidence(ch, len(scores), counts[ch], sum(scores) / len(scores))
                    for ch, scores in candidate_scores.items()
                ]
                evidence.sort(key=lambda item: (
                    -item.top1_observations, -item.observations, -item.mean_similarity, item.letter,
                ))
                candidates = tuple(evidence[:self.config.candidate_limit])
                cell_results.append(
                    CellVoteResult(letter, agreement, vote_count, ordered_votes, candidates)
                )
                letters.append(letter)

                if letter == "?":
                    unresolved += 1
                    cell_readings.append(LetterReading("?", 0.0, ()))
                else:
                    cell_readings.append(sources[letter])
            cells.append(cell_results)
            readings.append(cell_readings)
            matrix_rows.append("".join(letters))

        matrix = tuple(matrix_rows)
        consensus_readings = tuple(tuple(row) for row in readings)
        changed = ready and matrix != self._published_matrix
        if ready:
            self._published_matrix = matrix
        return TemporalVotingResult(
            matrix,
            tuple(tuple(row) for row in cells),
            consensus_readings,
            len(self._observations),
            unresolved,
            ready,
            changed and rejection_reason is None,
            rejection_reason,
        )

    def _validate_readings(
        self, readings: Sequence[Sequence[LetterReading | None]],
    ) -> tuple[
        tuple[tuple[LetterReading | None, ...], ...] | None,
        int | None,
        int | None,
        str | None,
    ]:
        try:
            parsed = tuple(tuple(row) for row in readings)
        except TypeError:
            return None, None, None, "invalid_readings"
        rows = len(parsed)
        cols = len(parsed[0]) if rows else 0
        if not rows or not cols or any(len(row) != cols for row in parsed):
            return None, rows or None, cols or None, "invalid_grid_shape"
        if not (self.config.min_grid_size <= rows <= self.config.max_grid_size
                and self.config.min_grid_size <= cols <= self.config.max_grid_size):
            return None, rows, cols, "unsupported_grid_size"

        for row in parsed:
            for reading in row:
                if reading is None:
                    continue
                if not isinstance(reading, LetterReading):
                    return None, rows, cols, "invalid_letter_reading"
                if (not isinstance(reading.letter, str) or len(reading.letter) != 1
                        or reading.letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ?"):
                    return None, rows, cols, "invalid_primary_letter"
                if (isinstance(reading.confidence, bool)
                        or not isinstance(reading.confidence, Real)
                        or not math.isfinite(float(reading.confidence))
                        or not 0 <= reading.confidence <= 1):
                    return None, rows, cols, "invalid_confidence"
                if reading.letter == "?":
                    if reading.confidence != 0 or reading.candidates:
                        return None, rows, cols, "invalid_unknown_reading"
                    continue
                candidates = reading.candidates
                if (not isinstance(candidates, tuple) or not 1 <= len(candidates) <= 3
                        or not all(isinstance(candidate, Candidate) for candidate in candidates)):
                    return None, rows, cols, "invalid_candidate_list"
                if any(
                    not isinstance(candidate.letter, str)
                    or len(candidate.letter) != 1
                    or candidate.letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                    or isinstance(candidate.score, bool)
                    or not isinstance(candidate.score, Real)
                    or not math.isfinite(float(candidate.score))
                    or not 0 <= candidate.score <= 1
                    for candidate in candidates
                ):
                    return None, rows, cols, "invalid_candidate"
                if (candidates[0].letter != reading.letter
                        or abs(candidates[0].score - reading.confidence) > 1e-6):
                    return None, rows, cols, "invalid_candidate_list"
                if (len({candidate.letter for candidate in candidates}) != len(candidates)
                        or any(a.score < b.score for a, b in zip(candidates, candidates[1:]))):
                    return None, rows, cols, "invalid_candidate_order"
        return parsed, rows, cols, None
