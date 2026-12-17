"""Cache exact and tolerant word-search results for immutable board snapshots."""
from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, replace
from enum import Enum, auto
from time import perf_counter

from .letter_reader import Candidate, LetterReading
from .temporal_voting import TemporalMatrixCommitResult, TemporalVotingResult
from .tolerant_search import (
    SearchPolicy,
    SearchResult,
    Substitution,
    complete_search,
    validate_readings,
)
from .word_search import WordResult, normalize_grid, normalize_word, search_words


class CacheInvalidationReason(Enum):
    TRACKING_LOSS = auto()
    PUZZLE_REPLACED = auto()
    PUZZLE_GENERATION_CHANGED = auto()
    GRID_DIMENSIONS_CHANGED = auto()
    CANONICAL_ORIENTATION_CHANGED = auto()
    CELL_IDENTITY_CHANGED = auto()
    WORD_LIST_CHANGED = auto()
    SEARCH_POLICY_CHANGED = auto()
    CONSENSUS_MATRIX_CHANGED = auto()
    MANUAL = auto()


@dataclass(frozen=True)
class SearchContext:
    puzzle_generation: Hashable
    rows: int
    cols: int
    orientation_angle: int
    canonical_cell_identity: Hashable
    words: tuple[str, ...]
    search_policy: SearchPolicy


@dataclass(frozen=True)
class CanonicalWordPath:
    word: str
    status: str
    start: tuple[int, int]
    direction: tuple[int, int]
    cells: tuple[tuple[int, int], ...]
    substitutions: tuple[Substitution, ...] = ()


@dataclass(frozen=True)
class CacheResult:
    cache_valid: bool
    cache_hit: bool
    cache_miss: bool
    consensus_ready: bool
    fully_resolved: bool
    consensus_matrix: tuple[str, ...] | None
    unresolved_cells: int | None
    exact_results: tuple[WordResult, ...]
    search_results: tuple[SearchResult, ...]
    uncertain_results: tuple[SearchResult, ...]
    missing_results: tuple[SearchResult, ...]
    ambiguous_results: tuple[SearchResult, ...]
    canonical_paths: tuple[CanonicalWordPath, ...]
    supporting_readings: tuple[tuple[LetterReading, ...], ...]
    context_identity: SearchContext | None
    invalidation_reason: CacheInvalidationReason | None
    rejection_reason: str | None
    error: str | None
    exact_search_call_count: int
    tolerant_search_call_count: int
    cache_hit_count: int
    cache_miss_count: int
    search_execution_ms: float
    cache_lookup_ms: float


class WordSearchResultCache:
    """Cache search output by matrix and canonical puzzle/search identity.

    Camera pose and homography are intentionally absent from the cache key.
    """

    def __init__(self) -> None:
        self._entry: CacheResult | None = None
        self._pending_invalidation_reason: CacheInvalidationReason | None = None
        self._exact_search_calls = 0
        self._tolerant_search_calls = 0
        self._cache_hits = 0
        self._cache_misses = 0

    def metrics_snapshot(self) -> dict[str, int]:
        return {
            "consensus_exact_searches": self._exact_search_calls,
            "tolerant_search_calls": self._tolerant_search_calls,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
        }

    def invalidate(self, reason: CacheInvalidationReason) -> None:
        """Invalidate the current result before tracking/puzzle context changes."""
        if not isinstance(reason, CacheInvalidationReason):
            raise TypeError("reason must be a CacheInvalidationReason")
        self._entry = None
        self._pending_invalidation_reason = reason

    def reset(self) -> None:
        """Manually invalidate cached output."""
        self.invalidate(CacheInvalidationReason.MANUAL)

    def process(
        self,
        consensus: TemporalVotingResult | TemporalMatrixCommitResult,
        words: Iterable[str],
        *,
        puzzle_generation: Hashable,
        orientation_angle: int,
        canonical_cell_identity: Hashable,
        search_policy: SearchPolicy | None = None,
    ) -> CacheResult:
        """Search a committed board or a standalone voting result.

        Candidate-only changes do not invalidate the cache. The candidate
        readings captured on a matrix miss stay paired with that cached result
        until the matrix or another context field changes.
        """
        started = perf_counter()
        if isinstance(consensus, TemporalMatrixCommitResult):
            ready = consensus.committed_matrix is not None
        else:
            ready = isinstance(consensus, TemporalVotingResult) and consensus.consensus_ready is True
        try:
            matrix, readings, unresolved = self._validate_consensus(consensus)
            normalized_words = self._normalize_words(words)
            policy = SearchPolicy() if search_policy is None else search_policy
            if not isinstance(policy, SearchPolicy):
                raise ValueError("search_policy must be a SearchPolicy")
            self._validate_context_values(
                puzzle_generation, orientation_angle, canonical_cell_identity,
            )
        except (TypeError, ValueError, AttributeError) as exc:
            return self._result(started, consensus_ready=ready,
                                rejection_reason="invalid_input", error=str(exc))

        context = SearchContext(
            puzzle_generation=puzzle_generation,
            rows=len(matrix),
            cols=len(matrix[0]),
            orientation_angle=orientation_angle,
            canonical_cell_identity=canonical_cell_identity,
            words=normalized_words,
            search_policy=policy,
        )
        if self._entry is not None and context != self._entry.context_identity:
            self.invalidate(self._context_change_reason(self._entry.context_identity, context))

        if not ready:
            return self._result(
                started, matrix=matrix, unresolved_cells=unresolved, context=context,
                invalidation_reason=self._pending_invalidation_reason,
                rejection_reason="consensus_incomplete",
            )

        if self._entry is not None:
            if matrix == self._entry.consensus_matrix:
                self._cache_hits += 1
                return replace(
                    self._entry, cache_hit=True, cache_miss=False,
                    cache_hit_count=self._cache_hits, invalidation_reason=None,
                    search_execution_ms=0.0, cache_lookup_ms=(perf_counter() - started) * 1000,
                )
            self.invalidate(CacheInvalidationReason.CONSENSUS_MATRIX_CHANGED)

        # Freeze candidate evidence only on a miss, after validating the input.
        readings = self._freeze_readings(readings)
        self._cache_misses += 1
        search_started = perf_counter()
        try:
            self._exact_search_calls += 1
            exact_results = tuple(search_words(matrix, normalized_words))
            self._tolerant_search_calls += 1
            search_results = tuple(complete_search(readings, exact_results, policy))
            paths = self._canonical_paths(search_results)
        except Exception as exc:
            return self._result(
                started, search_ms=(perf_counter() - search_started) * 1000,
                consensus_ready=True, cache_miss=True, matrix=matrix,
                unresolved_cells=unresolved, context=context,
                invalidation_reason=self._pending_invalidation_reason,
                rejection_reason="search_execution_failed", error=f"{type(exc).__name__}: {exc}",
            )

        self._entry = self._result(
            started, search_ms=(perf_counter() - search_started) * 1000,
            consensus_ready=True, cache_miss=True, matrix=matrix,
            unresolved_cells=unresolved, context=context,
            invalidation_reason=self._pending_invalidation_reason,
            supporting_readings=readings, exact_results=exact_results,
            search_results=search_results, canonical_paths=paths,
        )
        self._pending_invalidation_reason = None
        return self._entry

    def _result(
        self, started: float, *,
        search_ms: float = 0.0,
        cache_miss: bool = False,
        consensus_ready: bool = False,
        matrix: tuple[str, ...] | None = None,
        unresolved_cells: int | None = None,
        exact_results: tuple[WordResult, ...] = (),
        search_results: tuple[SearchResult, ...] = (),
        canonical_paths: tuple[CanonicalWordPath, ...] = (),
        supporting_readings: tuple[tuple[LetterReading, ...], ...] = (),
        context: SearchContext | None = None,
        invalidation_reason: CacheInvalidationReason | None = None,
        rejection_reason: str | None = None,
        error: str | None = None,
    ) -> CacheResult:
        elapsed_ms = (perf_counter() - started) * 1000
        return CacheResult(
            cache_valid=rejection_reason is None,
            cache_hit=False,
            cache_miss=cache_miss,
            consensus_ready=consensus_ready,
            fully_resolved=unresolved_cells == 0,
            consensus_matrix=matrix,
            unresolved_cells=unresolved_cells,
            exact_results=exact_results,
            search_results=search_results,
            uncertain_results=tuple(item for item in search_results if item.status == "uncertain"),
            missing_results=tuple(item for item in search_results if item.status == "not_found"),
            ambiguous_results=tuple(item for item in search_results if item.status == "ambiguous"),
            canonical_paths=canonical_paths,
            supporting_readings=supporting_readings,
            context_identity=context,
            invalidation_reason=invalidation_reason,
            rejection_reason=rejection_reason,
            error=error,
            exact_search_call_count=self._exact_search_calls,
            tolerant_search_call_count=self._tolerant_search_calls,
            cache_hit_count=self._cache_hits,
            cache_miss_count=self._cache_misses,
            search_execution_ms=search_ms,
            cache_lookup_ms=max(0.0, elapsed_ms - search_ms),
        )

    @staticmethod
    def _validate_consensus(
        consensus: TemporalVotingResult | TemporalMatrixCommitResult,
    ) -> tuple[
        tuple[str, ...], tuple[tuple[LetterReading, ...], ...], int,
    ]:
        if isinstance(consensus, TemporalMatrixCommitResult):
            matrix = consensus.committed_matrix
            support = consensus.supporting_readings
        elif isinstance(consensus, TemporalVotingResult):
            if type(consensus.consensus_ready) is not bool:
                raise ValueError("consensus_ready must be a bool")
            matrix = consensus.consensus_matrix
            support = consensus.consensus_readings
        else:
            raise ValueError("expected a temporal vote or matrix commit")
        try:
            matrix = tuple(matrix)
            readings, normalized = validate_readings(support)
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"Invalid consensus data: {exc}") from exc
        matrix = tuple("".join(row) for row in normalize_grid(matrix))
        readings_matrix = tuple("".join(row) for row in normalized)
        if matrix != readings_matrix:
            raise ValueError("consensus matrix and supporting readings do not match")
        actual_unresolved = sum(row.count("?") for row in matrix)
        if isinstance(consensus, TemporalVotingResult):
            if type(consensus.unresolved_cells) is not int or consensus.unresolved_cells < 0:
                raise ValueError("unresolved_cells must be a nonnegative integer")
            if consensus.unresolved_cells != actual_unresolved:
                raise ValueError("unresolved_cells does not match the consensus matrix")
        return matrix, readings, actual_unresolved

    @staticmethod
    def _freeze_readings(readings):
        return tuple(
            tuple(
                LetterReading(
                    reading.letter,
                    float(reading.confidence),
                    tuple(Candidate(candidate.letter, float(candidate.score))
                          for candidate in reading.candidates),
                )
                for reading in row
            )
            for row in readings
        )

    @staticmethod
    def _normalize_words(words: Iterable[str]) -> tuple[str, ...]:
        if isinstance(words, (str, bytes)):
            raise ValueError("words must be an iterable of word strings")
        try:
            normalized = tuple(dict.fromkeys(normalize_word(word) for word in words))
        except (TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid word list: {exc}") from exc
        if not normalized:
            raise ValueError("word list must not be empty")
        return normalized

    @staticmethod
    def _validate_context_values(
        puzzle_generation: Hashable,
        orientation_angle: int,
        canonical_cell_identity: Hashable,
    ) -> None:
        try:
            hash(puzzle_generation)
            hash(canonical_cell_identity)
        except TypeError as exc:
            raise ValueError("context identifiers must be hashable") from exc
        if type(orientation_angle) is not int or orientation_angle not in (0, 90, 180, 270):
            raise ValueError("orientation_angle must be 0, 90, 180, or 270")

    @staticmethod
    def _context_change_reason(
        old: SearchContext, new: SearchContext,
    ) -> CacheInvalidationReason:
        if old.puzzle_generation != new.puzzle_generation:
            return CacheInvalidationReason.PUZZLE_GENERATION_CHANGED
        if (old.rows, old.cols) != (new.rows, new.cols):
            return CacheInvalidationReason.GRID_DIMENSIONS_CHANGED
        if old.orientation_angle != new.orientation_angle:
            return CacheInvalidationReason.CANONICAL_ORIENTATION_CHANGED
        if old.canonical_cell_identity != new.canonical_cell_identity:
            return CacheInvalidationReason.CELL_IDENTITY_CHANGED
        if old.words != new.words:
            return CacheInvalidationReason.WORD_LIST_CHANGED
        if old.search_policy != new.search_policy:
            return CacheInvalidationReason.SEARCH_POLICY_CHANGED
        return CacheInvalidationReason.MANUAL

    @staticmethod
    def _canonical_paths(
        search_results: tuple[SearchResult, ...],
    ) -> tuple[CanonicalWordPath, ...]:
        paths = []
        for result in search_results:
            if result.status == "exact":
                paths.extend(
                    CanonicalWordPath(
                        result.word,
                        "exact",
                        match.start,
                        match.direction,
                        match.cells,
                    )
                    for match in result.exact_matches
                )
            elif result.status == "uncertain":
                paths.extend(
                    CanonicalWordPath(
                        result.word,
                        "uncertain",
                        item.match.start,
                        item.match.direction,
                        item.match.cells,
                        item.substitutions,
                    )
                    for item in result.tolerant_matches
                )
        return tuple(paths)
