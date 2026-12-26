"""Headless streaming coordinator for the classical AR word-search solver."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from numbers import Real
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from .cell_map import CellMap, build_cell_map
from .grid_detection import detect_grid
from .grid_size import GridSizeResult, rectify_square_cells
from .letter_features import FeatureLetterReader
from .letter_reader import LetterReading
from .lighting import LIGHTING_METHODS, normalize_recognition_image, tracking_texture
from .occlusion import detect_occlusion
from .orientation import detect_orientation, rotate_cell_map, rotation_matrix
from .perspective import warp_grid
from .preprocessing import apply_clahe
from .puzzle_replacement import (
    PuzzleReplacementConfig,
    PuzzleReplacementDetector,
    PuzzleReplacementResult,
    ReplacementStatus,
)
from .result_cache import (
    CacheInvalidationReason,
    CacheResult,
    CanonicalWordPath,
    WordSearchResultCache,
)
from .state_machine import SolverState, StateMachine, StateMachineConfig
from .temporal import (
    FrameQualityResult,
    QualityRejectionReason,
    TemporalConfig,
    TemporalQualityGate,
)
from .temporal_voting import (
    TemporalLetterVoter,
    TemporalMatrixCommitConfig,
    TemporalMatrixCommitResult,
    TemporalMatrixCommitter,
    TemporalVotingConfig,
    TemporalVotingResult,
)
from .tracking import (
    PlanarGridTracker,
    TrackingConfig,
    TrackingResult,
)
from .tolerant_search import SearchResult
from .word_search import load_words, normalize_word

# Each attempt reads four rotations. Space retries like default TRACK reads,
# independently of any faster recognition cadence selected by the caller.
_ORIENTATION_RETRY_FRAMES = 12


@dataclass(frozen=True)
class LiveSolverConfig:
    """Runtime cadence and calibration controls for the streaming coordinator."""

    detection_interval_frames: int = 6
    lock_confirmations: int = 2
    lost_timeout_seconds: float = 2.0
    lock_corner_tolerance_px: float = 5.0
    reanchor_corner_tolerance_px: float = 12.0
    sharpness_threshold: float | None = None
    temporal_config: TemporalConfig | None = None
    sharp_frame_confirmations: int = 2
    reanchor_quality_reset_px: float = 3.0
    voting_window_size: int = 5
    min_voting_agreement: float = 0.60
    matrix_commit_config: TemporalMatrixCommitConfig | None = None
    recognition_interval_frames: int = 1
    track_recognition_interval_frames: int = 12
    replacement_check_interval_frames: int = 30
    replacement_verification_interval_frames: int = 6
    lighting_strategy: str = "clahe"
    tracking_config: TrackingConfig | None = None
    replacement_config: PuzzleReplacementConfig | None = None
    track_detection_interval_frames: int | None = None

    def __post_init__(self) -> None:
        integer_fields = (
            "detection_interval_frames", "lock_confirmations",
            "sharp_frame_confirmations", "voting_window_size",
            "recognition_interval_frames",
            "track_recognition_interval_frames",
            "replacement_check_interval_frames",
            "replacement_verification_interval_frames",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        interval = self.track_detection_interval_frames
        if interval is not None and (type(interval) is not int or interval < 1):
            raise ValueError("track_detection_interval_frames must be a positive integer")
        if self.voting_window_size != 5:
            raise ValueError("T4.6.1 requires a five-observation voting window")
        if (isinstance(self.min_voting_agreement, bool)
                or not isinstance(self.min_voting_agreement, Real)
                or not math.isfinite(float(self.min_voting_agreement))
                or not 0 < self.min_voting_agreement <= 1):
            raise ValueError("min_voting_agreement must be in (0,1]")
        for name in ("lost_timeout_seconds", "lock_corner_tolerance_px",
                     "reanchor_corner_tolerance_px", "reanchor_quality_reset_px"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(float(value)) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        if self.sharpness_threshold is not None and (
            isinstance(self.sharpness_threshold, bool)
            or not isinstance(self.sharpness_threshold, Real)
            or not math.isfinite(float(self.sharpness_threshold))
            or self.sharpness_threshold < 0
        ):
            raise ValueError("sharpness_threshold must be finite and nonnegative")
        if self.lighting_strategy not in LIGHTING_METHODS:
            raise ValueError(f"lighting_strategy must be one of {LIGHTING_METHODS}")
        for name, expected in (
            ("temporal_config", TemporalConfig),
            ("tracking_config", TrackingConfig),
            ("replacement_config", PuzzleReplacementConfig),
            ("matrix_commit_config", TemporalMatrixCommitConfig),
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, expected):
                raise TypeError(f"{name} must be a {expected.__name__}")


@dataclass(frozen=True)
class LiveFrameResult:
    """One processed frame; all paths are canonical ``(row, col)`` indices."""

    frame_id: int
    state: SolverState
    status: str
    message: str
    image_width: int
    image_height: int
    board_corners_xy: np.ndarray | None
    feature_points_xy: np.ndarray
    tracking_result: TrackingResult | None
    quality_result: FrameQualityResult | None
    voting_result: TemporalVotingResult | None
    matrix_commit_result: TemporalMatrixCommitResult | None
    raw_letter_readings: tuple[tuple[LetterReading, ...], ...] | None
    raw_letter_matrix: tuple[str, ...] | None
    consensus_matrix: tuple[str, ...] | None
    committed_matrix: tuple[str, ...] | None
    cache_result: CacheResult | None
    replacement_result: PuzzleReplacementResult | None
    replacement_status: str
    replacement_suspected: bool
    replacement_confirmed: bool
    orientation_resolved: bool
    orientation_angle: int | None
    orientation_reason: str | None
    recognized_matrix: tuple[str, ...] | None
    canonical_paths: tuple[CanonicalWordPath, ...]
    search_results: tuple[SearchResult, ...]
    results_trusted: bool
    frame_to_board_homography: np.ndarray | None
    board_to_frame_homography: np.ndarray | None
    detection_attempted: bool
    detection_succeeded: bool | None
    reanchor_accepted: bool | None
    stage_timings_ms: dict[str, float]
    metrics: dict[str, Any]
    puzzle_generation: int = 0
    tracking_valid: bool = False
    canonical_rows: int | None = None
    canonical_cols: int | None = None
    canonical_cell_size_px: int | None = None
    canonical_board_width_px: int | None = None
    canonical_board_height_px: int | None = None
    result_revision: int = 0
    occluded_cells: np.ndarray | None = None
    occluded_pixels: np.ndarray | None = None

    def display_mask(self) -> np.ndarray | None:
        """Return the canonical foreground, supporting cell-only frame producers."""
        cells = self.occluded_cells
        if cells is None:
            return None
        if (not isinstance(cells, np.ndarray) or cells.dtype != np.bool_
                or cells.shape != (self.canonical_rows, self.canonical_cols)):
            raise ValueError("expected a boolean occlusion grid matching the board")
        if not cells.any():
            return None
        pixels = self.occluded_pixels
        size = self.canonical_cell_size_px
        if pixels is None:
            return cells.repeat(size, axis=0).repeat(size, axis=1)
        if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.bool_
                or pixels.shape != (cells.shape[0]*size, cells.shape[1]*size)):
            raise ValueError("expected a boolean mask matching the canonical board pixels")
        return pixels

    @property
    def occlusion_status(self) -> str:
        cells = self.occluded_cells
        if (not self.results_trusted or not self.tracking_valid or not isinstance(cells, np.ndarray)
                or cells.dtype != np.bool_ or cells.shape != (self.canonical_rows, self.canonical_cols)):
            return "invalid_result"
        return "foreground" if cells.any() else "clear"


@dataclass(frozen=True)
class _Detection:
    corners_xy: np.ndarray
    grid: GridSizeResult


class LiveSolver:
    """Coordinate T1-T4 components without owning capture or GUI resources."""

    def __init__(
        self,
        words: tuple[str, ...] | list[str] | str | Path | None,
        *,
        config: LiveSolverConfig | None = None,
        reader: FeatureLetterReader | None = None,
    ) -> None:
        normalized_words = load_words(words) if isinstance(words, (str, Path)) else tuple(words or ())
        if words is not None and not normalized_words:
            raise ValueError("words must contain at least one searchable word")
        self.words = tuple(normalized_words)
        self.config = config if config is not None else LiveSolverConfig()
        temporal_config = self.config.temporal_config or TemporalConfig()
        if self.config.sharpness_threshold is not None:
            temporal_config = replace(
                temporal_config,
                sharpness_threshold=float(self.config.sharpness_threshold),
            )
        self.state_machine = StateMachine(StateMachineConfig(
            lock_confirmations=self.config.lock_confirmations,
            read_quality_confirmations=1,
            lost_timeout_seconds=self.config.lost_timeout_seconds,
        ))
        self.tracker = PlanarGridTracker(self.config.tracking_config)
        self.quality_gate = TemporalQualityGate(temporal_config)
        self.voter = TemporalLetterVoter(TemporalVotingConfig(
            window_size=5,
            min_agreement=self.config.min_voting_agreement,
        ))
        self.matrix_committer = TemporalMatrixCommitter(
            self.config.matrix_commit_config,
        )
        self.cache = WordSearchResultCache()
        self.replacement_detector = PuzzleReplacementDetector(
            self.config.replacement_config,
        )
        self.reader = reader or FeatureLetterReader(hole_weight=0.05, d_stem_weight=0.09)

        self.frame_count = 0
        self._last_frame_id = -1
        self._last_timestamp: float | None = None
        self._puzzle_generation = 1
        self._result_revision = 0
        self._result_revision_signature: tuple[Any, ...] | None = None
        self._start_session("initial")
        self._counters = {
            "full_detection_attempts": 0,
            "full_detection_successes": 0,
            "recognition_calls": 0,
            "orientation_resolution_calls": 0,
            "orientation_trial_searches": 0,
            "tracking_update_attempts": 0,
            "tracking_update_successes": 0,
            "tracking_failures": 0,
            "reacquisition_count": 0,
            "replacement_check_calls": 0,
            "replacement_reference_initializations": 0,
            "replacement_verification_recognition_calls": 0,
            "replacement_verification_checks": 0,
            "replacement_suspicion_episodes": 0,
            "replacement_suspicion_resolutions": 0,
            "accepted_voting_observations": 0,
            "quality_history_reanchor_resets": 0,
            "committed_matrix_changes": 0,
        }
        self._reacquisition_latencies_ms: list[float] = []

    @property
    def state(self) -> SolverState:
        return self.state_machine.state

    @property
    def puzzle_generation(self) -> int:
        return self._puzzle_generation

    def reset(self) -> None:
        """Invalidate all puzzle results and return to SEARCH."""
        self.state_machine.reset()
        self.cache.reset()
        self._start_session("manual_reset")
        self._puzzle_generation += 1
        self._update_result_revision(False, None, None)

    def set_words(self, words: tuple[str, ...] | None) -> None:
        """Supply scanned words, or clear them to wait for the next printed list."""
        normalized = tuple(dict.fromkeys(normalize_word(word) for word in (words or ())))
        if normalized == self.words:
            return
        had_words = bool(self.words)
        self.words = normalized
        if had_words:
            self.reset()

    def _start_session(self, reason: str) -> None:
        self._tracking_result = None
        self._clear_tracking(reason)
        self._last_grid_shape = None
        self._lost_started_at = None
        self._replacement_suspicion_latencies_frames: list[int] = []
        self._replacement_suspicion_latencies_seconds: list[float] = []
        self._replacement_confirmed_latched = False
        self._last_replacement_check_frame = self.frame_count
        self._last_detection_frame = self.frame_count - self.config.detection_interval_frames
        self._last_detection_error = None
        self._last_reanchor_frame_id = None
        self._last_reanchor_accepted = None
        self._last_reanchor_max_corner_displacement_px = None
        self._last_reanchor_quality_reset = None

    def process_frame(
        self,
        frame: np.ndarray,
        *,
        frame_id: int | None = None,
        timestamp: float | None = None,
    ) -> LiveFrameResult:
        """Process one BGR frame; duplicate or out-of-order IDs are rejected."""
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
            raise ValueError("Expected a nonempty uint8 BGR frame")
        if frame_id is None:
            frame_id = self._last_frame_id + 1
        if type(frame_id) is not int or frame_id <= self._last_frame_id:
            raise ValueError("frame_id must be a unique, increasing integer")
        now = time.perf_counter() if timestamp is None else timestamp
        if (isinstance(now, bool) or not isinstance(now, Real)
                or not math.isfinite(float(now))):
            raise ValueError("timestamp must be finite")
        now = float(now)
        if self._last_timestamp is not None and now < self._last_timestamp:
            raise ValueError("timestamp must be nondecreasing")

        started = time.perf_counter()
        self._last_frame_id = frame_id
        previous_timestamp = self._last_timestamp
        self._last_timestamp = now
        self.frame_count += 1
        self._occluded_cells = None
        self._occluded_pixels = None
        height, width = frame.shape[:2]
        stages = {
            "tracking_ms": 0.0,
            "full_detection_ms": 0.0,
            "outline_ms": 0.0,
            "reanchor_ms": 0.0,
            "warp_ms": 0.0,
            "occlusion_ms": 0.0,
            "quality_gate_ms": 0.0,
            "orientation_ms": 0.0,
            "recognition_ms": 0.0,
            "voting_ms": 0.0,
            "search_ms": 0.0,
            "replacement_ms": 0.0,
            "total_ms": 0.0,
        }
        detection_succeeded: bool | None = None
        reanchor_accepted: bool | None = None
        message = ""
        state_at_start = self.state
        self._motion_metrics = {}
        tracking_active = self.state_machine.grid_trusted and self.tracker.tracking_valid
        # A committed board has known dimensions. Between full validations
        # use its current outline to seed flow without two extra board warps.
        use_outline = (tracking_active and self.state is SolverState.TRACK
                       and not self._replacement_suspected
                       and self.config.track_detection_interval_frames is not None)
        interval = (self.config.track_detection_interval_frames if use_outline
                    else self.config.detection_interval_frames)
        detection_attempted = (
            self.state is SolverState.LOCK
            or self.frame_count - self._last_detection_frame >= interval
        )
        detection = None
        if detection_attempted:
            stage_started = time.perf_counter()
            detection = self._run_detection(frame)
            stages["full_detection_ms"] = (time.perf_counter() - stage_started) * 1000
        if tracking_active:
            previous_tracked_corners = self._last_physical_tracked_corners
            self._counters["tracking_update_attempts"] += 1
            stage_started = time.perf_counter()
            # Start LK near the detected letters. Without a motion estimate a
            # fast pan can produce a plausible match one or more cells away.
            hint = None
            if use_outline and not detection_attempted:
                hint = self._outline_hint(frame)
                stages["outline_ms"] = (time.perf_counter() - stage_started) * 1000
                stage_started = time.perf_counter()
            elif (detection is not None and self._base_grid is not None
                    and (detection.grid.rows, detection.grid.cols)
                    == (self._base_grid.rows, self._base_grid.cols)):
                hint = detection.grid.inverse_homography @ self.tracker.frame_to_board_homography
            tracking_result = self.tracker.update(tracking_texture(frame), motion_hint=hint)
            stages["tracking_ms"] = (time.perf_counter() - stage_started) * 1000
            self._tracking_result = tracking_result
            if not tracking_result.valid:
                self._counters["tracking_failures"] += 1
                self._lose_tracking(now, CacheInvalidationReason.TRACKING_LOSS)
                message = (
                    "tracking lost: "
                    + (tracking_result.failure_reason.name
                       if tracking_result.failure_reason else "unknown")
                )
            else:
                self._counters["tracking_update_successes"] += 1
                self.state_machine.observe_tracking(valid=True)
                self._record_physical_tracking_motion(
                    previous_tracked_corners,
                    tracking_result.board_corners_xy,
                )

        if tracking_active and self.state is SolverState.LOST and not detection_attempted:
            detection_attempted = True
            stage_started = time.perf_counter()
            detection = self._run_detection(frame)
            stages["full_detection_ms"] = (time.perf_counter() - stage_started) * 1000
        if detection_attempted:
            detection_succeeded = detection is not None
            self._last_detection_frame = self.frame_count
            if detection is None:
                self._last_detection_error = self._last_detection_error or "grid_not_found"
                if self.state_machine.grid_trusted:
                    message = "scheduled detection failed; retaining valid tracking"
                else:
                    if self.state is SolverState.LOCK:
                        self._drop_lock_candidate()
                    self.state_machine.observe_detection(valid=False, geometrically_stable=False)
                    message = message or self._last_detection_error
            else:
                self._counters["full_detection_successes"] += 1
                if not self.state_machine.grid_trusted:
                    message = self._handle_lock_detection(frame, detection, now)
                else:
                    reanchor_accepted, reanchor_message, reanchor_ms = (
                        self._handle_scheduled_detection(frame, detection)
                    )
                    stages["reanchor_ms"] = reanchor_ms
                    if reanchor_message:
                        message = reanchor_message
        if self.state is SolverState.LOST:
            # The interval ending at the loss event was still tracked.
            if state_at_start is SolverState.LOST and previous_timestamp is not None:
                self.state_machine.advance_time(now - previous_timestamp)
            if not message:
                message = "waiting for grid reacquisition"

        if self.state_machine.grid_trusted and self.tracker.tracking_valid:
            message = self._process_board(frame, stages) or message

        # A same-frame verification may already have cleared the suspicion.
        if self._replacement_suspected:
            warning = "puzzle replacement suspected; cached results withheld"
            message = f"{message}; {warning}" if message else warning
        elif not message:
            if self.state is SolverState.READ:
                message = self._read_status()
            else:
                message = {
                    SolverState.TRACK: "tracking board",
                    SolverState.LOCK: "confirming grid geometry",
                    SolverState.SEARCH: "searching for grid",
                    SolverState.LOST: "tracking lost",
                }[self.state]

        stages["total_ms"] = (time.perf_counter() - started) * 1000
        return self._make_result(
            message, width, height, detection_attempted, detection_succeeded,
            reanchor_accepted, stages,
        )

    def _process_board(self, frame: np.ndarray, stages: dict[str, float]) -> str:
        """Warp for quality every frame. Build cells only for scheduled work."""
        tracking = self.state is SolverState.TRACK
        check_due = (
            tracking and self.replacement_detector.reference_available
            and not self._replacement_suspected
            and self.frame_count - self._last_replacement_check_frame
            >= self.config.replacement_check_interval_frames
        )
        verify_due = self._replacement_verification_due()
        interval = (self.config.track_recognition_interval_frames if tracking
                    else self.config.recognition_interval_frames)
        scheduled = self.frame_count - self._last_recognition_frame >= interval
        if not self.words:
            need_cells = False
        elif self._orientation_angle is None:
            need_cells = self.frame_count >= self._next_orientation_frame
        else:
            need_cells = scheduled or check_due or verify_due

        try:
            started = time.perf_counter()
            grid, raw_map, board = self._current_cell_maps(frame, need_cells=need_cells)
            stages["warp_ms"] = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            if self.words and (self._orientation_angle is not None or raw_map is not None):
                self._occluded_cells, self._occluded_pixels = detect_occlusion(
                    grid.warped_grid, grid.rows, grid.cols)
                self._orient_occlusion()
                stages["occlusion_ms"] = (time.perf_counter() - started) * 1000
                started = time.perf_counter()
            quality = self._evaluate_quality(grid)
            self._quality_result = quality
            stages["quality_gate_ms"] = (time.perf_counter() - started) * 1000
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            self._lose_tracking(self._last_timestamp, CacheInvalidationReason.TRACKING_LOSS)
            return f"board warp failed: {type(exc).__name__}: {exc}"

        if not tracking:
            stable = (quality.recognition_eligible and quality.consecutive_quality_confirmation_count
                      >= self.config.sharp_frame_confirmations)
            self.state_machine.observe_frame_quality(stable=stable, sharp=quality.sharp)
            if not self.state_machine.ready_for_recognition:
                return ""
        if not self.words:
            return "waiting for printed word list"
        if raw_map is None or not quality.recognition_eligible:
            return ""
        if board is None:
            return self._resolve_orientation(raw_map, stages)

        confirmed = False
        if scheduled or check_due or verify_due:
            error, confirmed = self._read_board(board, stages, scheduled, check_due or verify_due)
            if error:
                return error
        if confirmed:
            return "puzzle replacement confirmed; keeping geometry and rereading"
        return ""

    def _evaluate_quality(self, grid: GridSizeResult) -> FrameQualityResult:
        # Measure physical motion before applying any detector pose correction.
        correction = self._pending_quality_reanchor
        corners = correction[0] if correction else self.tracker.board_corners_xy
        quality = self.quality_gate.evaluate(
            corners, grid.warped_grid, tracking_valid=True, rows=grid.rows, cols=grid.cols,
        )
        if correction is None:
            return quality

        self._pending_quality_reanchor = None
        reset = self.quality_gate.reanchor(
            *correction, material_change_px=self.config.reanchor_quality_reset_px,
        )
        self._last_reanchor_quality_reset = reset
        if not reset:
            return quality
        self._counters["quality_history_reanchor_resets"] += 1
        reasons = (QualityRejectionReason.BLURRY,) if not quality.sharp else ()
        return replace(
            quality, geometrically_stable=False, consecutive_quality_confirmation_count=0,
            recognition_eligible=False,
            rejection_reasons=(*reasons, QualityRejectionReason.INSUFFICIENT_MOTION_HISTORY),
        )

    def _outline_hint(self, frame: np.ndarray) -> np.ndarray | None:
        """Find a low-resolution grid candidate. Only validated LK can publish its pose."""
        previous = self.tracker.board_corners_xy
        if previous is None:
            return None
        scale = min(1., 320 / frame.shape[1])
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        corners = detect_grid(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), frame.shape)
        if corners is None:
            return None
        aligned = min((np.roll(corners, i, axis=0) for i in range(4)),
                      key=lambda q: np.linalg.norm(q - previous))
        return cv2.getPerspectiveTransform(np.float32(previous), np.float32(aligned))

    def _run_detection(self, frame: np.ndarray) -> _Detection | None:
        self._counters["full_detection_attempts"] += 1
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            scale = min(1., 640 / gray.shape[1])
            for enhance in (False, True):
                image = apply_clahe(gray) if enhance else gray
                if scale < 1:
                    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                corners = detect_grid(image, frame.shape)
                if corners is not None:
                    break
            if corners is None:
                self._last_detection_error = "grid_not_found"
                return None
            provisional = warp_grid(frame, corners, previous_corners=self.tracker.board_corners_xy)
            # Keep the first accepted cell pitch across reanchors.
            pitch = self._base_grid.cell_size if self._base_grid else None
            grid = rectify_square_cells(frame, provisional, cell_size=pitch)
            if grid is None:
                self._last_detection_error = "grid_size_uncertain"
                return None
            self._last_detection_error = None
            return _Detection(provisional.refined_corners, grid)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            self._last_detection_error = f"{type(exc).__name__}: {exc}"
            return None

    def _initialize_candidate_tracker(
        self, frame: np.ndarray, detection: _Detection,
    ) -> bool:
        """Install the candidate only after initialization succeeds."""
        try:
            tracker = PlanarGridTracker(self.config.tracking_config)
            result = tracker.initialize(
                tracking_texture(frame),
                detection.corners_xy,
                detection.grid.homography,
            )
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            return False
        if not result.valid:
            return False
        self.tracker = tracker
        self._tracking_result = result
        self._base_grid = detection.grid
        self._last_physical_tracked_corners = detection.corners_xy.copy()
        return True

    def _handle_lock_detection(
        self, frame: np.ndarray, detection: _Detection, now: float,
    ) -> str:
        detected_shape = (detection.grid.rows, detection.grid.cols)
        stable = False
        if self.state is SolverState.LOCK and self._base_grid is not None:
            if self._last_grid_shape != detected_shape:
                self.state_machine.observe_detection(
                    valid=False, geometrically_stable=False,
                )
                self._drop_lock_candidate()
                return "grid dimensions changed while locking; searching again"
            displacement = np.linalg.norm(
                detection.corners_xy - self._last_physical_tracked_corners, axis=1,
            )
            stable = bool(
                np.isfinite(displacement).all()
                and float(np.max(displacement))
                <= self.config.lock_corner_tolerance_px
            )

        if not self._initialize_candidate_tracker(frame, detection):
            if self.state in (SolverState.SEARCH, SolverState.LOCK):
                self.state_machine.observe_detection(
                    valid=False, geometrically_stable=False,
                )
            self._drop_lock_candidate()
            return "detected grid could not initialize tracking"

        # A grid-size change enters LOCK before a new tracker is initialized.
        if self._lost_started_at is not None:
            self._counters["reacquisition_count"] += 1
            self._reacquisition_latencies_ms.append(
                max(0.0, (now - self._lost_started_at) * 1000),
            )
            self._lost_started_at = None
        if self.state in (SolverState.SEARCH, SolverState.LOST):
            if (self._last_grid_shape is not None
                    and self._last_grid_shape != detected_shape):
                self._puzzle_generation += 1
                self.cache.invalidate(CacheInvalidationReason.GRID_DIMENSIONS_CHANGED)
        self.state_machine.observe_detection(valid=True, geometrically_stable=stable)
        self._last_grid_shape = detected_shape
        self._physical_motion_anchor_corners = detection.corners_xy.copy()
        if self.state is SolverState.READ:
            self._quality_result = None
            self.quality_gate.reset()
            return "grid locked; waiting for stable, sharp frames"
        return "grid candidate locked; confirming geometry"

    def _handle_scheduled_detection(
        self, frame: np.ndarray, detection: _Detection,
    ) -> tuple[bool, str, float]:
        self._last_reanchor_frame_id = self._last_frame_id
        self._last_reanchor_accepted = False
        self._last_reanchor_max_corner_displacement_px = None
        self._last_reanchor_quality_reset = None
        assert self._base_grid is not None
        shape = (detection.grid.rows, detection.grid.cols)
        current_shape = (self._base_grid.rows, self._base_grid.cols)
        if shape != current_shape:
            self._lose_tracking(self._last_timestamp, CacheInvalidationReason.GRID_DIMENSIONS_CHANGED)
            self._puzzle_generation += 1
            self.state_machine.observe_detection(valid=True, geometrically_stable=False)
            return False, "grid dimensions changed; entering reacquisition", 0.0

        tracked_corners = self.tracker.board_corners_xy
        if tracked_corners is None or tracked_corners.shape != (4, 2):
            return False, "scheduled detection retained; tracked corners unavailable", 0.0
        displacement = np.linalg.norm(
            detection.corners_xy - tracked_corners, axis=1,
        )
        self._last_reanchor_max_corner_displacement_px = (
            float(np.max(displacement)) if np.isfinite(displacement).all()
            else None
        )
        distance = self._last_reanchor_max_corner_displacement_px
        if distance is None or distance > self.config.reanchor_corner_tolerance_px:
            return False, "scheduled detection rejected: corner correspondence not trusted", 0.0

        # A subpixel match confirms the existing pose. Keep its tracked points
        # instead of re-seeding them on a moving hand in every matching frame.
        if distance < .75:
            self._last_reanchor_accepted = True
            return True, "tracked geometry confirmed", 0.0

        # A blurred border can move by several pixels relative to the print.
        # Keep the validated feature pose during a fast sweep. Resume corner
        # corrections when the motion drops below a quarter of a cell.
        edges = np.linalg.norm(np.roll(tracked_corners, -1, axis=0) - tracked_corners, axis=1)
        rows, cols = current_shape
        pitch = np.mean(edges / (cols, rows, cols, rows))
        if self._motion_metrics.get("corner", (0., 0.))[1] > .25 * pitch:
            return False, "fast motion; retaining tracked print geometry", 0.0

        started = time.perf_counter()
        accepted = self._initialize_candidate_tracker(frame, detection)
        elapsed = (time.perf_counter() - started) * 1000
        if not accepted:
            return False, "scheduled reanchor initialization failed; retaining tracker", elapsed
        self._pending_quality_reanchor = (
            tracked_corners.copy(), detection.corners_xy.copy(),
        )
        self._last_reanchor_accepted = True
        return True, "tracking geometry reanchored", elapsed

    def _record_physical_tracking_motion(
        self,
        previous_corners: np.ndarray | None,
        current_corners: np.ndarray | None,
    ) -> None:
        if (current_corners is None or np.asarray(current_corners).shape != (4, 2)
                or not np.isfinite(current_corners).all()):
            self._last_physical_tracked_corners = None
            return
        current = np.asarray(current_corners, dtype=np.float64).copy()
        for name, origin in (("corner", previous_corners),
                             ("cumulative", self._physical_motion_anchor_corners)):
            if origin is not None and origin.shape == (4, 2) and np.isfinite(origin).all():
                distances = np.linalg.norm(current - origin, axis=1)
                self._motion_metrics[name] = (float(np.mean(distances)), float(np.max(distances)))
        self._last_physical_tracked_corners = current

    def _current_cell_maps(
        self, frame: np.ndarray, *, need_cells: bool = True,
    ) -> tuple[GridSizeResult, CellMap | None, CellMap | None]:
        assert self._base_grid is not None
        matrix = self.tracker.frame_to_board_homography
        inverse = self.tracker.board_to_frame_homography
        if matrix is None or inverse is None:
            raise ValueError("tracker did not expose current homographies")
        width = self._base_grid.cols * self._base_grid.cell_size
        height = self._base_grid.rows * self._base_grid.cell_size
        warped = cv2.warpPerspective(
            frame, matrix, (width, height), flags=cv2.INTER_LINEAR,
        )
        grid = replace(
            self._base_grid,
            warped_grid=warped,
            homography=matrix,
            inverse_homography=inverse,
        )
        if not need_cells:
            return grid, None, None
        raw_map = build_cell_map(grid)
        if self._orientation_angle is None:
            return grid, raw_map, None
        oriented = rotate_cell_map(raw_map, self._orientation_angle) if self._orientation_angle else raw_map
        return grid, raw_map, oriented

    def _resolve_orientation(
        self, raw_map: CellMap, stages: dict[str, float],
    ) -> str:
        started = time.perf_counter()
        self._next_orientation_frame = self.frame_count + _ORIENTATION_RETRY_FRAMES
        try:
            prepared = self._prepare_recognition_map(raw_map)
            self._counters["orientation_resolution_calls"] += 1
            timings = {}
            result = detect_orientation(prepared, self.words, self.reader, timings_ms=timings)
            self._counters["orientation_trial_searches"] += len(result.trials)
            self._counters["recognition_calls"] += len(result.trials)
            stages["recognition_ms"] = float(timings.get("letter_recognition") or 0.0)
            stages["search_ms"] = float(timings.get("exact_search") or 0.0)
            elapsed = (time.perf_counter() - started) * 1000
            stages["orientation_ms"] = max(0.0, elapsed - stages["recognition_ms"] - stages["search_ms"])
            self._orientation_reason = result.reason
            if not result.resolved:
                return f"orientation unresolved: {result.reason}"
            self._orientation_angle = result.selected.angle
            board = result.selected.cell_map
            self._canonical_cell_identity = ("detected-corner-order-v1", board.rows, board.cols)
            self._last_recognition_frame = self.frame_count
            self._orient_occlusion()
            self._consume_readings(self._visible_readings(result.selected.readings), stages)
            return ""
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            stages["orientation_ms"] = (time.perf_counter() - started) * 1000
            self._orientation_reason = f"{type(exc).__name__}: {exc}"
            return f"orientation failed: {self._orientation_reason}"

    def _read_board(
        self, board: CellMap, stages: dict[str, float], scheduled: bool, check: bool,
    ) -> tuple[str, bool]:
        """Share one read between a scheduled vote and replacement verification."""
        verifying = self._replacement_suspected
        if scheduled:
            self._last_recognition_frame = self.frame_count
        started = time.perf_counter()
        try:
            prepared = self._prepare_recognition_map(board)
            if verifying and check:
                self._counters["replacement_verification_recognition_calls"] += 1
            readings = self._visible_readings(self.reader.read_grid(prepared))
            stages["recognition_ms"] = (time.perf_counter() - started) * 1000
            self._counters["recognition_calls"] += 1
            if check:
                # Check content before a potentially different board enters voting.
                readings, rows, cols, error = self.voter._validate_readings(readings)
                if error or (rows, cols) != (board.rows, board.cols):
                    raise ValueError(error or "verification grid shape mismatch")
                if verifying:
                    self._last_replacement_verification_frame = self.frame_count
                if self._evaluate_replacement(readings, stages, verification=verifying):
                    return "", True
            if scheduled and not self._replacement_suspected:
                self._consume_readings(readings, stages)
            return "", False
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            stages["recognition_ms"] = (time.perf_counter() - started) * 1000
            if verifying and check:
                self._last_replacement_verification_frame = self.frame_count
            return f"recognition failed: {type(exc).__name__}: {exc}", False

    def _orient_occlusion(self) -> None:
        if self._orientation_angle:
            turns = -self._orientation_angle // 90
            self._occluded_cells = np.rot90(self._occluded_cells, turns)
            if self._occluded_pixels is not None:
                self._occluded_pixels = np.rot90(self._occluded_pixels, turns)

    def _visible_readings(
        self, readings: tuple[tuple[LetterReading, ...], ...],
    ) -> tuple[tuple[LetterReading, ...], ...]:
        cells = self._occluded_cells
        if cells is None or not cells.any():
            return readings
        unknown = LetterReading("?", 0., ())
        return tuple(tuple(unknown if blocked else letter
                           for letter, blocked in zip(row, mask, strict=True))
                     for row, mask in zip(readings, cells, strict=True))

    def _prepare_recognition_map(self, cell_map: CellMap) -> CellMap:
        image = normalize_recognition_image(
            cell_map.warped_grid, self.config.lighting_strategy,
        )
        return replace(cell_map, warped_grid=image)

    def _consume_readings(
        self,
        readings: tuple[tuple[LetterReading, ...], ...],
        stages: dict[str, float],
    ) -> None:
        frame_id = self._last_frame_id
        start = time.perf_counter()
        voting_result = self.voter.observe(
            frame_id,
            readings,
            self._quality_result,
            puzzle_generation=self._puzzle_generation,
            orientation_angle=self._orientation_angle,
            orientation_resolved=True,
            canonical_geometry_id=self._canonical_cell_identity,
        )
        stages["voting_ms"] += (time.perf_counter() - start) * 1000
        self._last_voting_result = voting_result
        # A rejected observation can still return a full historical window.
        if voting_result.rejection_reason is not None:
            return
        self._last_letter_readings = tuple(tuple(row) for row in readings)
        self._counters["accepted_voting_observations"] += 1
        if not voting_result.consensus_ready:
            return
        commit_result = self.matrix_committer.observe(
            voting_result,
            readings,
            frame_id=frame_id,
            context=(
                self._puzzle_generation,
                self._orientation_angle,
                self._canonical_cell_identity,
            ),
        )
        self._last_matrix_commit_result = commit_result
        if commit_result.committed_matrix is None:
            return
        if commit_result.committed_matrix_changed:
            self._counters["committed_matrix_changes"] += 1
        cache_started = time.perf_counter()
        cache_result = self.cache.process(
            commit_result,
            self.words,
            puzzle_generation=self._puzzle_generation,
            orientation_angle=self._orientation_angle,
            canonical_cell_identity=self._canonical_cell_identity,
        )
        stages["search_ms"] += (time.perf_counter() - cache_started) * 1000
        self._last_cache_result = cache_result
        if self.state_machine.ready_for_recognition:
            self.state_machine.submit_recognition(
                success=cache_result.cache_valid, consensus=cache_result.consensus_ready,
            )
            if self.state is SolverState.TRACK:
                self._replacement_confirmed_latched = False
        if (self.state is SolverState.TRACK and cache_result.cache_valid
                and not self.replacement_detector.reference_available):
            self._last_replacement_result = self.replacement_detector.initialize_letters(
                self._last_cache_result.consensus_matrix)
            self._counters["replacement_reference_initializations"] += 1
            self._last_replacement_check_frame = self.frame_count

    def _replacement_verification_due(self) -> bool:
        if not self._replacement_suspected:
            return False
        return (
            self._last_replacement_verification_frame is None
            or self.frame_count - self._last_replacement_verification_frame
            >= self.config.replacement_verification_interval_frames
        )

    def _evaluate_replacement(
        self, readings, stages: dict[str, float], *, verification: bool = False,
    ) -> bool:
        started = time.perf_counter()
        replacement = self.replacement_detector.observe_letters(
            readings, self._last_frame_id,
            reanchor_frame_id=self._last_reanchor_frame_id,
            reanchor_accepted=self._last_reanchor_accepted,
            reanchor_max_corner_displacement_px=(
                self._last_reanchor_max_corner_displacement_px
            ),
            canonical_cell_identity=self._canonical_cell_identity,
        )
        stages["replacement_ms"] += (time.perf_counter() - started) * 1000
        self._counters["replacement_check_calls"] += 1
        if verification:
            self._counters["replacement_verification_checks"] += 1
        self._last_replacement_check_frame = self.frame_count
        self._last_replacement_result = replacement

        if replacement.replacement_confirmed or replacement.status is ReplacementStatus.UNCHANGED:
            if self._suspicion_start is not None:
                frame, timestamp = self._suspicion_start
                self._replacement_suspicion_latencies_frames.append(self._last_frame_id - frame)
                self._replacement_suspicion_latencies_seconds.append(self._last_timestamp - timestamp)
                self._counters["replacement_suspicion_resolutions"] += 1
                self._suspicion_start = None
                self._last_replacement_verification_frame = None
            if replacement.replacement_confirmed:
                self._handle_confirmed_replacement()
        elif not self._replacement_suspected and replacement.status in (
            ReplacementStatus.SUSPECTED_REPLACEMENT,
            ReplacementStatus.GRID_DIMENSION_CHANGED,
            ReplacementStatus.CANONICAL_MISMATCH,
        ):
            self._suspicion_start = (self._last_frame_id, self._last_timestamp)
            self._counters["replacement_suspicion_episodes"] += 1
        return replacement.replacement_confirmed

    @property
    def _replacement_suspected(self) -> bool:
        return self._suspicion_start is not None

    def _handle_confirmed_replacement(self) -> None:
        self.cache.invalidate(CacheInvalidationReason.PUZZLE_REPLACED)
        self._clear_recognition("puzzle_replaced")
        self._puzzle_generation += 1
        self._replacement_confirmed_latched = True
        self.state_machine.confirm_puzzle_replacement()

    def _lose_tracking(self, now: float, reason: CacheInvalidationReason) -> None:
        self.state_machine.observe_tracking(valid=False)
        self.cache.invalidate(reason)
        self._clear_tracking("tracking_loss")
        if self._lost_started_at is None:
            self._lost_started_at = now

    def _drop_lock_candidate(self) -> None:
        self.tracker.reset()
        self._tracking_result = None
        self._base_grid = None

    def _clear_tracking(self, reason: str) -> None:
        # Keep failed LK diagnostics on the loss frame, never a stale success.
        failed = self._tracking_result
        self._drop_lock_candidate()
        if failed is not None and not failed.valid:
            self._tracking_result = failed
        self._clear_recognition(reason)
        self._last_replacement_result = None
        self._quality_result = None
        self._physical_motion_anchor_corners = None
        self._last_physical_tracked_corners = None
        self._motion_metrics = {}
        self._pending_quality_reanchor = None

    def _clear_recognition(self, reason: str) -> None:
        if reason != "initial":
            self.voter.reset(reason=reason)
            self.matrix_committer.reset()
            self.quality_gate.reset()
            self.replacement_detector.reset(
                reason="replacement_handled" if reason == "puzzle_replaced" else reason,
            )
        self._last_cache_result = None
        self._last_voting_result = None
        self._last_matrix_commit_result = None
        self._last_letter_readings = None
        self._last_recognition_frame = self.frame_count
        self._suspicion_start = None
        self._last_replacement_verification_frame = None
        self._next_orientation_frame = 0
        self._orientation_angle = None
        self._orientation_reason = None
        self._canonical_cell_identity = None

    def _read_status(self) -> str:
        quality = self._quality_result
        if quality is None:
            return "waiting for tracked board warp"
        if not quality.recognition_eligible:
            reasons = ",".join(reason.name.lower() for reason in quality.rejection_reasons)
            return f"quality rejected: {reasons or 'not eligible'}"
        if self._orientation_angle is None:
            return self._orientation_reason or "waiting for orientation resolution"
        if self._last_voting_result is None:
            return "collecting temporal letter votes"
        voting = self._last_voting_result
        if not voting.consensus_ready:
            return (
                f"voting {voting.accepted_observations}/"
                f"{self.voter.config.window_size}"
            )
        if self._last_cache_result and self._last_cache_result.cache_valid:
            return "consensus searched; awaiting accepted result"
        if self._last_cache_result and self._last_cache_result.error:
            return f"consensus search failed: {self._last_cache_result.error}"
        return "consensus search unavailable"

    def _status_code(self) -> str:
        if self._replacement_confirmed_latched:
            return "puzzle_replaced"
        if self._replacement_suspected:
            return "replacement_suspected"
        if self._quality_result is not None and not self._quality_result.recognition_eligible:
            return "quality_rejected"
        if self.state is SolverState.READ and self._orientation_angle is None:
            return "orientation_unresolved"
        if self.state is SolverState.READ and self._last_voting_result is not None:
            if not self._last_voting_result.consensus_ready:
                return "voting"
        return self.state.name.lower()

    def _make_result(
        self,
        message: str,
        width: int,
        height: int,
        detection_attempted: bool,
        detection_succeeded: bool | None,
        reanchor_accepted: bool | None,
        stage_timings: dict[str, float],
    ) -> LiveFrameResult:
        tracking_valid = self.tracker.tracking_valid
        frame_id = self._last_frame_id
        status = self._status_code()
        current_h = self.tracker.frame_to_board_homography
        inverse_h = self.tracker.board_to_frame_homography
        rows = cols = size = None
        angle = self._orientation_angle
        if tracking_valid and angle is not None and self._base_grid is not None:
            grid = self._base_grid
            rows, cols, size = grid.rows, grid.cols, grid.cell_size
            if angle:
                # Rotate board pixel centers after projection. Undo rotation
                # before applying the inverse projection back to the frame.
                rotation = rotation_matrix(cols * size, rows * size, angle)
                current_h = rotation @ current_h
                inverse_h = inverse_h @ np.linalg.inv(rotation)
                if angle in (90, 270):
                    rows, cols = cols, rows

        trusted = (
            self.state is SolverState.TRACK
            and tracking_valid
            and size is not None
            and self._last_cache_result is not None
            and self._last_cache_result.cache_valid
            and not self._replacement_suspected
            and not self._replacement_confirmed_latched
        )
        cache_result = self._last_cache_result if trusted else None
        geometry = (rows, cols, size, angle) if size is not None else None
        self._update_result_revision(tracking_valid, geometry, cache_result)
        quality = self._quality_result
        replacement = self._last_replacement_result
        metrics = self.metrics_snapshot()
        metrics.update({
            "frame_id": frame_id,
            "status": status,
            "message": message,
            "width": width,
            "height": height,
            "geometrically_stable": quality.geometrically_stable if quality else False,
            "blur_score": quality.blur_score if quality else None,
            "recognition_eligible": quality.recognition_eligible if quality else False,
            "quality_rejection_reasons": (
                [reason.name for reason in quality.rejection_reasons] if quality else []
            ),
            "detection_attempted": detection_attempted,
            "detection_succeeded": detection_succeeded,
            "reanchor_accepted": reanchor_accepted,
            "processing_time_ms": stage_timings["total_ms"],
            "stage_timings_ms": dict(stage_timings),
        })
        return LiveFrameResult(
            frame_id=frame_id,
            state=self.state,
            puzzle_generation=self._puzzle_generation,
            tracking_valid=tracking_valid,
            canonical_rows=rows,
            canonical_cols=cols,
            canonical_cell_size_px=size,
            canonical_board_width_px=cols * size if size else None,
            canonical_board_height_px=rows * size if size else None,
            result_revision=self._result_revision,
            occluded_cells=self._occluded_cells if rows is not None else None,
            occluded_pixels=self._occluded_pixels if rows is not None else None,
            status=status,
            message=message,
            image_width=width,
            image_height=height,
            board_corners_xy=self.tracker.board_corners_xy,
            feature_points_xy=self.tracker.feature_points,
            tracking_result=self._tracking_result,
            quality_result=self._quality_result,
            voting_result=self._last_voting_result,
            matrix_commit_result=self._last_matrix_commit_result,
            raw_letter_readings=self._last_letter_readings,
            raw_letter_matrix=(
                tuple("".join(reading.letter if reading is not None else "?" for reading in row)
                      for row in self._last_letter_readings)
                if self._last_letter_readings is not None else None
            ),
            consensus_matrix=metrics["consensus_matrix"],
            committed_matrix=metrics["committed_matrix"],
            cache_result=cache_result,
            replacement_result=replacement,
            replacement_status=replacement.status.name if replacement else "NO_REFERENCE",
            replacement_suspected=self._replacement_suspected,
            replacement_confirmed=self._replacement_confirmed_latched,
            orientation_resolved=angle is not None,
            orientation_angle=self._orientation_angle,
            orientation_reason=self._orientation_reason,
            recognized_matrix=cache_result.consensus_matrix if trusted else None,
            canonical_paths=cache_result.canonical_paths if trusted else (),
            search_results=cache_result.search_results if trusted else (),
            results_trusted=trusted,
            frame_to_board_homography=current_h,
            board_to_frame_homography=inverse_h,
            detection_attempted=detection_attempted,
            detection_succeeded=detection_succeeded,
            reanchor_accepted=reanchor_accepted,
            stage_timings_ms=dict(stage_timings),
            metrics=metrics,
        )

    def _update_result_revision(
        self, tracking_valid: bool, geometry: tuple | None, cache: CacheResult | None,
    ) -> None:
        # Pose changes and cache hit counters do not change the solution.
        solution = None
        if cache is not None:
            solution = (self.matrix_committer.committed_matrix, cache.consensus_matrix,
                        cache.canonical_paths, cache.search_results)
        signature = (self._puzzle_generation, tracking_valid, geometry, solution)
        if signature != self._result_revision_signature:
            self._result_revision += 1
            self._result_revision_signature = signature

    def metrics_snapshot(self) -> dict[str, Any]:
        quality = self._quality_result
        commit = self._last_matrix_commit_result
        step_mean, step_max = self._motion_metrics.get("corner", (None, None))
        total_mean, total_max = self._motion_metrics.get("cumulative", (None, None))
        return {
            **self._counters,
            "frames_processed": self.frame_count,
            "full_detection_ratio": (
                self._counters["full_detection_attempts"] / self.frame_count
                if self.frame_count else 0.0
            ),
            "orientation_exact_searches": self._counters["orientation_trial_searches"],
            **self.cache.metrics_snapshot(),
            "voting_window_observations": self.voter.accepted_observations,
            "puzzle_generation": self._puzzle_generation,
            "tracking_valid": self.tracker.tracking_valid,
            "last_reanchor_frame_id": self._last_reanchor_frame_id,
            "last_reanchor_accepted": self._last_reanchor_accepted,
            "last_reanchor_max_corner_displacement_px":
                self._last_reanchor_max_corner_displacement_px,
            "last_reanchor_quality_reset": self._last_reanchor_quality_reset,
            "physical_corner_motion_mean_px": step_mean,
            "physical_corner_motion_max_px": step_max,
            "physical_cumulative_motion_mean_px": total_mean,
            "physical_cumulative_motion_max_px": total_max,
            "quality_confirmation_count": (
                quality.consecutive_quality_confirmation_count if quality else 0
            ),
            "consensus_coverage": commit.consensus_coverage if commit else None,
            "raw_recognition_coverage": commit.raw_recognition_coverage if commit else None,
            "committed_coverage": commit.committed_coverage if commit else None,
            "pending_matrix_corrections": commit.pending_correction_cells if commit else 0,
            "committed_matrix": self.matrix_committer.committed_matrix,
            "consensus_matrix": (
                self._last_voting_result.consensus_matrix
                if self._last_voting_result else None
            ),
            "canonical_cell_identity": self._canonical_cell_identity,
            "canonical_correspondence_valid": self._canonical_cell_identity is not None,
            "tracking_update_success_rate": (
                self._counters["tracking_update_successes"]
                / self._counters["tracking_update_attempts"]
                if self._counters["tracking_update_attempts"] else None
            ),
            "state": self.state.name,
            "reacquisition_latencies_ms": tuple(self._reacquisition_latencies_ms),
            "replacement_suspicion_latency_frames": tuple(
                self._replacement_suspicion_latencies_frames
            ),
            "replacement_suspicion_latency_seconds": tuple(
                self._replacement_suspicion_latencies_seconds
            ),
            "replacement_suspicion_latency_median_frames": (
                float(np.median(self._replacement_suspicion_latencies_frames))
                if self._replacement_suspicion_latencies_frames else None
            ),
            "replacement_suspicion_latency_median_seconds": (
                float(np.median(self._replacement_suspicion_latencies_seconds))
                if self._replacement_suspicion_latencies_seconds else None
            ),
            "replacement_suspicion_current_frames": (
                self._last_frame_id - self._suspicion_start[0] if self._suspicion_start else 0
            ),
            "replacement_verification_pending": self._replacement_suspected,
        }
