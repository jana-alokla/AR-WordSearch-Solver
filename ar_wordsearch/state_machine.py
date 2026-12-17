"""Deterministic state machine for the live word-search solver."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
import math
from numbers import Real


class SolverState(Enum):
    SEARCH = auto()
    LOCK = auto()
    READ = auto()
    TRACK = auto()
    LOST = auto()


@dataclass(frozen=True)
class StateMachineConfig:
    lock_confirmations: int = 3
    read_quality_confirmations: int = 2
    lost_timeout_seconds: float = 2.0

    def __post_init__(self) -> None:
        if type(self.lock_confirmations) is not int or self.lock_confirmations < 1:
            raise ValueError("lock_confirmations must be a positive integer")
        if (type(self.read_quality_confirmations) is not int
                or self.read_quality_confirmations < 1):
            raise ValueError("read_quality_confirmations must be a positive integer")
        if (isinstance(self.lost_timeout_seconds, bool)
                or not isinstance(self.lost_timeout_seconds, Real)
                or not math.isfinite(float(self.lost_timeout_seconds))
                or self.lost_timeout_seconds <= 0):
            raise ValueError("lost_timeout_seconds must be a finite positive number")


class StateMachine:
    """Track lifecycle events without depending on image-processing libraries.

    Event methods return ``True`` when the event is valid for the current state
    and was consumed, including when it does not cause a transition. They return
    ``False`` for malformed or out-of-state events.
    """

    def __init__(self, config: StateMachineConfig | None = None) -> None:
        if config is not None and not isinstance(config, StateMachineConfig):
            raise TypeError("config must be a StateMachineConfig")
        self.config = config if config is not None else StateMachineConfig()
        self.reset()

    @property
    def state(self) -> SolverState:
        return self._state

    @property
    def tracking_valid(self) -> bool:
        return self.grid_trusted

    @property
    def grid_trusted(self) -> bool:
        return self._state in (SolverState.READ, SolverState.TRACK)

    @property
    def lock_confirmation_count(self) -> int:
        return self._lock_confirmation_count

    @property
    def read_quality_count(self) -> int:
        return self._read_quality_count

    @property
    def ready_for_recognition(self) -> bool:
        return (
            self._state is SolverState.READ
            and self._read_quality_count >= self.config.read_quality_confirmations
        )

    @property
    def lost_elapsed_seconds(self) -> float:
        return self._lost_elapsed_seconds

    def reset(self) -> None:
        """Return to SEARCH and clear all accumulated state."""
        self._transition(SolverState.SEARCH)

    def observe_detection(self, *, valid: bool, geometrically_stable: bool) -> bool:
        """Consume a grid-detection result in SEARCH, LOCK, or LOST."""
        if type(valid) is not bool or type(geometrically_stable) is not bool:
            return False
        if self._state in (SolverState.SEARCH, SolverState.LOST):
            if valid:
                self._transition(SolverState.LOCK)
            return True
        if self._state is SolverState.LOCK:
            if not valid:
                self._transition(SolverState.SEARCH)
            elif geometrically_stable:
                self._lock_confirmation_count += 1
                if self._lock_confirmation_count >= self.config.lock_confirmations:
                    self._transition(SolverState.READ)
            else:
                self._lock_confirmation_count = 0
            return True
        return False

    def observe_frame_quality(self, *, stable: bool, sharp: bool) -> bool:
        """Update READ readiness from externally computed stability and sharpness."""
        if type(stable) is not bool or type(sharp) is not bool:
            return False
        if self._state is not SolverState.READ:
            return False
        if stable and sharp:
            self._read_quality_count = min(
                self._read_quality_count + 1,
                self.config.read_quality_confirmations,
            )
        else:
            self._read_quality_count = 0
        return True

    def submit_recognition(self, *, success: bool, consensus: bool) -> bool:
        """Enter TRACK only after a ready frame and successful consensus."""
        if type(success) is not bool or type(consensus) is not bool:
            return False
        if not self.ready_for_recognition:
            return False
        if success and consensus:
            self._transition(SolverState.TRACK)
        else:
            self._read_quality_count = 0
        return True

    def observe_tracking(self, *, valid: bool) -> bool:
        """Consume tracking quality while reading or maintaining a solved board."""
        if type(valid) is not bool or not self.grid_trusted:
            return False
        if not valid:
            self._transition(SolverState.LOST)
        return True

    def confirm_puzzle_replacement(self) -> bool:
        """Return a tracked board to READ while retaining valid board geometry."""
        if self._state is not SolverState.TRACK:
            return False
        self._transition(SolverState.READ)
        return True

    def advance_time(self, seconds: float) -> bool:
        """Advance the deterministic LOST timeout using caller-supplied time."""
        if (isinstance(seconds, bool) or not isinstance(seconds, Real)
                or not math.isfinite(float(seconds)) or seconds < 0):
            return False
        if self._state is not SolverState.LOST:
            return False
        self._lost_elapsed_seconds += float(seconds)
        if self._lost_elapsed_seconds >= self.config.lost_timeout_seconds:
            self._transition(SolverState.SEARCH)
        return True

    def _transition(self, state: SolverState) -> None:
        self._state = state
        self._lock_confirmation_count = 0
        self._read_quality_count = 0
        self._lost_elapsed_seconds = 0.0
