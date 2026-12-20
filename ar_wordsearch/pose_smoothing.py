"""T5.3: adaptive corner smoothing for display projection only."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from numbers import Real
from time import perf_counter

import cv2
import numpy as np

from .live_solver import LiveFrameResult
from .orientation import ANGLES

_Pose = tuple[np.ndarray, np.ndarray, np.ndarray]  # corners, forward, inverse


@dataclass(frozen=True)
class PoseSmoothingConfig:
    """Provisional display settings. Motion is measured in projected cells."""

    min_alpha: float = 0.20
    bypass_motion_cells: float = 0.125
    max_displacement_px: float = 2.5
    max_gap_seconds: float = 0.25

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        if self.min_alpha > 1:
            raise ValueError("min_alpha must be at most 1")


def _board_corners(result: LiveFrameResult) -> np.ndarray | None:
    """Use canonical pixel centers, independent of detector corner order."""
    if (result.tracking_valid is not True or result.results_trusted is not True
            or result.orientation_resolved is not True
            or result.replacement_suspected is not False
            or result.replacement_confirmed is not False
            or type(result.orientation_angle) is not int or result.orientation_angle not in ANGLES
            or type(result.puzzle_generation) is not int or result.puzzle_generation < 0):
        return None
    rows, cols, size = result.canonical_rows, result.canonical_cols, result.canonical_cell_size_px
    w, h = result.canonical_board_width_px, result.canonical_board_height_px
    dimensions = (rows, cols, size, w, h, result.image_width, result.image_height)
    if any(type(n) is not int or n <= 0 for n in dimensions):
        return None
    if (w, h) != (cols * size, rows * size) or min(w, h) < 2 or max(w, h) > 4096:
        return None
    return np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])


def _pose(board: np.ndarray, matrix: np.ndarray | None) -> _Pose | None:
    """Validate a forward map and return its corners and consistent matrix pair."""
    if (not isinstance(matrix, np.ndarray) or matrix.shape != (3, 3)
            or matrix.dtype.kind not in "iuf" or not np.isfinite(matrix).all()):
        return None
    forward = matrix.astype(np.float64)
    scale = np.abs(forward).max()
    if scale == 0:
        return None
    forward /= scale
    mapped = board @ forward[:, :2].T + forward[:, 2]
    denominator = mapped[:, 2:]
    # An affine denominator has extrema at the corners. Accept either sign.
    if denominator.min() <= 1e-10 and denominator.max() >= -1e-10:
        return None
    corners = mapped[:, :2] / denominator
    quad = corners.astype(np.float32)
    if not cv2.isContourConvex(quad) or cv2.contourArea(quad) < 1:
        return None
    forward /= forward[2, 2]
    try:
        if np.linalg.cond(forward) > 1e12:
            return None
        inverse = np.linalg.inv(forward)
    except np.linalg.LinAlgError:
        return None
    if not np.allclose(inverse @ forward, np.eye(3), rtol=0, atol=1e-7):
        return None
    return corners, forward, inverse


class DisplayPoseSmoother:
    """Keep the last displayed corners for one solver stream. Never feed back to T4."""

    def __init__(self, config: PoseSmoothingConfig = PoseSmoothingConfig()) -> None:
        if not isinstance(config, PoseSmoothingConfig):
            raise TypeError("config must be a PoseSmoothingConfig")
        self.config = config
        self.reset()

    def reset(self) -> None:
        """Forget the pose and frame sequence. The next valid pose starts raw."""
        self._frame_id = -1
        self._context = None
        self._corners = None
        self._timestamp = None

    def update(self, result: LiveFrameResult, *, timestamp: float | None = None) -> LiveFrameResult:
        """Return a display copy, withholding both maps on invalid or replayed frames."""
        now = perf_counter() if timestamp is None else timestamp
        if isinstance(now, bool) or not isinstance(now, Real) or not math.isfinite(now):
            raise ValueError("timestamp must be finite")
        board = _board_corners(result)
        fresh = type(result.frame_id) is int and result.frame_id > self._frame_id
        pose = None
        if fresh:
            self._frame_id = result.frame_id
            if board is not None:
                pose = _pose(board, result.board_to_frame_homography)
        if pose is None:
            self._corners = None
            return replace(result, board_to_frame_homography=None, frame_to_board_homography=None)

        context = (result.puzzle_generation, result.orientation_angle, result.canonical_rows,
                   result.canonical_cols, result.canonical_cell_size_px,
                   result.image_width, result.image_height)
        if (self._corners is not None and context == self._context
                and 0 <= now - self._timestamp <= self.config.max_gap_seconds):
            pose = self._smooth(board, pose, result.canonical_rows, result.canonical_cols)

        self._context, self._timestamp = context, now
        self._corners, forward, inverse = pose
        return replace(result, board_to_frame_homography=forward, frame_to_board_homography=inverse)

    def _smooth(self, board: np.ndarray, pose: _Pose, rows: int, cols: int) -> _Pose:
        raw = pose[0]
        delta = raw - self._corners
        distance = np.linalg.norm(delta, axis=1).max()
        edges = np.linalg.norm(np.roll(raw, -1, axis=0) - raw, axis=1)
        pitch = np.mean(edges / (cols, rows, cols, rows))
        ratio = distance / (pitch * self.config.bypass_motion_cells)
        if distance == 0 or ratio >= 1 or self.config.min_alpha == 1:
            return pose

        alpha = self.config.min_alpha + (1 - self.config.min_alpha) * ratio**2
        limit = self.config.max_displacement_px
        # Leave 1% of the displacement budget for the float32 corner fit.
        alpha = max(alpha, 1 - 0.99 * limit / distance)
        target = self._corners + alpha * delta
        try:
            matrix = cv2.getPerspectiveTransform(board, target.astype(np.float32))
        except cv2.error:
            return pose
        candidate = _pose(board, matrix)
        if candidate is None or np.linalg.norm(candidate[0] - raw, axis=1).max() > limit:
            return pose
        return candidate
