"""Temporal board-motion and sharpness gating for recognition readiness."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
import math
from numbers import Real

import cv2
import numpy as np

from .preprocessing import laplacian_variance


@dataclass(frozen=True)
class TemporalConfig:
    """Provisional thresholds; calibrate at the intended camera and board scale.

    Motion is bounded in source pixels and, when rows/columns are supplied, as a
    fraction of estimated source-frame cell pitch. Cumulative limits constrain
    drift from the start of the current stability run. Laplacian variance depends
    on ROI resolution and cell pixel size: downscaling or smoothing interpolation
    suppresses edge energy, while upscaling cannot restore lost detail. Sensor
    noise can increase the score. Use a consistent rectified ROI size; the
    initial 3000 threshold is only a provisional starting point based on a
    synthetic 256x256 board ROI; it is not portable between cameras or scales.
    """

    max_mean_corner_displacement_px: float = 1.5
    max_corner_displacement_px: float = 3.0
    max_mean_motion_cell_fraction: float = 0.05
    max_motion_cell_fraction: float = 0.10
    max_cumulative_mean_displacement_px: float = 2.0
    max_cumulative_displacement_px: float = 3.0
    max_cumulative_mean_cell_fraction: float = 0.05
    max_cumulative_cell_fraction: float = 0.08
    stable_confirmations: int = 3
    sharpness_threshold: float = 3000.0
    min_board_area_px: float = 64.0

    def __post_init__(self) -> None:
        if type(self.stable_confirmations) is not int or self.stable_confirmations < 1:
            raise ValueError("stable_confirmations must be a positive integer")
        for name in (
            "max_mean_corner_displacement_px",
            "max_corner_displacement_px",
            "max_mean_motion_cell_fraction",
            "max_motion_cell_fraction",
            "max_cumulative_mean_displacement_px",
            "max_cumulative_displacement_px",
            "max_cumulative_mean_cell_fraction",
            "max_cumulative_cell_fraction",
            "min_board_area_px",
        ):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(float(value)) or value <= 0):
                raise ValueError(f"{name} must be a finite positive number")
        if (isinstance(self.sharpness_threshold, bool)
                or not isinstance(self.sharpness_threshold, Real)
                or not math.isfinite(float(self.sharpness_threshold))
                or self.sharpness_threshold < 0):
            raise ValueError("sharpness_threshold must be a finite nonnegative number")


class QualityRejectionReason(Enum):
    TRACKING_LOST = auto()
    INVALID_CORNERS = auto()
    INVALID_CANONICAL_CORRESPONDENCE = auto()
    INVALID_BOARD_IMAGE = auto()
    INSUFFICIENT_MOTION_HISTORY = auto()
    UNSTABLE_MOTION = auto()
    BLURRY = auto()


@dataclass(frozen=True)
class FrameQualityResult:
    tracking_valid: bool
    geometrically_stable: bool
    sharp: bool
    mean_corner_displacement_px: float | None
    max_corner_displacement_px: float | None
    normalized_mean_motion: float | None
    normalized_max_motion: float | None
    cumulative_mean_displacement_px: float | None
    cumulative_max_displacement_px: float | None
    cumulative_normalized_mean_motion: float | None
    cumulative_normalized_max_motion: float | None
    cell_pitch_px: float | None
    blur_score: float | None
    consecutive_quality_confirmation_count: int
    recognition_eligible: bool
    rejection_reasons: tuple[QualityRejectionReason, ...]

    @property
    def rejection_reason(self) -> QualityRejectionReason | None:
        return self.rejection_reasons[0] if self.rejection_reasons else None


class TemporalQualityGate:
    """Assess motion and board-ROI sharpness without recognition or tracking."""

    def __init__(self, config: TemporalConfig | None = None) -> None:
        if config is not None and not isinstance(config, TemporalConfig):
            raise TypeError("config must be a TemporalConfig")
        self.config = config if config is not None else TemporalConfig()
        self.reset()

    @property
    def consecutive_quality_confirmation_count(self) -> int:
        return self._quality_confirmation_count

    def reset(self) -> None:
        """Clear geometry and confirmation history after loss or replacement."""
        self._previous_corners: np.ndarray | None = None
        self._anchor_corners: np.ndarray | None = None
        self._winding: int | None = None
        self._consecutive_motion_confirmations = 0
        self._quality_confirmation_count = 0

    def reanchor(
        self,
        tracked_corners_xy: np.ndarray,
        corrected_corners_xy: np.ndarray,
        *,
        material_change_px: float,
    ) -> bool:
        """Reconcile detector pose corrections without counting them as motion.

        Returns ``True`` when the correction is material and a fresh stability
        confirmation run is required.
        """
        if (isinstance(material_change_px, bool)
                or not isinstance(material_change_px, Real)
                or not math.isfinite(float(material_change_px))
                or material_change_px <= 0):
            raise ValueError("material_change_px must be finite and positive")
        tracked = self._validated_corners(tracked_corners_xy)
        corrected = self._validated_corners(corrected_corners_xy)
        if tracked is None or corrected is None:
            raise ValueError("reanchor corners must be valid convex quadrilaterals")
        if self._winding is not None and (
            self._winding_sign(tracked) != self._winding
            or self._winding_sign(corrected) != self._winding
        ):
            raise ValueError("reanchor corners changed canonical winding")
        correction = corrected - tracked
        if (self._previous_corners is None or self._anchor_corners is None
                or float(np.max(np.linalg.norm(correction, axis=1))) > material_change_px):
            self._seed(corrected, self._winding_sign(corrected))
            self._quality_confirmation_count = 0
            return True

        self._previous_corners = self._previous_corners + correction
        self._anchor_corners = self._anchor_corners + correction
        self._winding = self._winding_sign(corrected)
        return False

    def evaluate(
        self,
        board_corners_xy: np.ndarray | None,
        board_image: np.ndarray | None,
        *,
        tracking_valid: bool,
        rows: int | None = None,
        cols: int | None = None,
        board_replaced: bool = False,
        canonical_correspondence_valid: bool = True,
    ) -> FrameQualityResult:
        """Evaluate current tracked corners and a board-only ROI/rectified image.

        ``board_image`` must be a board-specific grayscale or BGR crop, preferably
        rectified to a fixed size. It must not be the full camera scene.
        """
        if type(tracking_valid) is not bool:
            raise ValueError("tracking_valid must be a bool")
        if type(board_replaced) is not bool:
            raise ValueError("board_replaced must be a bool")
        if type(canonical_correspondence_valid) is not bool:
            raise ValueError("canonical_correspondence_valid must be a bool")
        self._validate_grid_dimensions(rows, cols)

        reasons = []
        motion = {}
        pitch = None
        blur_score = None
        sharp = stable = False
        if not tracking_valid:
            self.reset()
            reasons.append(QualityRejectionReason.TRACKING_LOST)
        else:
            if board_replaced:
                self.reset()
            blur_score = self._measure_sharpness(board_image)
            sharp = blur_score is not None and blur_score >= self.config.sharpness_threshold
            corners = self._validated_corners(board_corners_xy)
            if corners is None:
                self.reset()
                reasons.append(QualityRejectionReason.INVALID_CORNERS)
            elif not canonical_correspondence_valid:
                self.reset()
                reasons.append(QualityRejectionReason.INVALID_CANONICAL_CORRESPONDENCE)
            else:
                winding = self._winding_sign(corners)
                pitch = self._cell_pitch(corners, rows, cols)
                if self._winding is not None and winding != self._winding:
                    # Seed a fresh history without comparing opposite corner orders.
                    self.reset()
                    self._seed(corners, winding)
                    reasons.append(QualityRejectionReason.INVALID_CANONICAL_CORRESPONDENCE)
                else:
                    motion = self._update_motion(corners, winding, pitch)
                    stable = self._consecutive_motion_confirmations >= self.config.stable_confirmations

            # Geometry errors precede image errors, which precede motion errors.
            valid_geometry = not reasons
            if blur_score is None:
                reasons.append(QualityRejectionReason.INVALID_BOARD_IMAGE)
            elif not sharp:
                reasons.append(QualityRejectionReason.BLURRY)
            if valid_geometry and not stable:
                reasons.append(
                    QualityRejectionReason.UNSTABLE_MOTION if motion
                    else QualityRejectionReason.INSUFFICIENT_MOTION_HISTORY
                )

        if stable and sharp:
            self._quality_confirmation_count += 1
        else:
            self._quality_confirmation_count = 0
        return FrameQualityResult(
            tracking_valid=tracking_valid,
            geometrically_stable=stable,
            sharp=sharp,
            mean_corner_displacement_px=motion.get("mean_px"),
            max_corner_displacement_px=motion.get("max_px"),
            normalized_mean_motion=motion.get("normalized_mean"),
            normalized_max_motion=motion.get("normalized_max"),
            cumulative_mean_displacement_px=motion.get("cumulative_mean_px"),
            cumulative_max_displacement_px=motion.get("cumulative_max_px"),
            cumulative_normalized_mean_motion=motion.get("cumulative_normalized_mean"),
            cumulative_normalized_max_motion=motion.get("cumulative_normalized_max"),
            cell_pitch_px=pitch,
            blur_score=blur_score,
            consecutive_quality_confirmation_count=self._quality_confirmation_count,
            recognition_eligible=stable and sharp,
            rejection_reasons=tuple(reasons),
        )

    @staticmethod
    def _validate_grid_dimensions(rows: int | None, cols: int | None) -> None:
        if (rows is None) != (cols is None):
            raise ValueError("rows and cols must either both be supplied or both omitted")
        if rows is not None and (
            type(rows) is not int or type(cols) is not int or rows <= 0 or cols <= 0
        ):
            raise ValueError("rows and cols must be positive integers")

    def _validated_corners(self, corners_xy: np.ndarray | None) -> np.ndarray | None:
        if corners_xy is None:
            return None
        try:
            corners = np.asarray(corners_xy, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return None
        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            return None
        polygon = corners.astype(np.float32)
        if not np.isfinite(polygon).all() or not cv2.isContourConvex(polygon):
            return None
        area = float(cv2.contourArea(polygon))
        if not math.isfinite(area) or area < self.config.min_board_area_px:
            return None
        return corners.copy()

    @staticmethod
    def _winding_sign(corners: np.ndarray) -> int:
        area = float(cv2.contourArea(corners.astype(np.float32), oriented=True))
        return 1 if area > 0 else -1

    @staticmethod
    def _cell_pitch(
        corners: np.ndarray, rows: int | None, cols: int | None,
    ) -> float | None:
        if rows is None or cols is None:
            return None
        top = float(np.linalg.norm(corners[1] - corners[0]))
        bottom = float(np.linalg.norm(corners[2] - corners[3]))
        left = float(np.linalg.norm(corners[3] - corners[0]))
        right = float(np.linalg.norm(corners[2] - corners[1]))
        horizontal_pitch = (top + bottom) / (2 * cols)
        vertical_pitch = (left + right) / (2 * rows)
        pitch = (horizontal_pitch + vertical_pitch) / 2
        return pitch if math.isfinite(pitch) and pitch > 0 else None

    def _seed(self, corners: np.ndarray, winding: int) -> None:
        self._previous_corners = corners.copy()
        self._anchor_corners = corners.copy()
        self._winding = winding
        self._consecutive_motion_confirmations = 0

    def _update_motion(
        self,
        corners: np.ndarray,
        winding: int,
        cell_pitch: float | None,
    ) -> dict[str, float | None]:
        if self._previous_corners is None or self._anchor_corners is None:
            self._seed(corners, winding)
            return {}

        step = np.linalg.norm(corners - self._previous_corners, axis=1)
        cumulative = np.linalg.norm(corners - self._anchor_corners, axis=1)
        mean_px = float(np.mean(step))
        max_px = float(np.max(step))
        cumulative_mean_px = float(np.mean(cumulative))
        cumulative_max_px = float(np.max(cumulative))
        normalized_mean = mean_px / cell_pitch if cell_pitch is not None else None
        normalized_max = max_px / cell_pitch if cell_pitch is not None else None
        cumulative_normalized_mean = (
            cumulative_mean_px / cell_pitch if cell_pitch is not None else None
        )
        cumulative_normalized_max = (
            cumulative_max_px / cell_pitch if cell_pitch is not None else None
        )

        config = self.config
        step_ok = (
            mean_px <= config.max_mean_corner_displacement_px
            and max_px <= config.max_corner_displacement_px
            and (
                normalized_mean is None
                or normalized_mean <= config.max_mean_motion_cell_fraction
            )
            and (
                normalized_max is None
                or normalized_max <= config.max_motion_cell_fraction
            )
        )
        cumulative_ok = (
            cumulative_mean_px <= config.max_cumulative_mean_displacement_px
            and cumulative_max_px <= config.max_cumulative_displacement_px
            and (
                cumulative_normalized_mean is None
                or cumulative_normalized_mean <= config.max_cumulative_mean_cell_fraction
            )
            and (
                cumulative_normalized_max is None
                or cumulative_normalized_max <= config.max_cumulative_cell_fraction
            )
        )
        self._previous_corners = corners.copy()
        self._winding = winding
        if step_ok and cumulative_ok:
            self._consecutive_motion_confirmations += 1
        else:
            self._consecutive_motion_confirmations = 0
            self._anchor_corners = corners.copy()
        return {
            "mean_px": mean_px,
            "max_px": max_px,
            "normalized_mean": normalized_mean,
            "normalized_max": normalized_max,
            "cumulative_mean_px": cumulative_mean_px,
            "cumulative_max_px": cumulative_max_px,
            "cumulative_normalized_mean": cumulative_normalized_mean,
            "cumulative_normalized_max": cumulative_normalized_max,
        }

    @staticmethod
    def _measure_sharpness(image: np.ndarray | None) -> float | None:
        if (not isinstance(image, np.ndarray) or not image.size
                or image.dtype != np.uint8):
            return None
        if image.ndim == 2:
            gray = image
        elif image.ndim == 3 and image.shape[2] == 3:
            try:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            except cv2.error:
                return None
        else:
            return None
        if min(gray.shape) < 3:
            return None
        try:
            score = laplacian_variance(gray)
        except (ValueError, cv2.error):
            return None
        return score if math.isfinite(score) else None
