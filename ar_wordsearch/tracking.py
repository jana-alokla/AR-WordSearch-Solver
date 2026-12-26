"""Sparse Lucas-Kanade tracking with RANSAC planar homography validation."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
import math

import cv2
import numpy as np


class TrackingFailureReason(Enum):
    NOT_INITIALIZED = auto()
    INVALID_FRAME = auto()
    INVALID_BOARD_GEOMETRY = auto()
    INVALID_HOMOGRAPHY = auto()
    INVALID_PROJECTIVE_DENOMINATOR = auto()
    INSUFFICIENT_FEATURES = auto()
    POOR_SPATIAL_DISTRIBUTION = auto()
    OPTICAL_FLOW_FAILED = auto()
    INSUFFICIENT_TRACKED_POINTS = auto()
    HOMOGRAPHY_ESTIMATION_FAILED = auto()
    INSUFFICIENT_INLIERS = auto()
    LOW_INLIER_RATIO = auto()
    HIGH_REPROJECTION_ERROR = auto()
    IMPLAUSIBLE_SCALE_CHANGE = auto()


@dataclass(frozen=True)
class TrackingConfig:
    """Provisional tracker thresholds; calibrate for the camera and board.

    At least twelve forward/backward-validated tracks, eight RANSAC inliers, and a 0.5
    inlier ratio provide redundancy beyond the four-point homography minimum.
    Inliers must span at least four of sixteen canonical bins and 35% of each
    board axis to discourage a transform fitted to one local patch. The 1.5 px
    flow, 2 px median, and 5 px 90th-percentile limits are initial pixel-scale
    error budgets. The broad 0.25..4.0 area ratio permits abrupt distance changes
    while rejecting collapsed or explosive projections. None is camera-calibrated.
    """

    max_features: int = 400
    min_features: int = 16
    min_tracked_points: int = 12
    min_inliers: int = 8
    quality_level: float = 0.01
    min_distance_px: float = 8.0
    block_size: int = 7
    distribution_rows: int = 4
    distribution_cols: int = 4
    max_features_per_bin: int = 40
    min_spatial_bins: int = 4
    min_spatial_span_fraction: float = 0.35
    forward_backward_max_error_px: float = 1.5
    # Smaller patches reduce within-window rotation across moving print.
    lk_window_size: tuple[int, int] = (15, 15)
    lk_max_level: int = 3
    lk_iterations: int = 30
    lk_epsilon: float = 0.01
    ransac_reprojection_threshold_px: float = 3.0
    ransac_max_iterations: int = 2000
    ransac_confidence: float = 0.995
    min_inlier_ratio: float = 0.5
    max_median_reprojection_error_px: float = 2.0
    max_p90_reprojection_error_px: float = 5.0
    min_board_area_px: float = 100.0
    min_board_area_scale_ratio: float = 0.25
    max_board_area_scale_ratio: float = 4.0
    min_projective_denominator: float = 1e-10
    max_homography_condition: float = 1e12
    replenish_below_fraction: float = 0.65

    def __post_init__(self) -> None:
        integer_fields = (
            "max_features", "min_features", "min_tracked_points", "min_inliers",
            "block_size", "distribution_rows", "distribution_cols",
            "max_features_per_bin", "min_spatial_bins", "lk_max_level",
            "lk_iterations", "ransac_max_iterations",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_features < self.min_features:
            raise ValueError("max_features must be at least min_features")
        if self.min_tracked_points < 4 or self.min_inliers < 4:
            raise ValueError("At least four points are required for homography estimation")
        if self.min_inliers > self.min_tracked_points:
            raise ValueError("min_inliers cannot exceed min_tracked_points")
        if self.min_spatial_bins > self.distribution_rows * self.distribution_cols:
            raise ValueError("min_spatial_bins exceeds the distribution grid")
        if (not isinstance(self.lk_window_size, tuple) or len(self.lk_window_size) != 2
                or any(type(size) is not int or size < 3 or size % 2 == 0
                       for size in self.lk_window_size)):
            raise ValueError("lk_window_size must contain two positive odd integers")

        bounded = {
            "quality_level": (0.0, 1.0),
            "min_inlier_ratio": (0.0, 1.0),
            "min_spatial_span_fraction": (0.0, 1.0),
            "replenish_below_fraction": (0.0, 1.0),
        }
        for name, (low, high) in bounded.items():
            value = getattr(self, name)
            if not math.isfinite(value) or not low < value <= high:
                raise ValueError(f"{name} must be greater than {low} and at most {high}")
        if not math.isfinite(self.ransac_confidence) or not 0 < self.ransac_confidence < 1:
            raise ValueError("ransac_confidence must be greater than 0 and less than 1")

        positive = (
            "min_distance_px", "lk_epsilon", "ransac_reprojection_threshold_px",
            "max_median_reprojection_error_px", "max_p90_reprojection_error_px",
            "min_board_area_px", "min_projective_denominator",
            "max_homography_condition",
        )
        for name in positive:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")
        if (not math.isfinite(self.forward_backward_max_error_px)
                or self.forward_backward_max_error_px <= 0):
            raise ValueError("forward_backward_max_error_px must be finite and positive")
        if (not math.isfinite(self.min_board_area_scale_ratio)
                or not math.isfinite(self.max_board_area_scale_ratio)
                or not 0 < self.min_board_area_scale_ratio <= 1
                or self.max_board_area_scale_ratio < 1
                or self.min_board_area_scale_ratio >= self.max_board_area_scale_ratio):
            raise ValueError("Board area scale ratios must straddle 1")


@dataclass(frozen=True)
class TrackingResult:
    """One initialization/update result; invalid results never expose old geometry."""

    valid: bool
    redetection_required: bool
    failure_reason: TrackingFailureReason | None = None
    previous_to_current_homography: np.ndarray | None = None
    frame_to_board_homography: np.ndarray | None = None
    board_to_frame_homography: np.ndarray | None = None
    board_corners_xy: np.ndarray | None = None
    tracked_point_count: int = 0
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    inlier_spatial_bins: int = 0
    inlier_span_fraction: tuple[float, float] = (0.0, 0.0)
    median_forward_backward_error_px: float | None = None
    median_reprojection_error_px: float | None = None
    p90_reprojection_error_px: float | None = None
    feature_count: int = 0
    replenished_count: int = 0


def _validate_gray(frame: np.ndarray) -> bool:
    return (
        isinstance(frame, np.ndarray)
        and frame.ndim == 2
        and frame.dtype == np.uint8
        and min(frame.shape, default=0) >= 16
        and frame.size > 0
    )


def _normalize_homography(
    matrix: np.ndarray, condition_limit: float,
) -> np.ndarray | None:
    h = np.asarray(matrix, dtype=np.float64)
    if h.shape != (3, 3) or not np.isfinite(h).all():
        return None
    scale = float(np.linalg.norm(h))
    if not math.isfinite(scale) or scale == 0:
        return None
    h = h / scale
    try:
        singular_values = np.linalg.svd(h, compute_uv=False)
    except np.linalg.LinAlgError:
        return None
    if (singular_values[-1] <= np.finfo(np.float64).eps * singular_values[0]
            or singular_values[0] / singular_values[-1] > condition_limit):
        return None
    return h


def _project_points(
    points_xy: np.ndarray, matrix: np.ndarray, min_denominator: float,
) -> np.ndarray | None:
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    mapped = homogeneous @ matrix.T
    denominator = mapped[:, 2]
    if (not np.isfinite(mapped).all() or
            (np.abs(denominator) <= min_denominator).any() or
            ((denominator > 0).any() and (denominator < 0).any())):
        return None
    projected = mapped[:, :2] / denominator[:, None]
    return projected if np.isfinite(projected).all() else None


def _polygon_area(corners_xy: np.ndarray) -> float:
    return abs(float(cv2.contourArea(np.asarray(corners_xy, dtype=np.float32))))


def _valid_quad(corners_xy: np.ndarray, min_area: float) -> bool:
    corners = np.asarray(corners_xy, dtype=np.float32)
    return (
        corners.shape == (4, 2)
        and bool(np.isfinite(corners).all())
        and bool(cv2.isContourConvex(corners))
        and _polygon_area(corners) >= min_area
    )


class PlanarGridTracker:
    """Track a planar grid between grayscale frames using sparse LK and RANSAC.

    ``board_corners_xy`` must correspond, in order, to the canonical board
    corners represented by ``frame_to_board_homography``. Corner order is
    preserved throughout; the tracker never sorts by screen position.
    """

    def __init__(self, config: TrackingConfig | None = None) -> None:
        if config is not None and not isinstance(config, TrackingConfig):
            raise TypeError("config must be a TrackingConfig")
        self.config = config if config is not None else TrackingConfig()
        self._deactivate()

    def reset(self) -> None:
        """Discard the current track so a new detection can initialize it."""
        self._deactivate()

    @property
    def tracking_valid(self) -> bool:
        return self._active

    @property
    def feature_points(self) -> np.ndarray:
        return self._points.reshape(-1, 2).copy()

    @property
    def frame_to_board_homography(self) -> np.ndarray | None:
        return None if self._frame_to_board is None else self._frame_to_board.copy()

    @property
    def board_to_frame_homography(self) -> np.ndarray | None:
        return None if self._board_to_frame is None else self._board_to_frame.copy()

    @property
    def board_corners_xy(self) -> np.ndarray | None:
        return None if self._board_corners is None else self._board_corners.copy()

    def initialize(
        self,
        gray_frame: np.ndarray,
        board_corners_xy: np.ndarray,
        frame_to_board_homography: np.ndarray,
    ) -> TrackingResult:
        """Initialize from a detected frame-space quad and its canonical transform."""
        self._deactivate()
        if not _validate_gray(gray_frame):
            return self._failure(TrackingFailureReason.INVALID_FRAME)

        try:
            corners = np.asarray(board_corners_xy, dtype=np.float64).reshape(4, 2)
            supplied_h = np.asarray(frame_to_board_homography, dtype=np.float64)
        except (TypeError, ValueError):
            return self._failure(TrackingFailureReason.INVALID_BOARD_GEOMETRY)
        if not _valid_quad(corners, self.config.min_board_area_px):
            return self._failure(TrackingFailureReason.INVALID_BOARD_GEOMETRY)
        height, width = gray_frame.shape
        if ((corners[:, 0] < 0).any() or (corners[:, 0] >= width).any()
                or (corners[:, 1] < 0).any() or (corners[:, 1] >= height).any()):
            return self._failure(TrackingFailureReason.INVALID_BOARD_GEOMETRY)
        frame_to_board = _normalize_homography(
            supplied_h, self.config.max_homography_condition,
        )
        if frame_to_board is None:
            return self._failure(TrackingFailureReason.INVALID_HOMOGRAPHY)
        canonical_corners = _project_points(
            corners, frame_to_board, self.config.min_projective_denominator,
        )
        if canonical_corners is None:
            return self._failure(TrackingFailureReason.INVALID_PROJECTIVE_DENOMINATOR)
        if not _valid_quad(canonical_corners, 1e-6):
            return self._failure(TrackingFailureReason.INVALID_BOARD_GEOMETRY)
        try:
            board_to_frame = np.linalg.inv(frame_to_board)
        except np.linalg.LinAlgError:
            return self._failure(TrackingFailureReason.INVALID_HOMOGRAPHY)

        self._canonical_corners = canonical_corners.copy()
        points = self._detect_features(gray_frame, corners, frame_to_board)
        if len(points) < self.config.min_features:
            return self._failure(
                TrackingFailureReason.INSUFFICIENT_FEATURES, feature_count=len(points),
            )
        bins, spans = self._spatial_distribution(points, frame_to_board)
        if not self._distribution_valid(bins, spans):
            return self._failure(
                TrackingFailureReason.POOR_SPATIAL_DISTRIBUTION,
                feature_count=len(points), inlier_spatial_bins=bins,
                inlier_span_fraction=spans,
            )

        self._previous_gray = gray_frame.copy()
        self._points = points.reshape(-1, 1, 2).astype(np.float32, copy=True)
        self._frame_to_board = frame_to_board.copy()
        self._board_to_frame = board_to_frame
        self._board_corners = corners.copy()
        self._canonical_corners = canonical_corners.copy()
        self._active = True
        return TrackingResult(
            valid=True,
            redetection_required=False,
            frame_to_board_homography=frame_to_board.copy(),
            board_to_frame_homography=board_to_frame.copy(),
            board_corners_xy=corners.astype(np.float32),
            feature_count=len(points),
        )

    def update(self, gray_frame: np.ndarray, *, motion_hint: np.ndarray | None = None) -> TrackingResult:
        """Track into the next frame and publish geometry only after validation."""
        if not self._active:
            return self._failure(TrackingFailureReason.NOT_INITIALIZED)
        if (not _validate_gray(gray_frame)
                or gray_frame.shape != self._previous_gray.shape):
            return self._failure(TrackingFailureReason.INVALID_FRAME)

        if motion_hint is None:
            motion_hint = self._motion_hint(gray_frame)
        flow = self._track_motion(gray_frame, motion_hint)
        if flow is None:
            return self._failure(TrackingFailureReason.OPTICAL_FLOW_FAILED)
        current, fb_error, valid = flow
        previous = self._points.reshape(-1, 2)
        height, width = gray_frame.shape
        valid &= (
            (current[:, 0] >= 0) & (current[:, 0] < width)
            & (current[:, 1] >= 0) & (current[:, 1] < height)
        )
        previous_valid = previous[valid]
        current_valid = current[valid]
        fb_valid = fb_error[valid]
        tracked_count = len(previous_valid)
        median_fb = float(np.median(fb_valid)) if tracked_count else None
        common_metrics = {
            "tracked_point_count": tracked_count,
            "median_forward_backward_error_px": median_fb,
        }
        if tracked_count < self.config.min_tracked_points:
            return self._failure(TrackingFailureReason.INSUFFICIENT_TRACKED_POINTS, **common_metrics)

        try:
            motion, raw_inlier_mask = cv2.findHomography(
                previous_valid, current_valid, cv2.RANSAC,
                self.config.ransac_reprojection_threshold_px,
                maxIters=self.config.ransac_max_iterations,
                confidence=self.config.ransac_confidence,
            )
        except cv2.error:
            motion = None
        if motion is None or raw_inlier_mask is None:
            return self._failure(TrackingFailureReason.HOMOGRAPHY_ESTIMATION_FAILED, **common_metrics)
        motion = _normalize_homography(motion, self.config.max_homography_condition)
        if motion is None:
            return self._failure(TrackingFailureReason.INVALID_HOMOGRAPHY, **common_metrics)
        try:
            inlier_mask = np.asarray(raw_inlier_mask).reshape(-1).astype(bool)
        except (TypeError, ValueError):
            return self._failure(TrackingFailureReason.HOMOGRAPHY_ESTIMATION_FAILED, **common_metrics)
        if len(inlier_mask) != tracked_count:
            return self._failure(TrackingFailureReason.HOMOGRAPHY_ESTIMATION_FAILED, **common_metrics)
        inlier_count = int(inlier_mask.sum())
        inlier_ratio = inlier_count / tracked_count
        common_metrics.update(inlier_count=inlier_count, inlier_ratio=inlier_ratio)
        if inlier_count < self.config.min_inliers:
            return self._failure(TrackingFailureReason.INSUFFICIENT_INLIERS, **common_metrics)
        if inlier_ratio < self.config.min_inlier_ratio:
            return self._failure(TrackingFailureReason.LOW_INLIER_RATIO, **common_metrics)

        previous_inliers = previous_valid[inlier_mask]
        current_inliers = current_valid[inlier_mask]
        bins, spans = self._spatial_distribution(previous_inliers, self._frame_to_board)
        common_metrics.update(inlier_spatial_bins=bins, inlier_span_fraction=spans)
        if not self._distribution_valid(bins, spans):
            return self._failure(TrackingFailureReason.POOR_SPATIAL_DISTRIBUTION, **common_metrics)
        projected = _project_points(
            previous_inliers, motion, self.config.min_projective_denominator,
        )
        if projected is None:
            return self._failure(TrackingFailureReason.INVALID_PROJECTIVE_DENOMINATOR, **common_metrics)
        reprojection_errors = np.linalg.norm(projected - current_inliers, axis=1)
        median_error = float(np.median(reprojection_errors))
        p90_error = float(np.percentile(reprojection_errors, 90))
        common_metrics.update(
            median_reprojection_error_px=median_error, p90_reprojection_error_px=p90_error,
        )
        if (median_error > self.config.max_median_reprojection_error_px
                or p90_error > self.config.max_p90_reprojection_error_px):
            return self._failure(
                TrackingFailureReason.HIGH_REPROJECTION_ERROR, **common_metrics,
            )

        try:
            inverse_motion = np.linalg.inv(motion)
        except np.linalg.LinAlgError:
            return self._failure(TrackingFailureReason.INVALID_HOMOGRAPHY, **common_metrics)
        current_to_board = _normalize_homography(
            self._frame_to_board @ inverse_motion,
            self.config.max_homography_condition,
        )
        if current_to_board is None:
            return self._failure(TrackingFailureReason.INVALID_HOMOGRAPHY, **common_metrics)
        try:
            board_to_current = np.linalg.inv(current_to_board)
        except np.linalg.LinAlgError:
            return self._failure(TrackingFailureReason.INVALID_HOMOGRAPHY, **common_metrics)
        corners = _project_points(
            self._canonical_corners, board_to_current,
            self.config.min_projective_denominator,
        )
        if corners is None:
            return self._failure(
                TrackingFailureReason.INVALID_PROJECTIVE_DENOMINATOR, **common_metrics,
            )
        if not _valid_quad(corners, self.config.min_board_area_px):
            return self._failure(
                TrackingFailureReason.INVALID_BOARD_GEOMETRY, **common_metrics,
            )
        area_ratio = _polygon_area(corners) / _polygon_area(self._board_corners)
        if not (self.config.min_board_area_scale_ratio <= area_ratio
                <= self.config.max_board_area_scale_ratio):
            return self._failure(
                TrackingFailureReason.IMPLAUSIBLE_SCALE_CHANGE, **common_metrics,
            )

        next_feature_points = current_inliers.astype(np.float32)
        replenished_count = 0
        replenish_below = self.config.max_features * self.config.replenish_below_fraction
        if len(next_feature_points) < replenish_below:
            additions = self._detect_features(
                gray_frame, corners, current_to_board, next_feature_points,
            )
            additions = self._validate_replenishment_features(
                self._previous_gray, gray_frame, additions, motion,
            )
            if len(additions):
                combined = np.concatenate((next_feature_points, additions), axis=0)
                next_feature_points = self._select_distributed_features(
                    combined, current_to_board,
                )
                replenished_count = max(0, len(next_feature_points) - len(current_inliers))
        if len(next_feature_points) < self.config.min_features:
            return self._failure(
                TrackingFailureReason.INSUFFICIENT_FEATURES,
                feature_count=len(next_feature_points), **common_metrics,
            )

        self._previous_gray = gray_frame.copy()
        self._points = next_feature_points.reshape(-1, 1, 2).copy()
        self._frame_to_board = current_to_board
        self._board_to_frame = board_to_current
        self._board_corners = corners.copy()
        return TrackingResult(
            valid=True,
            redetection_required=False,
            previous_to_current_homography=motion.copy(),
            frame_to_board_homography=current_to_board.copy(),
            board_to_frame_homography=board_to_current.copy(),
            board_corners_xy=corners.astype(np.float32),
            feature_count=len(next_feature_points),
            replenished_count=replenished_count,
            **common_metrics,
        )

    @staticmethod
    def _match_motion_blur(previous: np.ndarray, current: np.ndarray,
                           corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Match a large directional loss of contrast on the two LK inputs only."""
        x, y, w, h = cv2.boundingRect(corners.astype(np.float32))
        height, width = current.shape
        left, right = max(0, x + w//5), min(width, x + 4*w//5)
        top, bottom = max(0, y + h//5), min(height, y + 4*h//5)
        if right - left < 16 or bottom - top < 16:
            return previous, current

        def edge_ratio(image):
            interior = image[top:bottom, left:right]
            sx, sy = (cv2.meanStdDev(cv2.Sobel(interior, cv2.CV_16S, dx, dy))[1][0, 0]
                      for dx, dy in ((1, 0), (0, 1)))
            return (sx + 1) / (sy + 1)

        a, b = edge_ratio(previous), edge_ratio(current)
        if max(a / b, b / a) > 2.7:
            # Horizontal motion suppresses x gradients, and vice versa.
            kernel = (15, 1) if min(a, b) < .45 else (1, 15)
            if abs(np.log(a)) < abs(np.log(b)):
                previous = cv2.blur(previous, kernel)
            else:
                current = cv2.blur(current, kernel)
        return previous, current

    def _track_motion(self, gray_frame: np.ndarray, hint: np.ndarray | None
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """For fast motion measure residual flow after compensating the predicted pose."""
        if hint is not None:
            corners = cv2.perspectiveTransform(self._board_corners.reshape(-1, 1, 2), hint)
            distance = np.linalg.norm(corners.reshape(-1, 2) - self._board_corners, axis=1)
            if distance.max() > min(self.config.lk_window_size):
                # Align the print before LK so rotation within a patch does not
                # look like translation. Half resolution reduces motion streaks.
                h, w = gray_frame.shape
                size = (w // 2, h // 2)
                down = np.array([[.5, 0, -.25], [0, .5, -.25], [0, 0, 1.]])
                previous = cv2.warpPerspective(self._previous_gray, down @ hint, size,
                                               borderValue=128)
                current = cv2.resize(gray_frame[:2*size[1], :2*size[0]], size,
                                     interpolation=cv2.INTER_AREA)
                previous, current = self._match_motion_blur(previous, current, corners * .5)
                projected = cv2.perspectiveTransform(self._points, down @ hint)
                flow = self._round_trip_flow(cv2.GaussianBlur(previous, (7, 7), .8),
                                             cv2.GaussianBlur(current, (7, 7), .8),
                                             projected, np.eye(3))
                if flow is None:
                    return None
                mapped, error, valid = flow
                error *= 2
                valid &= error <= self.config.forward_backward_max_error_px
                return mapped * 2 + .5, error, valid
        return self._round_trip_flow(self._previous_gray, gray_frame, self._points, hint)

    def _motion_hint(self, gray_frame: np.ndarray) -> np.ndarray | None:
        """Seed flow from consecutive frames when the grid outline is unreliable."""
        height, width = gray_frame.shape
        scale = min(.25, 320 / width, 320 / height)
        size = (max(4, round(width * scale)), max(4, round(height * scale)))
        previous, current = (
            cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)
            for image in (self._previous_gray, gray_frame)
        )
        previous -= previous.mean()
        current -= current.mean()
        # Downweight the room around the paper, which may be stationary.
        center = self._board_corners.mean(axis=0)
        cx, cy = center * scale
        rx, ry = np.maximum(1., np.ptp(self._board_corners, axis=0) * scale * .78)
        y, x = np.ogrid[:size[1], :size[0]]
        window = np.float32(np.maximum(0, 1 - ((x - cx) / rx)**2)
                            * np.maximum(0, 1 - ((y - cy) / ry)**2))
        best, best_motion = .25, None
        for angle in (0, 5, -5, 10, -10, 15, -15, 20, -20, 25, -25):
            rotation = cv2.getRotationMatrix2D((cx, cy), angle, 1.)
            rotated = cv2.warpAffine(previous, rotation, size)
            # phaseCorrelate can apply the window in place.
            shift, response = cv2.phaseCorrelate(rotated, current.copy(), window)
            if response > best and np.isfinite(shift).all():
                best, best_motion = response, (angle, shift)
                if best >= .60:
                    break
        if best_motion is None:
            # A rapid pan can smear just one exposure. Retry translation
            # with directional averaging before falling back to unseeded LK.
            best = .42
            for kernel in ((9, 1), (1, 9)):
                for source, target, sign in ((previous, current, 1), (current, previous, -1)):
                    shift, response = cv2.phaseCorrelate(cv2.blur(source, kernel),
                                                         target.copy(), window)
                    if response > best and np.isfinite(shift).all():
                        best, best_motion = response, (0, sign * np.asarray(shift))
            if best_motion is None:
                return None
        angle, shift = best_motion
        # A subpixel translation in the reduced image can come from the
        # occluder alone. Keep the full LK pyramid for these small shifts.
        if angle == 0 and np.linalg.norm(shift) < 1:
            return None
        hint = np.eye(3)
        hint[:2] = cv2.getRotationMatrix2D(tuple(center), angle, 1.)
        hint[:2, 2] += np.asarray(shift) / scale
        return hint

    def _round_trip_flow(
        self, source: np.ndarray, target: np.ndarray, points: np.ndarray,
        motion_hint: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Track points to the other image and check the return to their origin."""
        config = self.config
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                    config.lk_iterations, config.lk_epsilon)
        options = dict(winSize=config.lk_window_size, maxLevel=config.lk_max_level, criteria=criteria)
        initial = reverse = None
        try:
            if motion_hint is not None:
                # The hint only initializes the search. Both flow directions,
                # RANSAC and the spatial support checks still have to agree.
                initial = cv2.perspectiveTransform(points, motion_hint)
                options.update(flags=cv2.OPTFLOW_USE_INITIAL_FLOW, maxLevel=min(2, config.lk_max_level))
            mapped, outward, _ = cv2.calcOpticalFlowPyrLK(
                source, target, points, initial, **options,
            )
            if mapped is None or outward is None:
                return None
            if motion_hint is not None:
                reverse = cv2.perspectiveTransform(mapped, np.linalg.inv(motion_hint))
            returned, inward, _ = cv2.calcOpticalFlowPyrLK(
                target, source, mapped, reverse, **options,
            )
            if returned is None or inward is None:
                return None
            mapped = np.asarray(mapped, dtype=np.float64).reshape(-1, 2)
            returned = np.asarray(returned, dtype=np.float64).reshape(-1, 2)
            outward = np.asarray(outward, dtype=bool).reshape(-1)
            inward = np.asarray(inward, dtype=bool).reshape(-1)
        except (cv2.error, TypeError, ValueError, np.linalg.LinAlgError):
            return None
        if any(len(array) != len(points) for array in (mapped, returned, outward, inward)):
            return None
        error = np.linalg.norm(returned - points.reshape(-1, 2), axis=1)
        valid = (
            outward & inward & np.isfinite(mapped).all(axis=1)
            & np.isfinite(returned).all(axis=1) & np.isfinite(error)
            & (error <= config.forward_backward_max_error_px)
        )
        return mapped, error, valid

    def _validate_replenishment_features(
        self,
        previous_gray: np.ndarray,
        current_gray: np.ndarray,
        candidates_xy: np.ndarray,
        previous_to_current: np.ndarray,
    ) -> np.ndarray:
        """Keep new corners only when LK agrees with the accepted board motion."""
        candidates = np.asarray(candidates_xy, dtype=np.float32).reshape(-1, 2)
        if not len(candidates):
            return np.empty((0, 2), dtype=np.float32)
        # New points originate in the current image, so reverse the LK direction.
        flow = self._round_trip_flow(current_gray, previous_gray, candidates.reshape(-1, 1, 2),
                                     np.linalg.inv(previous_to_current))
        if flow is None:
            return np.empty((0, 2), dtype=np.float32)
        previous, _, valid = flow
        projected = _project_points(
            previous, previous_to_current, self.config.min_projective_denominator,
        )
        if projected is None:
            return np.empty((0, 2), dtype=np.float32)
        motion_error = np.linalg.norm(projected - candidates, axis=1)
        valid &= motion_error <= self.config.ransac_reprojection_threshold_px
        return candidates[valid].copy()

    def _detect_features(
        self,
        gray_frame: np.ndarray,
        board_corners: np.ndarray,
        frame_to_board: np.ndarray,
        existing_points: np.ndarray | None = None,
    ) -> np.ndarray:
        height, width = gray_frame.shape
        mask = np.zeros((height, width), dtype=np.uint8)
        polygon = np.rint(board_corners).astype(np.int32)
        cv2.fillConvexPoly(mask, polygon, 255)
        if existing_points is not None and len(existing_points):
            for x, y in np.asarray(existing_points).reshape(-1, 2):
                cv2.circle(
                    mask, (round(float(x)), round(float(y))),
                    max(1, round(self.config.min_distance_px)), 0, -1,
                )
        candidates = cv2.goodFeaturesToTrack(
            gray_frame,
            maxCorners=self.config.max_features * 4,
            qualityLevel=self.config.quality_level,
            minDistance=self.config.min_distance_px,
            mask=mask,
            blockSize=self.config.block_size,
            useHarrisDetector=False,
        )
        if candidates is None:
            return np.empty((0, 2), dtype=np.float32)
        return self._select_distributed_features(
            candidates.reshape(-1, 2), frame_to_board,
        )

    def _board_bins(self, points, frame_to_board):
        """Share canonical coordinates for feature sampling and coverage checks."""
        if not len(points):
            return None
        mapped = _project_points(points, frame_to_board, self.config.min_projective_denominator)
        extent = np.ptp(self._canonical_corners, axis=0)
        if mapped is None or np.any(extent <= 0):
            return None
        normalized = (mapped - self._canonical_corners.min(axis=0)) / extent
        shape = np.array([self.config.distribution_cols, self.config.distribution_rows])
        bins = np.clip((normalized * shape).astype(int), 0, shape - 1)
        return normalized, bins[:, 1] * self.config.distribution_cols + bins[:, 0]

    def _select_distributed_features(
        self, points_xy: np.ndarray, frame_to_board: np.ndarray,
    ) -> np.ndarray:
        points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
        distribution = self._board_bins(points, frame_to_board)
        if distribution is None:
            return np.empty((0, 2), dtype=np.float32)
        _, indices = distribution
        buckets: list[list[np.ndarray]] = [
            [] for _ in range(self.config.distribution_rows * self.config.distribution_cols)
        ]
        for point, index in zip(points, indices):
            buckets[index].append(point)

        # Round robin keeps the strongest corners from each region first.
        selected = []
        depth_limit = min(self.config.max_features_per_bin, max(map(len, buckets)))
        for depth in range(depth_limit):
            for bucket in buckets:
                if depth < len(bucket):
                    selected.append(bucket[depth])
                    if len(selected) == self.config.max_features:
                        return np.asarray(selected, dtype=np.float32)
        return np.asarray(selected, dtype=np.float32).reshape(-1, 2)

    def _spatial_distribution(
        self, points_xy: np.ndarray, frame_to_board: np.ndarray,
    ) -> tuple[int, tuple[float, float]]:
        points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
        distribution = self._board_bins(points, frame_to_board)
        if distribution is None:
            return 0, (0.0, 0.0)
        normalized, indices = distribution
        x_span, y_span = np.ptp(normalized, axis=0)
        return len(set(indices)), (float(x_span), float(y_span))

    def _distribution_valid(
        self, occupied_bins: int, spans: tuple[float, float],
    ) -> bool:
        return (
            occupied_bins >= self.config.min_spatial_bins
            and spans[0] >= self.config.min_spatial_span_fraction
            and spans[1] >= self.config.min_spatial_span_fraction
        )

    def _failure(self, reason: TrackingFailureReason, **metrics) -> TrackingResult:
        self._deactivate()
        return TrackingResult(
            valid=False,
            redetection_required=True,
            failure_reason=reason,
            **metrics,
        )

    def _deactivate(self) -> None:
        self._active = False
        self._previous_gray: np.ndarray | None = None
        self._points = np.empty((0, 1, 2), dtype=np.float32)
        self._frame_to_board: np.ndarray | None = None
        self._board_to_frame: np.ndarray | None = None
        self._board_corners: np.ndarray | None = None
        self._canonical_corners: np.ndarray | None = None
