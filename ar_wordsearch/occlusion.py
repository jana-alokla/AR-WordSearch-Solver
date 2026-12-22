"""T5.4: compare raw canonical board views and restore foreground camera pixels."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from .live_solver import LiveFrameResult
from .pose_smoothing import _board_corners, _pose
from .projection import _validate_image


@dataclass(frozen=True)
class OcclusionConfig:
    """Residual thresholds in 8-bit OpenCV YCrCb units."""

    luminance_threshold: int = 48
    chroma_threshold: int = 22

    def __post_init__(self) -> None:
        for value in (self.luminance_threshold, self.chroma_threshold):
            if type(value) is not int or not 1 <= value <= 255:
                raise ValueError("thresholds must be integers in [1, 255]")


@dataclass(frozen=True)
class OcclusionResult:
    """Only 'clear' and 'foreground' carry a camera-sized uint8 mask."""

    status: str
    mask: np.ndarray | None = None


_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
_LOCAL = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
_RECTIFY = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
_EDGE_CONTRAST = 80


@dataclass(frozen=True)
class _BoardView:
    forward: np.ndarray
    size: tuple[int, int]
    inside: bool
    context: tuple[int, ...]
    readiness: str


class BoardOcclusionDetector:
    """One explicit, fixed reference per stream. Supply every raw result in order."""

    def __init__(self, config: OcclusionConfig = OcclusionConfig(), *, diagnostics=False) -> None:
        if not isinstance(config, OcclusionConfig):
            raise TypeError("config must be an OcclusionConfig")
        self.config = config
        self.diagnostics = diagnostics
        self.reference_view = self.reference_frame_id = None
        self._context = self._reference = None
        self._points = None
        self._pitch = 0.
        self.readiness = "tracking_loss"
        self.last_capture: str | None = None
        self.last_invalidation: str | None = None

    def reset(self, reason: str = "manual_reset") -> None:
        """Discard the reference, including its local appearance bounds."""
        if self.reference_available:
            self.last_invalidation = reason
        self._context = self._reference = None
        self.reference_view = self.reference_frame_id = None
        self._points = None
        self._pitch = 0.
        self.readiness = "tracking_loss"

    @property
    def reference_available(self) -> bool:
        return self._reference is not None

    @staticmethod
    def _inspect(frame: np.ndarray, raw: LiveFrameResult) -> _BoardView | str:
        """Check the raw view without mutating the enrolled reference."""
        _validate_image(frame, 3, "frame")
        if not isinstance(raw, LiveFrameResult):
            return "invalid_geometry"
        board = _board_corners(raw)
        pose = None if board is None else _pose(board, raw.board_to_frame_homography)
        if pose is None or frame.shape[:2] != (raw.image_height, raw.image_width):
            if raw.replacement_confirmed:
                return "confirmed_replacement"
            if raw.replacement_suspected:
                return "replacement_suspected"
            if not raw.tracking_valid:
                return "tracking_loss"
            if not raw.orientation_resolved:
                return "unresolved_orientation"
            if not raw.results_trusted:
                return "untrusted_results"
            return "invalid_geometry"
        corners, forward, _ = pose
        edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
        area = cv2.contourArea(corners.astype(np.float32))
        if min(edges) < 16 or area < 16 * max(edges):
            return "invalid_geometry"
        context = (raw.puzzle_generation, raw.orientation_angle, raw.canonical_rows,
                   raw.canonical_cols, raw.canonical_cell_size_px)
        w, h = raw.canonical_board_width_px, raw.canonical_board_height_px
        scale = min(1., 383 / (max(w, h) - 1))
        size = (max(2, round((w - 1) * scale) + 1), max(2, round((h - 1) * scale) + 1))
        # Match the extreme pixel centers even after rounding the short side.
        forward[:, 0] *= (w - 1) / (size[0] - 1)
        forward[:, 1] *= (h - 1) / (size[1] - 1)
        limit = (raw.image_width - 1, raw.image_height - 1)
        inside = bool((corners >= 0).all() and (corners <= limit).all())
        quality = raw.quality_result
        readiness = "ready"
        if not inside:
            readiness = "incomplete_visibility"
        elif quality is not None and not quality.recognition_eligible:
            readiness = quality.rejection_reason.name.lower() if quality.rejection_reason else "quality_rejected"
        return _BoardView(forward, size, inside, context, readiness)

    def reference_readiness(self, frame: np.ndarray, raw: LiveFrameResult) -> str:
        """Return 'ready' or the first capture blocker, without changing state."""
        view = self._inspect(frame, raw)
        return view if isinstance(view, str) else view.readiness

    def _mapping(self, frame: np.ndarray, raw: LiveFrameResult) -> _BoardView | None:
        view = self._inspect(frame, raw)
        if isinstance(view, str):
            # A dimension change can also invalidate tracking on this frame.
            event = raw.metrics.get("last_generation_transition") if isinstance(raw, LiveFrameResult) else None
            if (event and event["frame_id"] == raw.frame_id and
                    event["trigger"] in ("scheduled_dimension_change", "reacquired_dimension_change")):
                self.reset("incompatible_geometry")
            else:
                self.reset(view)
            self.readiness = view
            return None
        if view.context != self._context:
            if self._context is not None:
                if view.context[0] != self._context[0]:
                    self.reset("generation_change")
                elif view.context[1] != self._context[1]:
                    self.reset("orientation_change")
                else:
                    self.reset("incompatible_geometry")
            self._context = view.context
        self.readiness = view.readiness
        return view

    def capture_reference(self, frame: np.ndarray, raw_result: LiveFrameResult) -> bool:
        """Enroll only a fully in-frame board. Caller guarantees a clear, unpainted view."""
        mapping = self._mapping(frame, raw_result)
        if mapping is None or mapping.readiness != "ready":
            self.last_capture = self.readiness
            return False
        forward, size = mapping.forward, mapping.size
        view = cv2.warpPerspective(frame, forward, size, flags=_RECTIFY)
        self._enroll(view, raw_result.canonical_rows, raw_result.canonical_cols)
        if self.diagnostics:
            self.reference_view = view
            self.reference_frame_id = raw_result.frame_id
        self.last_capture = "captured"
        return True

    def _enroll(self, view, rows, cols):
        size = view.shape[1], view.shape[0]
        reference = cv2.cvtColor(view, cv2.COLOR_BGR2YCrCb)
        # A match anywhere in the local 3x3 range tolerates small edge shifts.
        y = cv2.extractChannel(reference, 0)
        edges = cv2.compare(cv2.morphologyEx(y, cv2.MORPH_GRADIENT, None), _EDGE_CONTRAST, cv2.CMP_GT)
        radius = min(16, size[0] // (2 * cols))
        self._pitch = min(size[0] / cols, size[1] / rows)
        self._points = cv2.goodFeaturesToTrack(y, maxCorners=120, qualityLevel=.01,
                                               minDistance=self._pitch / 2)
        self._reference = (y, cv2.erode(reference, None), cv2.dilate(reference, None), edges, radius)

    def _registration(self, view: np.ndarray, forward: np.ndarray,
                      frame_size: tuple[int, int], trace=None) -> np.ndarray | None:
        """Correct small whole-board drift for comparison and mask projection only."""
        points = self._points
        if trace is not None:
            trace.registration.update(attempted=True, rejection_reason=None)
        if points is None or len(points) < 12:
            return _reject(trace, "insufficient_features")
        y = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        current, status, _ = cv2.calcOpticalFlowPyrLK(
            self._reference[0], y, points, None, maxLevel=1)
        if current is None or status is None:
            return _reject(trace, "optical_flow_failed")
        valid = status.ravel() != 0
        required = max(12, len(points) // 2 + 1)
        if trace is not None:
            trace.registration["valid_correspondences"] = int(valid.sum())
        if valid.sum() < required:
            return _reject(trace, "insufficient_correspondences")
        source = points[valid].reshape(-1, 2)
        target = current[valid].reshape(-1, 2)
        # Require a majority of the original features within one comparison
        # pixel and support around the board, not just on a moving object.
        motion, mask = cv2.findHomography(source, target, cv2.RANSAC, 1.0)
        if motion is None or mask is None:
            return _reject(trace, "homography_failed")
        if not np.isfinite(motion).all():
            return _reject(trace, "nonfinite_homography")
        if trace is not None:
            trace.fit = source, target, motion, mask
        if mask.sum() < required:
            return _reject(trace, "insufficient_inliers")
        h, w = y.shape
        keep = mask.ravel() != 0
        inliers = source[keep]
        quadrants = (inliers[:, 0] >= w / 2) + 2 * (inliers[:, 1] >= h / 2)
        if len(np.unique(quadrants)) != 4:
            return _reject(trace, "insufficient_quadrants")

        # The 3x3 reference bounds already tolerate one pixel. Require RMS
        # motion beyond that noise floor, not just one extrapolated corner.
        if np.mean(np.sum((target[keep] - inliers) ** 2, axis=1)) <= 1:
            return _reject(trace, "within_one_pixel")
        # Reject large corrections and leave partial views to the raw checks.
        corners = np.float32([[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]])
        delta = cv2.perspectiveTransform(corners, motion) - corners
        if np.linalg.norm(delta, axis=2).max() > self._pitch / 4:
            return _reject(trace, "exceeds_quarter_cell")
        corrected = forward @ motion
        projected = cv2.perspectiveTransform(corners, corrected)
        if not ((projected >= 0).all() and (projected <= np.array(frame_size) - 1).all()):
            return _reject(trace, "outside_frame")
        if trace is not None:
            trace.registration["accepted"] = True
        return corrected

    def _foreground(self, view: np.ndarray, valid: np.ndarray, trace=None) -> np.ndarray:
        ref_y, low, high, edges, radius = self._reference
        current = cv2.cvtColor(view, cv2.COLOR_BGR2YCrCb)
        y = cv2.extractChannel(current, 0)
        # Reject implausible exposure offsets instead of explaining away a large object.
        delta = cv2.subtract(y, ref_y, dtype=cv2.CV_16S)
        shift = int(np.median(delta[valid != 0]))
        if abs(shift) <= 40:
            cv2.subtract(current, (shift, 0, 0), dst=current)
        residual = cv2.max(cv2.subtract(low, current), cv2.subtract(current, high))
        c = self.config.chroma_threshold
        matches = cv2.inRange(residual, (0, 0, 0), (self.config.luminance_threshold, c, c))
        strong = cv2.bitwise_and(cv2.bitwise_not(matches), valid)
        evidence = strong
        if trace is not None:
            trace.data.update(median_delta_y=shift, applied_shift_y=shift if abs(shift) <= 40 else 0)
            trace.images.update(compensated_ycrcb=current, residual_ycrcb=residual, delta_y=delta)
            trace.masks.update(strong=strong, reference_edges=edges)

        # A printed edge must disappear across a wider window than the alignment
        # tolerance. Require a cluster of at least six such pixels in a 5x5 patch.
        contrast = cv2.morphologyEx(y, cv2.MORPH_GRADIENT, _LOCAL)
        flat = cv2.bitwise_and(cv2.compare(contrast, 24, cv2.CMP_LT), cv2.erode(valid, _LOCAL))
        missing = cv2.bitwise_and(edges, flat)
        density = cv2.blur(missing, (5, 5), borderType=cv2.BORDER_CONSTANT)
        seeds = cv2.compare(density, 60, cv2.CMP_GT)
        local = cv2.morphologyEx(y, cv2.MORPH_GRADIENT, None)
        if cv2.countNonZero(seeds):
            # A smaller smoothness window lets growth reach the object's boundary.
            nearby = cv2.dilate(seeds, None, iterations=radius)
            weak = cv2.bitwise_not(cv2.inRange(residual, (0, 0, 0), (6, 6, 6)))
            smooth = cv2.bitwise_and(cv2.compare(local, 48, cv2.CMP_LT), cv2.erode(valid, None))
            extra = cv2.bitwise_and(nearby, cv2.max(weak, seeds), mask=smooth)
            evidence = cv2.max(evidence, extra)

        opened = cv2.morphologyEx(evidence, cv2.MORPH_OPEN, _CROSS)
        if trace is not None:
            trace.masks.update(missing_edges=missing, structural_seeds=seeds,
                               before_open=evidence, opened=opened)
        # A pen crossing dark ink can split into strips too thin for opening.
        # Recover only sharp boundary residuals near a surviving foreground
        # core. Restoring diffuse residuals here also spreads defocus artifacts.
        nearby_strong = cv2.bitwise_and(cv2.dilate(opened, _LOCAL), strong)
        boundary = cv2.compare(local, _EDGE_CONTRAST, cv2.CMP_GT)
        opened = cv2.max(opened, cv2.bitwise_and(nearby_strong, boundary))
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _CLOSE)
        dilated = cv2.dilate(closed, _CROSS)
        if trace is not None:
            trace.masks.update(restored=opened, closed=closed, dilated=dilated)
        return cv2.bitwise_and(dilated, valid)

    def update(self, frame: np.ndarray, raw_result: LiveFrameResult, *, trace=None) -> OcclusionResult:
        """Compare an original BGR frame. A missing mask means withhold protected AR."""
        mapping = self._mapping(frame, raw_result)
        if mapping is None:
            return OcclusionResult("invalid_result")
        if not self.reference_available:
            return OcclusionResult("no_reference")
        if trace is not None:
            trace.images["reference"] = self.reference_view
            trace.data.update(reference_frame_id=self.reference_frame_id,
                              reference_age_frames=raw_result.frame_id - self.reference_frame_id)
        return self._compare(frame, mapping.forward, mapping.size, mapping.inside, trace)

    def _compare(self, frame, forward, size, inside, trace=None):
        if trace is not None:
            trace.data.update(comparison_to_frame=forward.copy(), inside=inside)
            trace.registration.update(features=0 if self._points is None else len(self._points),
                                      pitch_px=self._pitch)
        height, width = frame.shape[:2]
        if inside:
            valid = np.full(size[::-1], 255, np.uint8)
        else:
            support = np.full((height, width), 255, np.uint8)
            samples = cv2.warpPerspective(support, forward, size, flags=_RECTIFY)
            valid = cv2.compare(samples, 255, cv2.CMP_EQ)
        visible = cv2.countNonZero(valid)
        if trace is not None:
            trace.masks["valid"] = valid
        if visible < 0.25 * valid.size:
            if trace is not None:
                trace.registration["rejection_reason"] = "insufficient_view"
            return OcclusionResult("insufficient_view")
        view = cv2.warpPerspective(frame, forward, size, flags=_RECTIFY)
        if trace is not None:
            trace.images["before_registration"] = view
            start = perf_counter()
        corrected = self._registration(view, forward, (width, height), trace) if inside else None
        if corrected is not None:
            # Sample the original frame, avoiding a second interpolation of the view.
            forward = corrected
            view = cv2.warpPerspective(frame, forward, size, flags=_RECTIFY)
        if trace is not None:
            trace.data["registration_ms"] = (perf_counter() - start) * 1000
            trace.images["after_registration"] = view
            trace.data["effective_to_frame"] = forward.copy()
            start = perf_counter()
        mask = self._foreground(view, valid, trace)
        if trace is not None:
            trace.data["foreground_ms"] = (perf_counter() - start) * 1000
            trace.masks["canonical_mask"] = mask
        count = cv2.countNonZero(mask)
        if count > 0.60 * visible:
            return OcclusionResult("excessive_change")
        if not count:
            return OcclusionResult("clear", np.zeros((height, width), np.uint8))
        # Keep a zero origin for inverse samples at projective infinity (T5.2).
        mask = cv2.copyMakeBorder(mask, 1, 0, 1, 0, cv2.BORDER_CONSTANT)
        forward[:, 2] -= forward[:, 0] + forward[:, 1]
        projected = cv2.warpPerspective(mask, forward, (width, height), flags=cv2.INTER_NEAREST)
        return OcclusionResult("foreground", projected)


def _reject(trace, reason):
    if trace is not None:
        trace.registration["rejection_reason"] = reason
    return None


def apply_occlusion(frame: np.ndarray, ar_display: np.ndarray,
                    mask: np.ndarray | None) -> np.ndarray:
    """Return a new unmirrored BGR display. None suppresses all AR, zero preserves it."""
    _validate_image(frame, 3, "frame")
    _validate_image(ar_display, 3, "ar_display")
    if frame.shape != ar_display.shape:
        raise ValueError("display must match the camera frame")
    if mask is None:
        return frame.copy()
    if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.shape != frame.shape[:2]:
        raise ValueError("expected a frame-sized uint8 mask")
    output = ar_display.copy()
    cv2.copyTo(frame, mask, output)
    # Fast binary path for the detector, with optional soft edges for callers.
    soft = cv2.inRange(mask, 1, 254)
    if cv2.countNonZero(soft):
        edge = soft != 0
        m = mask[edge, None].astype(np.uint16)
        output[edge] = (m * frame[edge] + (255 - m) * ar_display[edge] + 127) // 255
    return output
