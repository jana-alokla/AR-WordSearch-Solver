"""T5.4: compare raw canonical board views and restore foreground camera pixels."""
from __future__ import annotations

from dataclasses import dataclass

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


class BoardOcclusionDetector:
    """One explicit, fixed reference per stream. Supply every raw result in order."""

    def __init__(self, config: OcclusionConfig = OcclusionConfig()) -> None:
        if not isinstance(config, OcclusionConfig):
            raise TypeError("config must be an OcclusionConfig")
        self.config = config
        self.reset()

    def reset(self) -> None:
        """Discard the reference, including its local appearance bounds."""
        self._context = self._reference = None

    @property
    def reference_available(self) -> bool:
        return self._reference is not None

    def _mapping(self, frame: np.ndarray, raw: LiveFrameResult
                 ) -> tuple[np.ndarray, tuple[int, int], bool] | None:
        """Reuse T5.3 validation only. Never smooth the comparison transform."""
        _validate_image(frame, 3, "frame")
        board = _board_corners(raw) if isinstance(raw, LiveFrameResult) else None
        pose = None if board is None else _pose(board, raw.board_to_frame_homography)
        if pose is None or frame.shape[:2] != (raw.image_height, raw.image_width):
            self.reset()
            return None
        corners, forward, _ = pose
        edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
        area = cv2.contourArea(corners.astype(np.float32))
        if min(edges) < 16 or area < 16 * max(edges):
            self.reset()
            return None
        context = (raw.puzzle_generation, raw.orientation_angle, raw.canonical_rows,
                   raw.canonical_cols, raw.canonical_cell_size_px)
        if context != self._context:
            self.reset()
            self._context = context
        w, h = raw.canonical_board_width_px, raw.canonical_board_height_px
        scale = min(1., 383 / (max(w, h) - 1))
        size = (max(2, round((w - 1) * scale) + 1), max(2, round((h - 1) * scale) + 1))
        # Match the extreme pixel centers even after rounding the short side.
        forward[:, 0] *= (w - 1) / (size[0] - 1)
        forward[:, 1] *= (h - 1) / (size[1] - 1)
        limit = (raw.image_width - 1, raw.image_height - 1)
        inside = bool((corners >= 0).all() and (corners <= limit).all())
        return forward, size, inside

    def capture_reference(self, frame: np.ndarray, raw_result: LiveFrameResult) -> bool:
        """Enroll only a fully in-frame board. Caller guarantees a clear, unpainted view."""
        mapping = self._mapping(frame, raw_result)
        if mapping is None:
            return False
        forward, size, inside = mapping
        quality = raw_result.quality_result
        if not inside or (quality is not None and not quality.recognition_eligible):
            return False
        view = cv2.warpPerspective(frame, forward, size, flags=_RECTIFY)
        reference = cv2.cvtColor(view, cv2.COLOR_BGR2YCrCb)
        # A match anywhere in the local 3x3 range tolerates small edge shifts.
        y = cv2.extractChannel(reference, 0)
        edges = cv2.compare(cv2.morphologyEx(y, cv2.MORPH_GRADIENT, None), 80, cv2.CMP_GT)
        radius = min(16, size[0] // (2 * raw_result.canonical_cols))
        self._reference = (y, cv2.erode(reference, None), cv2.dilate(reference, None), edges, radius)
        return True

    def _foreground(self, view: np.ndarray, valid: np.ndarray) -> np.ndarray:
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
        evidence = cv2.bitwise_and(cv2.bitwise_not(matches), valid)

        # A printed edge must disappear across a wider window than the alignment
        # tolerance. Require a cluster of at least six such pixels in a 5x5 patch.
        contrast = cv2.morphologyEx(y, cv2.MORPH_GRADIENT, _LOCAL)
        flat = cv2.bitwise_and(cv2.compare(contrast, 24, cv2.CMP_LT), cv2.erode(valid, _LOCAL))
        missing = cv2.bitwise_and(edges, flat)
        density = cv2.blur(missing, (5, 5), borderType=cv2.BORDER_CONSTANT)
        seeds = cv2.compare(density, 60, cv2.CMP_GT)
        if cv2.countNonZero(seeds):
            # A smaller smoothness window lets growth reach the object's boundary.
            nearby = cv2.dilate(seeds, None, iterations=radius)
            weak = cv2.bitwise_not(cv2.inRange(residual, (0, 0, 0), (6, 6, 6)))
            local = cv2.morphologyEx(y, cv2.MORPH_GRADIENT, None)
            smooth = cv2.bitwise_and(cv2.compare(local, 48, cv2.CMP_LT), cv2.erode(valid, None))
            extra = cv2.bitwise_and(nearby, cv2.max(weak, seeds), mask=smooth)
            evidence = cv2.max(evidence, extra)

        opened = cv2.morphologyEx(evidence, cv2.MORPH_OPEN, _CROSS)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _CLOSE)
        return cv2.bitwise_and(cv2.dilate(closed, _CROSS), valid)

    def update(self, frame: np.ndarray, raw_result: LiveFrameResult) -> OcclusionResult:
        """Compare an original BGR frame. A missing mask means withhold protected AR."""
        mapping = self._mapping(frame, raw_result)
        if mapping is None:
            return OcclusionResult("invalid_result")
        if not self.reference_available:
            return OcclusionResult("no_reference")
        forward, size, inside = mapping
        height, width = frame.shape[:2]
        if inside:
            valid = np.full(size[::-1], 255, np.uint8)
        else:
            support = np.full((height, width), 255, np.uint8)
            samples = cv2.warpPerspective(support, forward, size, flags=_RECTIFY)
            valid = cv2.compare(samples, 255, cv2.CMP_EQ)
        visible = cv2.countNonZero(valid)
        if visible < 0.25 * valid.size:
            return OcclusionResult("insufficient_view")
        view = cv2.warpPerspective(frame, forward, size, flags=_RECTIFY)
        mask = self._foreground(view, valid)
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
