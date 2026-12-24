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


@dataclass(frozen=True)
class _BoardReference:
    luminance: np.ndarray
    print_texture: np.ndarray
    low: np.ndarray
    high: np.ndarray
    edges: np.ndarray
    radius: int
    points: np.ndarray | None
    paper_levels: np.ndarray | None


_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
_LOCAL = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
_PAPER = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
_FLOW_WINDOW = (21, 21)
_FLOW_SUPPORT = cv2.getStructuringElement(cv2.MORPH_RECT, _FLOW_WINDOW)
_RECTIFY = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP


def _print_texture(luminance: np.ndarray) -> np.ndarray:
    """Keep local print contrast for optical flow under uneven lighting."""
    background = cv2.blur(luminance, _FLOW_WINDOW)
    if cv2.minMaxLoc(luminance)[1] <= 220:
        return cv2.addWeighted(luminance, 1, background, -1, 128)

    detail = cv2.subtract(luminance, background, dtype=cv2.CV_32F)
    highlights = cv2.dilate(luminance, _FLOW_SUPPORT)
    contrast = highlights - cv2.erode(luminance, _FLOW_SUPPORT)
    # Keep faded print comparable while limiting amplification on blank paper.
    normalized = cv2.divide(detail, cv2.max(contrast, 32), scale=200, dtype=cv2.CV_32F)
    weight = np.clip((highlights.astype(np.float32) - 220) / 26, 0, 1)
    return cv2.add(detail + weight * (normalized - detail), 128, dtype=cv2.CV_8U)


def _remove_mask_fragments(mask: np.ndarray, strong: np.ndarray, radius: int) -> np.ndarray:
    """Keep long components and compact ones with independent foreground evidence."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    span = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    area = stats[:, cv2.CC_STAT_AREA]
    keep = (area >= .6 * radius ** 2) | (span >= 2 * radius)
    if keep[1:].all():
        return mask
    counts = np.bincount(labels[strong], minlength=len(keep))
    keep |= counts >= 3
    keep[0] = False
    return (keep.astype(np.uint8) * 255)[labels]


def _reference_alignment(reference: _BoardReference, current: np.ndarray,
                         valid: np.ndarray, exposure_shift: int
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Estimate reference sample coordinates and a local luminance correction."""
    points = reference.points
    max_shift = min(18., 1.15 * reference.radius)
    if points is None or len(points) < 12 or max_shift < 1:
        return None

    texture = _print_texture(current)
    flow_options = dict(winSize=_FLOW_WINDOW, maxLevel=2)
    moved, status, error = cv2.calcOpticalFlowPyrLK(
        reference.print_texture, texture, points, None, **flow_options)
    if moved is None:
        return None
    back, back_status, _ = cv2.calcOpticalFlowPyrLK(
        texture, reference.print_texture, moved, None, **flow_options)
    if back is None:
        return None

    original, observed = points.reshape(-1, 2), moved.reshape(-1, 2)
    delta = original - observed
    height, width = current.shape
    keep = ((status.ravel() != 0) & (back_status.ravel() != 0)
            & (error.ravel() < 22)
            & (np.linalg.norm(back.reshape(-1, 2) - original, axis=1) < .7)
            & (np.linalg.norm(delta, axis=1) <= max_shift)
            & (observed >= 0).all(axis=1)
            & (observed <= (width - 1, height - 1)).all(axis=1))
    matches = np.flatnonzero(keep)
    # Keep only tracks whose current patch is supported by camera pixels.
    supported = cv2.erode(valid, _FLOW_SUPPORT)
    x, y = np.rint(observed[matches]).astype(np.int32).T
    visible = supported[y, x] != 0
    matches, x, y = matches[visible], x[visible], y[visible]
    if len(matches) < 12:
        return None

    original, observed = original[matches], observed[matches]
    delta = original - observed
    # Measure bright paper around matched print, where an opaque object
    # normally removes the very features needed to estimate illumination.
    paper_levels = cv2.dilate(current, _PAPER)[y, x].astype(np.float32)
    paper_levels = np.clip(paper_levels - exposure_shift, 0, 255)
    offsets = reference.paper_levels[matches] - paper_levels
    if (np.count_nonzero(np.linalg.norm(delta, axis=1) > .75) < 6
            and np.count_nonzero(np.abs(offsets) >= 12) < 6):
        return None

    # Correct global registration drift before estimating small local deformations.
    matrix, inliers = cv2.findHomography(observed, original, cv2.RANSAC, 1.3,
                                        maxIters=200, confidence=.99)
    board = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    pose = None if matrix is None else _pose(board, matrix)
    if (pose is None or inliers is None or inliers.sum() < max(10, .5 * len(observed))
            or np.linalg.norm(pose[0] - board, axis=1).max() > 1.5 * max_shift):
        matrix = np.eye(3)
        matrix[:2, 2] = np.median(delta, axis=0)

    grid_h, grid_w = 12, 16
    gx, gy = np.meshgrid(np.linspace(0, width - 1, grid_w, dtype=np.float32),
                         np.linspace(0, height - 1, grid_h, dtype=np.float32))
    nodes = np.stack((gx, gy), axis=-1).reshape(-1, 2)
    displacement = cv2.perspectiveTransform(nodes[None], matrix)[0] - nodes
    squared_distance = ((nodes[:, None, 0] - observed[None, :, 0]) ** 2
                        + (nodes[:, None, 1] - observed[None, :, 1]) ** 2)
    nearest = np.argpartition(squared_distance, 7, axis=1)[:, :8]
    has_support = np.count_nonzero(
        np.take_along_axis(squared_distance, nearest, axis=1) < 55 ** 2, axis=1) >= 6
    nearby = delta[nearest]
    local = np.median(nearby, axis=1)
    spread = np.median(np.linalg.norm(nearby - local[:, None], axis=2), axis=1)
    # Use local correction where multiple nearby tracks agree. Occluded regions
    # without reliable print fall back to the bounded global correction.
    use = (has_support & (spread < 5.5)
           & (np.linalg.norm(local - displacement, axis=1) < max_shift))
    displacement[use] = local[use]
    lengths = np.linalg.norm(displacement, axis=1, keepdims=True)
    displacement *= max_shift / np.maximum(lengths, max_shift)
    nearby_offsets = offsets[nearest]
    light = np.median(nearby_offsets, axis=1)
    light_spread = np.median(np.abs(nearby_offsets - light[:, None]), axis=1)
    light[~has_support | (light_spread > 14) | (np.abs(light) > 85)] = 0
    if np.linalg.norm(displacement, axis=1).max() < .5 and np.abs(light).max() < 12:
        return None

    field = np.column_stack((displacement, light)).reshape(grid_h, grid_w, 3)
    xx, yy = np.meshgrid(np.arange(width, dtype=np.float32),
                         np.arange(height, dtype=np.float32))
    field = cv2.remap(field, xx * ((grid_w - 1) / (width - 1)),
                      yy * ((grid_h - 1) / (height - 1)), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    dx, dy, light = cv2.split(field)
    return xx + dx, yy + dy, light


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
        points = cv2.goodFeaturesToTrack(y, maxCorners=220, qualityLevel=.015,
                                         minDistance=5, blockSize=5)
        paper_levels = None
        if points is not None:
            x, y_indices = np.rint(points.reshape(-1, 2)).astype(np.int32).T
            paper_levels = cv2.dilate(y, _PAPER)[y_indices, x].astype(np.float32)
        self._reference = _BoardReference(y, _print_texture(y), cv2.erode(reference, None),
                                          cv2.dilate(reference, None), edges, radius,
                                          points, paper_levels)
        return True

    def _foreground(self, view: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        reference = self._reference
        ref_y, low, high, edges, radius = (reference.luminance, reference.low,
                                           reference.high, reference.edges, reference.radius)
        current = cv2.cvtColor(view, cv2.COLOR_BGR2YCrCb)
        y = cv2.extractChannel(current, 0)
        # Reject implausible exposure offsets instead of explaining away a large object.
        delta = cv2.subtract(y, ref_y, dtype=cv2.CV_16S)
        shift = int(np.median(delta[valid != 0]))
        if abs(shift) > 40:
            shift = 0
        if shift:
            cv2.subtract(current, (shift, 0, 0), dst=current)
        # Use the camera luminance to identify highlights before shifting the
        # exposure for the residual comparison.
        alignment = _reference_alignment(reference, y, valid, shift)
        if alignment is not None:
            map_x, map_y, light = alignment
            luminance = cv2.extractChannel(current, 0)
            corrected = cv2.add(luminance.astype(np.float32), light, dtype=cv2.CV_8U)
            cv2.insertChannel(corrected, current, 0)
            low = cv2.remap(low, map_x, map_y, cv2.INTER_LINEAR)
            high = cv2.remap(high, map_x, map_y, cv2.INTER_LINEAR)
            edges = cv2.remap(edges, map_x, map_y, cv2.INTER_NEAREST)
            supported = ((map_x >= 0) & (map_x <= view.shape[1] - 1)
                         & (map_y >= 0) & (map_y <= view.shape[0] - 1))
            valid = cv2.bitwise_and(valid, supported.astype(np.uint8) * 255)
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
        mask = cv2.bitwise_and(cv2.dilate(closed, _CROSS), valid)
        if cv2.countNonZero(mask) == 0:
            return mask, valid

        # A small edge mismatch can look like coverage. Preserve small objects
        # when their color changes or they add darkness away from printed ink.
        chroma_change = cv2.inRange(residual, (0, 0, 0), (255, c, c)) == 0
        dark = cv2.subtract(cv2.extractChannel(low, 0), cv2.extractChannel(current, 0))
        near_ink = cv2.dilate(edges, _LOCAL) != 0
        strong = chroma_change | ((dark > self.config.luminance_threshold) & ~near_ink)
        return _remove_mask_fragments(mask, strong, radius), valid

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
        mask, valid = self._foreground(view, valid)
        visible = cv2.countNonZero(valid)
        if visible < 0.25 * valid.size:
            return OcclusionResult("insufficient_view")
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
