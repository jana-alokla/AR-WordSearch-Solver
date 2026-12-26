"""T5.2: project a premultiplied canonical overlay onto the current BGR frame."""
from __future__ import annotations

import cv2
import numpy as np

from .live_solver import LiveFrameResult
from .orientation import ANGLES


def _validate_image(image: np.ndarray, channels: int, name: str) -> None:
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != channels or not image.size):
        raise ValueError(f"{name} must be a nonempty uint8 image with {channels} channels")


def _current_mapping(result: LiveFrameResult, frame: np.ndarray,
                     overlay: np.ndarray) -> np.ndarray | None:
    """Return a scale-normalized board-to-frame map only for compatible inputs."""
    if (not isinstance(result, LiveFrameResult) or result.tracking_valid is not True
            or result.results_trusted is not True or result.orientation_resolved is not True
            or type(result.orientation_angle) is not int or result.orientation_angle not in ANGLES
            or result.replacement_suspected is not False
            or result.replacement_confirmed is not False):
        return None

    rows, cols, size = result.canonical_rows, result.canonical_cols, result.canonical_cell_size_px
    width, height = result.canonical_board_width_px, result.canonical_board_height_px
    dimensions = (rows, cols, size, width, height, result.image_width, result.image_height)
    if any(type(n) is not int or n <= 0 for n in dimensions):
        return None
    if (frame.shape[:2] != (result.image_height, result.image_width)
            or overlay.shape[:2] != (height, width)
            or (width, height) != (cols * size, rows * size)):
        return None

    matrix = result.board_to_frame_homography
    if (not isinstance(matrix, np.ndarray) or matrix.shape != (3, 3)
            or matrix.dtype.kind not in "iuf" or not np.isfinite(matrix).all()):
        return None
    matrix = matrix.astype(np.float64)
    scale = np.abs(matrix).max()
    if scale == 0:
        return None
    matrix /= scale
    if np.linalg.matrix_rank(matrix) < 3:
        return None

    # The affine denominator reaches its extrema at board pixel-center corners.
    # Either sign is valid, but zero anywhere in the rectangle is unsafe.
    a, b, c = matrix[2]
    dx, dy = a * (width - 1), b * (height - 1)
    corners = (c, c + dx, c + dy, c + dx + dy)
    if min(corners) <= 1e-10 and max(corners) >= -1e-10:
        return None
    return matrix


def _validate_premultiplication(overlay: np.ndarray) -> None:
    blue, green, red, alpha = cv2.split(overlay)
    maximum = cv2.max(cv2.max(blue, green), red)
    if cv2.countNonZero(cv2.compare(maximum, alpha, cv2.CMP_GT)):
        raise ValueError("overlay must use premultiplied BGRA")


def _composite(output: np.ndarray, warped: np.ndarray) -> None:
    """Blend only the bounding rectangle of nonzero alpha into a private copy."""
    alpha = cv2.extractChannel(warped, 3)
    x, y, w, h = cv2.boundingRect(alpha)
    if not w or not h:
        return
    region = output[y:y + h, x:x + w]
    color = cv2.cvtColor(warped[y:y + h, x:x + w], cv2.COLOR_BGRA2BGR)
    remaining = 255 - alpha[y:y + h, x:x + w]
    # The premultiplied term is integral, so rounding the scaled background
    # before adding it is equivalent to rounding the sum. cv2.add saturates.
    cv2.multiply(region, cv2.merge([remaining] * 3), dst=region, scale=1 / 255)
    cv2.add(region, color, dst=region)


def _projection_region(shape, matrix, width, height):
    """Bound the destination work, including a one-source-pixel interpolation halo."""
    h, w = shape[:2]
    corners = np.float64([[-1, -1], [w, -1], [w, h], [-1, h]])
    projected = corners @ matrix[:, :2].T + matrix[:, 2]
    z = projected[:, 2:]
    if not ((z > 1e-10).all() or (z < -1e-10).all()):
        return 0, 0, width, height, matrix
    xy = np.clip(projected[:, :2] / z, 0, [width, height])
    x, y = np.floor(xy.min(axis=0)).astype(int)
    right, bottom = np.ceil(xy.max(axis=0)).astype(int)
    local = matrix.copy()
    local[0] -= x * local[2]
    local[1] -= y * local[2]
    return x, y, right, bottom, local


def project_occluded_cells(raw: LiveFrameResult) -> np.ndarray | None:
    """Project the current foreground with the measured pose, independent of smoothing."""
    if not raw.results_trusted or not raw.tracking_valid or raw.board_to_frame_homography is None:
        return None
    board = raw.display_mask()
    if board is None:
        return None
    x, y, end_x, end_y, local = _projection_region(
        board.shape, raw.board_to_frame_homography, raw.image_width, raw.image_height)
    projected = np.zeros((raw.image_height, raw.image_width), np.uint8)
    if end_x > x and end_y > y:
        cv2.warpPerspective(board.view(np.uint8), local, (end_x-x, end_y-y),
                            dst=projected[y:end_y, x:end_x], flags=cv2.INTER_NEAREST)
    return projected.view(bool)


def project_and_composite(frame: np.ndarray, overlay: np.ndarray | None,
                          result: LiveFrameResult, *, mirror: bool = False,
                          blocked_pixels: np.ndarray | None = None) -> np.ndarray:
    """Return a fresh BGR frame, optionally mirrored after compositing.

    Missing overlays and unusable results yield the clean frame. Malformed
    images raise ValueError. Use the T5.1 overlay rendered for this result.
    """
    _validate_image(frame, 3, "frame")
    if type(mirror) is not bool:
        raise TypeError("mirror must be a bool")
    matrix = None
    if overlay is not None:
        _validate_image(overlay, 4, "overlay")
        matrix = _current_mapping(result, frame, overlay)
    if matrix is None:
        return cv2.flip(frame, 1) if mirror else frame.copy()

    _validate_premultiplication(overlay)
    if overlay[0, 0, 3] and matrix[2, :2].any():
        # OpenCV samples (0, 0) when the inverse denominator is exactly zero.
        # Give that sample a transparent origin while preserving the mapping.
        overlay = cv2.copyMakeBorder(overlay, 1, 0, 1, 0, cv2.BORDER_CONSTANT)
        matrix[:, 2] -= matrix[:, 0] + matrix[:, 1]
    height, width = frame.shape[:2]
    if blocked_pixels is not None and (
            blocked_pixels.shape != frame.shape[:2] or blocked_pixels.dtype != np.bool_):
        raise ValueError("expected a frame-sized boolean pixel mask")
    x, y, end_x, end_y, matrix = _projection_region(overlay.shape, matrix, width, height)
    if end_x <= x or end_y <= y:
        return cv2.flip(frame, 1) if mirror else frame.copy()
    warped = cv2.warpPerspective(
        overlay, matrix, (end_x-x, end_y-y), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )
    if blocked_pixels is not None:
        # Keep smoothing and bilinear interpolation from spilling onto a covered cell.
        warped[blocked_pixels[y:end_y, x:end_x]] = 0
    output = frame.copy()
    _composite(output[y:end_y, x:end_x], warped)
    if mirror:
        cv2.flip(output, 1, dst=output)
    return output
