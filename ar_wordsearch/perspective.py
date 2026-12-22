"""T2.2: refine full-resolution corners and rectify the grid (classical CV)."""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from .grid_detection import order_corners


@dataclass
class WarpResult:
    ordered_corners: np.ndarray  # full-frame (x, y), clockwise
    refined_corners: np.ndarray  # same indexing; no semantic orientation yet
    refined_mask: np.ndarray     # which corner estimates changed
    warped_grid: np.ndarray      # original image channels, no drawn overlays
    homography: np.ndarray       # full frame -> provisional rectified grid
    inverse_homography: np.ndarray  # rectified grid -> full frame


def _valid_quad(q: np.ndarray) -> bool:
    q = np.asarray(q, dtype=np.float32)
    return (q.shape == (4, 2) and bool(np.isfinite(q).all())
            and cv2.isContourConvex(q) and cv2.contourArea(q) > 16
            and bool((np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1) > 4).all()))


def refine_corners_subpixel(gray: np.ndarray, ordered: np.ndarray,
                            window: int = 5) -> np.ndarray:
    """Refine each coarse corner on the original grayscale image.

    Keep coarse points if near the image boundary, if refinement moves too
    far, or if the resulting quadrilateral is invalid. The window is a
    half-size in pixels; tune it for the scale of the printed frame.
    """
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError('Expected uint8 grayscale image')
    if window < 1:
        raise ValueError('window must be positive')
    q = np.asarray(ordered, dtype=np.float32).reshape(4, 2).copy()
    if not _valid_quad(q):
        raise ValueError('Expected ordered convex quadrilateral')
    h, w = gray.shape
    out = q.copy()
    margin = window + 2
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, .01)
    for i, (x, y) in enumerate(q):
        if not (margin <= x < w-margin and margin <= y < h-margin):
            continue
        point = q[i].reshape(1, 1, 2).copy()
        cv2.cornerSubPix(gray, point, (window, window), (-1, -1), criteria)
        p = point.reshape(2)
        if (np.isfinite(p).all() and np.linalg.norm(p-q[i]) <= window
                and 0 <= p[0] < w and 0 <= p[1] < h):
            out[i] = p
    if not _valid_quad(out) or cv2.contourArea(out, oriented=True) * cv2.contourArea(q, oriented=True) <= 0:
        return q
    return out


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Map any Nx2 point array, retaining floating-point precision."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, np.asarray(matrix, dtype=np.float64)).reshape(-1, 2)


def warp_grid(frame: np.ndarray, corners: np.ndarray, *, window: int = 5,
              max_side: int = 2048, tracked: np.ndarray | None = None,
              material_change_px: float = 0.) -> WarpResult:
    """Rectify from full-frame data, preserving all four corner correspondences.

    Output aspect ratio is provisional, estimated from opposing edge lengths.
    T2.3 will determine rows/columns and perform the final square-cell warp.
    With a live prediction, supply the cyclic order selected by detect_grid.
    """
    if frame is None or frame.dtype != np.uint8 or not (frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 3)):
        raise ValueError('Expected uint8 grayscale or BGR frame')
    if max_side < 8:
        raise ValueError('max_side must be at least 8')
    # A live detector may already have aligned the start corner to the tracker.
    q = np.asarray(corners, dtype=np.float32) if tracked is not None else order_corners(corners)
    if not _valid_quad(q):
        raise ValueError('Invalid grid corners')
    h, w = frame.shape[:2]
    if ((q[:, 0] < 0) | (q[:, 0] >= w) | (q[:, 1] < 0) | (q[:, 1] >= h)).any():
        raise ValueError('Grid corners outside frame')
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    refined = refine_corners_subpixel(gray, q, window)
    if tracked is not None:
        # cornerSubPix can snap across a thick rim. Keep the measured coarse
        # corner if refinement alone would turn a small correction into a jump.
        coarse_error = np.linalg.norm(q - tracked, axis=1)
        refined_error = np.linalg.norm(refined - tracked, axis=1)
        jumped = (coarse_error <= material_change_px) & (refined_error > material_change_px)
        refined[jumped] = q[jumped]
        if not _valid_quad(refined):
            refined = q.copy()
    tl, tr, br, bl = refined
    width = max(np.linalg.norm(tr-tl), np.linalg.norm(br-bl))
    height = max(np.linalg.norm(bl-tl), np.linalg.norm(br-tr))
    scale = min(1., (max_side-1) / max(width, height))
    out_w = max(2, round(float(width)*scale)+1)
    out_h = max(2, round(float(height)*scale)+1)
    dst = np.float32([[0, 0], [out_w-1, 0], [out_w-1, out_h-1], [0, out_h-1]])
    H = cv2.getPerspectiveTransform(refined, dst)
    H_inv = np.linalg.inv(H)
    warped = cv2.warpPerspective(frame, H, (out_w, out_h), flags=cv2.INTER_LINEAR)
    changed = np.linalg.norm(refined-q, axis=1) > 1e-4
    return WarpResult(q, refined, changed, warped, H, H_inv)
