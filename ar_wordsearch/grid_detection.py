"""T2.1: propose convex quadrilaterals and rank by internal letter layout.

Input: small uint8 grayscale frame from T1. Output: full-frame corner
coordinates when a grid is plausible, otherwise None. No recognition/ML.
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class GridCandidate:
    corners: np.ndarray  # clockwise, in downscaled coordinates
    score: float
    occupancy: float
    alignment: float


def order_corners(points: np.ndarray) -> np.ndarray:
    """Cyclic order with a deterministic screen-relative starting corner.

    This is not semantic reading orientation; T3 resolves the four rotations.
    """
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    # Top-left-like start; lexsort breaks ties by x, then y.
    start = np.lexsort((ordered[:, 1], ordered[:, 0], ordered.sum(axis=1)))[0]
    return np.roll(ordered, -int(start), axis=0)


def candidate_quads(gray: np.ndarray) -> list[np.ndarray]:
    """Find closed convex four-sided contours, including nested frames."""
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    masks = [
        cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1],
        cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV, 31, 9),
    ]
    h, w = gray.shape
    quads = []
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 0.015 * h * w <= area <= 0.95 * h * w:
                continue
            polygon = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
            if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                continue
            q = order_corners(polygon)
            edges = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
            if edges.min() < 45 or edges.max() / edges.min() > 5:
                continue
            # Exclude clipped contours at the image boundary.
            if (q[:, 0].min() <= 1 or q[:, 1].min() <= 1 or
                q[:, 0].max() >= w - 2 or q[:, 1].max() >= h - 2):
                continue
            if any(min(np.mean(np.linalg.norm(q - np.roll(old, k, axis=0), axis=1))
                       for k in range(4)) < 2.5 for old in quads):
                continue
            quads.append(q)
    return quads


def layout_score(gray: np.ndarray, corners: np.ndarray) -> tuple[float, float, float]:
    """Provisional square warp ONLY for candidate validation.

    Find ink components, test plausible 8..16 regular rows and columns.
    A good hypothesis has one component near the center of most cells.
    This is not the final grid-size estimator or the final full-res warp.
    """
    size = 320
    target = np.float32([[0, 0], [size-1, 0], [size-1, size-1], [0, size-1]])
    matrix = cv2.getPerspectiveTransform(corners, target)
    flat = cv2.warpPerspective(gray, matrix, (size, size))
    ink = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 9)
    # Remove outer border; its long strokes are not letters.
    margin = 10
    ink[:margin] = ink[-margin:] = 0
    ink[:, :margin] = ink[:, -margin:] = 0
    _, _, stats, centers = cv2.connectedComponentsWithStats(ink, connectivity=8)
    x, y, w, h, area = stats[1:].T
    good = ((w >= 2) & (w <= 40) & (h >= 6) & (h <= 36) &
            (area >= 12) & (area <= 650))
    pts = centers[1:][good] / size
    if not 42 <= len(pts) <= 360:
        return 0., 0., 0.
    best = (0., 0., 0.)
    # Alignment to a normalized lattice; occupancy penalizes text paragraphs
    # and frames containing titles/extra material rather than a full grid.
    for rows in range(8, 17):
        ys = pts[:, 1] * rows
        for cols in range(8, 17):
            xs = pts[:, 0] * cols
            aligned = ((np.abs(xs - np.floor(xs) - .5) <= .28) &
                       (np.abs(ys - np.floor(ys) - .5) <= .28))
            cell_ids = np.floor(ys[aligned]).astype(int) * cols + np.floor(xs[aligned]).astype(int)
            occupied = len(np.unique(cell_ids)) / (rows * cols)
            alignment = float(aligned.mean())
            # Missing or multiple components are penalized by count agreement.
            count_fit = min(len(pts), rows*cols) / max(len(pts), rows*cols)
            score = .55 * occupied + .35 * alignment + .10 * count_fit
            if occupied >= .66 and alignment >= .72 and score > best[0]:
                best = (float(score), float(occupied), alignment)
    return best


def rank_candidates(gray: np.ndarray) -> list[GridCandidate]:
    """Return all proposals ranked by internal grid regularity, not area."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError('Expected uint8 grayscale frame')
    ranked = [GridCandidate(q, *layout_score(gray, q)) for q in candidate_quads(gray)]
    return sorted(ranked, key=lambda item: item.score, reverse=True)


def detect_grid(downscaled: np.ndarray, full_shape: tuple[int, ...],
                min_score: float = .78, *, tracked: np.ndarray | None = None,
                tolerance: float = 0.) -> np.ndarray | None:
    """Return full-frame corners, retaining LK order for an in-range match.

    With no match keep the normal score winner for independent detection.
    """
    candidates = rank_candidates(downscaled)
    if not candidates or candidates[0].score < min_score:
        return None
    h, w = full_shape[:2]
    small_h, small_w = downscaled.shape
    scale = np.float32([w / small_w, h / small_h])
    best = candidates[0].corners * scale
    if tracked is None:
        return best

    # A border can yield nested contours. Compare only plausible grid layouts
    # against this frame's LK prediction, preserving winding and corner identity.
    distance = np.inf
    for candidate in candidates:
        if candidate.score < min_score:
            break
        corners = candidate.corners * scale
        for start in range(4):
            ordered = np.roll(corners, -start, axis=0)
            error = np.linalg.norm(ordered - tracked, axis=1).max()
            if error <= tolerance and error < distance:
                best, distance = ordered, error
    return best
