"""T2.3: infer grid dimensions from ink projections and rewarp square cells.

No recognition or learned models. Counts are inferred independently on both axes.
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from .perspective import WarpResult


@dataclass
class AxisEstimate:
    count: int
    score: float
    margin: float
    profile: np.ndarray
    scores: dict[int, float]


@dataclass
class GridSizeResult:
    rows: int
    cols: int
    cell_size: int
    row_estimate: AxisEstimate
    col_estimate: AxisEstimate
    ink_mask: np.ndarray  # normalized analysis image, not the OCR input
    occupancy: float
    warped_grid: np.ndarray  # final full-frame warp, no drawn lines
    homography: np.ndarray  # original frame -> final grid
    inverse_homography: np.ndarray


def make_ink_mask(warped: np.ndarray, analysis_size: int = 480) -> np.ndarray:
    """Normalize resolution for counting only; remove long frame/grid lines."""
    if warped is None or warped.dtype != np.uint8 or warped.ndim not in (2, 3):
        raise ValueError('Expected uint8 gray or BGR grid')
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    gray = cv2.resize(gray, (analysis_size, analysis_size), interpolation=(
        cv2.INTER_AREA if min(gray.shape) >= analysis_size else cv2.INTER_LINEAR))
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 9)
    length = max(3, analysis_size // 3)
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8))
    ink[(horizontal | vertical) != 0] = 0
    margin = max(1, round(analysis_size * .008))
    ink[:margin] = ink[-margin:] = 0
    ink[:, :margin] = ink[:, -margin:] = 0
    return (ink > 0).astype(np.uint8)


def estimate_axis(profile: np.ndarray, min_count: int = 8, max_count: int = 16) -> AxisEstimate | None:
    """Score repeated ink at cell centers via a normalized cosine projection.

    At centers cos(2*pi*n*t)=-1, at boundaries it is +1. A good n has
    concentrated ink at centers and little ink at boundaries. No peak count
    or known puzzle size is assumed. Require a clear winning hypothesis.
    """
    p = np.asarray(profile, dtype=np.float64)
    if p.ndim != 1 or len(p) < 2 * max_count or p.sum() <= 0:
        return None
    t = (np.arange(len(p)) + .5) / len(p)
    scores = {n: float(-np.dot(p, np.cos(2*np.pi*n*t)) / p.sum())
              for n in range(min_count, max_count+1)}
    ranked = sorted(scores, key=scores.get, reverse=True)
    n = ranked[0]
    margin = scores[n] - scores[ranked[1]] if len(ranked) > 1 else scores[n]
    if scores[n] < .15 or margin < .06:
        return None
    return AxisEstimate(n, scores[n], margin, p, scores)


def cell_occupancy(ink: np.ndarray, rows: int, cols: int) -> float:
    """Verify central ink exists in most hypothesized cells (not recognition)."""
    h, w = ink.shape
    y = np.arange(rows)[:, None]
    x = np.arange(cols)
    y0, y1 = (np.rint((y + offset)*h/rows).astype(int) for offset in (.15, .85))
    x0, x1 = (np.rint((x + offset)*w/cols).astype(int) for offset in (.15, .85))
    sums = cv2.integral(ink)
    count = sums[y1, x1] - sums[y0, x1] - sums[y1, x0] + sums[y0, x0]
    area = (y1 - y0) * (x1 - x0)
    density = count / np.maximum(area, 1)
    return float(np.mean((density >= .025) & (density <= .85)))


def infer_grid_size(warped: np.ndarray) -> tuple[AxisEstimate, AxisEstimate, np.ndarray, float] | None:
    """Return row/column estimates, analysis mask and occupancy, or None."""
    ink = make_ink_mask(warped)
    if not .015 <= ink.mean() <= .55:
        return None
    cols = estimate_axis(ink.sum(axis=0))
    rows = estimate_axis(ink.sum(axis=1))
    if rows is None or cols is None:
        return None
    occupancy = cell_occupancy(ink, rows.count, cols.count)
    if occupancy < .75:
        return None
    return rows, cols, ink, occupancy


def rectify_square_cells(frame: np.ndarray, provisional: WarpResult,
                         cell_size: int | None = None) -> GridSizeResult | None:
    """Rewarp the original frame ONCE at final dimensions; retain final H/H_inv."""
    est = infer_grid_size(provisional.warped_grid)
    if est is None:
        return None
    row, col, ink, occupancy = est
    rows, cols = row.count, col.count
    h, w = provisional.warped_grid.shape[:2]
    if cell_size is None:
        cell_size = int(np.clip(round(max(w/cols, h/rows)), 16, 128))
    if not 8 <= cell_size <= 256:
        raise ValueError('cell_size must be 8..256 pixels')
    width, height = cols*cell_size, rows*cell_size
    dst = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    H = cv2.getPerspectiveTransform(provisional.refined_corners.astype(np.float32), dst)
    inverse = np.linalg.inv(H)
    final = cv2.warpPerspective(frame, H, (width, height), flags=cv2.INTER_LINEAR)
    return GridSizeResult(rows, cols, cell_size, row, col, ink, occupancy, final, H, inverse)
