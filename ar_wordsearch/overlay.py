"""T5.1: render trusted word paths in orientation-corrected board pixels."""
from __future__ import annotations

from colorsys import hsv_to_rgb
from dataclasses import dataclass
from numbers import Real
from zlib import crc32

import cv2
import numpy as np

from .live_solver import LiveFrameResult
from .orientation import ANGLES
from .result_cache import CanonicalWordPath
from .tolerant_search import SearchResult
from .word_search import DIRECTIONS


@dataclass(frozen=True)
class OverlayConfig:
    """Per-path opacity and stroke diameter as a fraction of cell size."""

    opacity: float = 0.38
    relative_thickness: float = 0.55

    def __post_init__(self) -> None:
        for name in ("opacity", "relative_thickness"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a number in [0, 1]")
        if self.relative_thickness == 0:
            raise ValueError("relative_thickness must be positive")


def _integer_pair(value: object) -> bool:
    return (isinstance(value, tuple) and len(value) == 2
            and type(value[0]) is int and type(value[1]) is int)


def _valid_path(path: CanonicalWordPath, rows: int, cols: int) -> bool:
    if (not isinstance(path, CanonicalWordPath)
            or not isinstance(path.status, str) or path.status not in ("exact", "uncertain")
            or not isinstance(path.word, str) or not path.word.isascii()
            or not path.word.isalpha() or not path.word.isupper()
            or not isinstance(path.cells, tuple) or len(path.cells) != len(path.word)
            or not _integer_pair(path.start) or not _integer_pair(path.direction)):
        return False
    directions = DIRECTIONS if len(path.cells) > 1 else ((0, 0),)
    if path.direction not in directions:
        return False
    row, col = path.start
    dr, dc = path.direction
    for cell in path.cells:
        if (not _integer_pair(cell) or cell != (row, col)
                or not (0 <= row < rows and 0 <= col < cols)):
            return False
        row += dr
        col += dc
    return True


def _validated_geometry(result: LiveFrameResult) -> tuple[int, int, int] | None:
    """Reject inconsistent snapshots before looking up or allocating a raster."""
    if (not isinstance(result, LiveFrameResult)
            or result.tracking_valid is not True or result.results_trusted is not True
            or result.orientation_resolved is not True
            or type(result.orientation_angle) is not int or result.orientation_angle not in ANGLES
            or result.replacement_suspected is not False
            or result.replacement_confirmed is not False):
        return None
    rows, cols, size = result.canonical_rows, result.canonical_cols, result.canonical_cell_size_px
    if any(type(n) is not int or n <= 0 for n in (rows, cols, size)):
        return None
    # T2 supports up to 16 cells at 256 px per axis. Bound malformed allocations.
    if max(rows, cols) * size > 4096:
        return None
    for actual, expected in ((result.canonical_board_width_px, cols * size),
                             (result.canonical_board_height_px, rows * size)):
        if actual is not None and (type(actual) is not int or actual != expected):
            return None
    if any(type(n) is not int or n < 0 for n in (result.puzzle_generation, result.result_revision)):
        return None
    paths = result.canonical_paths
    if not isinstance(paths, tuple) or not paths:
        return None
    if not isinstance(result.search_results, tuple):
        return None
    statuses = {}
    for item in result.search_results:
        if (not isinstance(item, SearchResult) or not isinstance(item.word, str)
                or not isinstance(item.status, str) or item.word in statuses):
            return None
        statuses[item.word] = item.status
    for path in paths:
        if not _valid_path(path, rows, cols):
            return None
        if statuses and statuses.get(path.word) != path.status:
            return None
    return rows, cols, size


def word_bgr(word: str) -> tuple[int, int, int]:
    """Return the deterministic stroke color for a normalized word."""
    # Python's built-in string hash varies between processes.
    code = crc32(word.encode("ascii"))
    hue = (code >> 16) / 65536
    value = 0.8 + 0.2 * (code & 0xffff) / 65536
    return tuple(round(255 * v) for v in reversed(hsv_to_rgb(hue, 0.88, value)))


def _draw_path(overlay: np.ndarray, path: CanonicalWordPath, size: int,
               config: OverlayConfig, blocked: np.ndarray | None = None) -> None:
    """Rasterize one coverage mask, then apply premultiplied source-over."""
    thickness = max(1, round(size * config.relative_thickness))
    alpha = round(255 * config.opacity)
    # Twice the pixel center keeps half pixels exact with OpenCV shift=1.
    centers = [((2 * col + 1) * size - 1, (2 * row + 1) * size - 1)
               for row, col in path.cells]
    xs, ys = zip(*centers)
    pad = thickness // 2 + 3
    x0, y0 = max(0, min(xs) // 2 - pad), max(0, min(ys) // 2 - pad)
    region = overlay[y0:max(ys) // 2 + pad + 1, x0:max(xs) // 2 + pad + 1]
    mask = np.zeros(region.shape[:2], np.uint8)
    points = [(x - 2 * x0, y - 2 * y0) for x, y in centers]
    if path.status == "uncertain" or len(points) == 1:
        for point in points:
            cv2.circle(mask, point, thickness, alpha, -1, cv2.LINE_AA, shift=1)
    else:
        # Validated paths are straight. A single stroke avoids seams at joins.
        cv2.line(mask, points[0], points[-1], alpha, thickness, cv2.LINE_AA, shift=1)

    if blocked is not None:
        # Clip coverage at cell boundaries before painting any BGRA channels.
        mask[blocked[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]]] = 0
    coverage = cv2.merge([mask] * 4)
    source = cv2.multiply(coverage, (*word_bgr(path.word), 255), scale=1 / 255)
    cv2.multiply(region, 255 - coverage, dst=region, scale=1 / 255)
    cv2.add(source, region, dst=region)


class CanonicalOverlayRenderer:
    """Draw the current visibility grid, caching only unmasked static requests."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Discard the cached canonical overlay."""
        self._key = self._overlay = None

    def render(self, result: LiveFrameResult,
               config: OverlayConfig = OverlayConfig(), *, protect: bool = True) -> np.ndarray | None:
        """Return a shared uint8 overlay, or clear it and return None if unusable."""
        geometry = _validated_geometry(result)
        if geometry is None:
            self.reset()
            return None
        if not isinstance(config, OverlayConfig):
            raise TypeError("config must be an OverlayConfig")
        cells = result.occluded_cells if protect else None
        rows, cols, size = geometry
        blocked = None
        if cells is not None:
            if (not isinstance(cells, np.ndarray) or cells.dtype != np.bool_
                    or cells.shape != (rows, cols)):
                raise ValueError("expected a boolean occlusion grid matching the board")
            if cells.any():
                blocked = cells.repeat(size, axis=0).repeat(size, axis=1)
        key = (result.puzzle_generation, result.result_revision, geometry,
               result.orientation_angle, result.canonical_paths, config)
        if cells is None and key == self._key:
            return self._overlay

        # Each protected frame starts transparent, even with an unchanged solution.
        overlay = np.zeros((rows * size, cols * size, 4), np.uint8)
        for path in result.canonical_paths:
            _draw_path(overlay, path, size, config, blocked)
        overlay.setflags(write=False)
        if cells is None:
            self._key, self._overlay = key, overlay
        return overlay
