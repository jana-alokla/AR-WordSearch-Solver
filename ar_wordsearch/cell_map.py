"""T2.4: cell geometry and 8-connected adjacency, without letter recognition."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .grid_size import GridSizeResult
from .perspective import transform_points

DIRECTIONS = ((-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1))


@dataclass(frozen=True)
class Cell:
    row: int
    col: int
    bounds: tuple[int, int, int, int]  # x0,y0,x1,y1; exclusive end for slicing
    center_grid: tuple[float, float]  # x,y in FINAL warped grid
    center_frame: tuple[float, float]  # x,y in full original frame
    neighbors: tuple[tuple[int, int], ...]  # (row,col), no wrapping


@dataclass
class CellMap:
    rows: int
    cols: int
    cell_size: int
    cells: dict[tuple[int, int], Cell]
    warped_grid: np.ndarray  # clean image, no overlay
    homography: np.ndarray
    inverse_homography: np.ndarray

    def crop(self, row: int, col: int) -> np.ndarray:
        """Return a clean copy of one cell for the T3 reader."""
        x0,y0,x1,y1 = self.cells[row,col].bounds
        return self.warped_grid[y0:y1,x0:x1].copy()

    def neighbor_map(self) -> dict[tuple[int,int], tuple[tuple[int,int], ...]]:
        return {key: cell.neighbors for key,cell in self.cells.items()}


def build_cell_map(grid: GridSizeResult) -> CellMap:
    """Use FINAL square-cell warp and H inverse, never provisional coordinates."""
    rows,cols,s = grid.rows,grid.cols,grid.cell_size
    if rows <= 0 or cols <= 0 or s <= 0 or grid.warped_grid.shape[:2] != (rows*s,cols*s):
        raise ValueError('Grid dimensions do not match square-cell warp')
    if grid.inverse_homography.shape != (3,3) or grid.homography.shape != (3,3) or not np.isfinite(grid.inverse_homography).all() or not np.isfinite(grid.homography).all():
        raise ValueError('Invalid homography')
    keys = [(r,c) for r in range(rows) for c in range(cols)]
    # Pixel centers range from 0 to s-1, not 0 to s.
    centers = np.array([(c*s+(s-1)/2,r*s+(s-1)/2) for r,c in keys], dtype=np.float64)
    back = transform_points(centers,grid.inverse_homography)
    if not np.isfinite(back).all():
        raise ValueError('Invalid projected centers')
    cells = {}
    for (r,c),p,q in zip(keys,centers,back):
        neighbors = tuple((r+dr,c+dc) for dr,dc in DIRECTIONS if 0<=r+dr<rows and 0<=c+dc<cols)
        cells[r,c] = Cell(r,c,(c*s,r*s,(c+1)*s,(r+1)*s),tuple(map(float,p)),tuple(map(float,q)),neighbors)
    return CellMap(rows,cols,s,cells,grid.warped_grid,grid.homography,grid.inverse_homography)
