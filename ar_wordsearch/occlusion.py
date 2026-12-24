"""Cell visibility from a single rectified camera image, before recognition."""
from __future__ import annotations

import cv2
import numpy as np


# Use a constant pitch so that component lengths are measured in cells.
_PITCH = 32


def detect_occluded_cells(board: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Return a read-only boolean grid in the supplied board orientation.

    Estimate paper color and local contrast from this exposure. Colored regions,
    dark shapes spanning letters and filled/blank interiors are separate cues.
    """
    if (not isinstance(board, np.ndarray) or board.dtype != np.uint8
            or board.ndim not in (2, 3) or (board.ndim == 3 and board.shape[2] != 3)
            or rows <= 0 or cols <= 0 or not board.size):
        raise ValueError("expected a nonempty uint8 board and positive grid dimensions")
    p = _PITCH
    view = cv2.resize(board, (cols * p, rows * p), interpolation=cv2.INTER_AREA)
    if view.ndim == 3:
        gray, cr, cb = cv2.split(cv2.cvtColor(view, cv2.COLOR_BGR2YCrCb))
        # Sample across the sheet, including shadowed paper. Using only
        # highlights biases the estimate toward the strongest light source.
        sample = gray[::4, ::4]
        paper_pixels = sample >= np.percentile(sample, 20)
        color = np.zeros_like(gray)
        for channel in (cr, cb):
            paper = int(np.median(channel[::4, ::4][paper_pixels]))
            color = cv2.add(color, cv2.absdiff(channel, paper))
        colored = cv2.morphologyEx((color >= 23).astype(np.uint8),
                                    cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    else:
        gray = view
        colored = np.zeros_like(gray)

    # A local threshold preserves letters under gradients and avoids labeling
    # a uniformly darker sheet as foreground.
    ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 10)
    # Ignore the printed border and fingers gripping the outside of the frame.
    for mask in (ink, colored):
        mask[:4] = mask[-4:] = 0
        mask[:, :4] = mask[:, -4:] = 0
    def coverage(mask, inset=0):
        cells = mask.reshape(rows, p, cols, p)
        return cells[:, inset:p-inset, :, inset:p-inset].mean(axis=(1, 3))

    # Motion blur can join consecutive letters with a faint streak. Require
    # more contrast for a solid object or pen stroke than for individual glyphs.
    marks = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 31, 20)
    filled = coverage(marks, 3) > .46
    # A bowed printed frame can run along several outer cells. Separate it
    # before labeling, so a pen touching the frame cannot join a whole row.
    inset = p // 3
    marks[:inset] = marks[-inset:] = 0
    marks[:, :inset] = marks[:, -inset:] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(marks, connectivity=8)
    long_mark = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= p
    long_mark[0] = False

    # A short pen can cross a cell junction without spanning a full cell.
    # Require ink on both sides of both gutters, away from normal letters.
    junctions = np.zeros_like(ink)
    junctions[p::p, p::p] = 1
    junctions = cv2.dilate(junctions, np.ones((3, 3), np.uint8))
    junctions = cv2.erode(ink, np.ones((3, 3), np.uint8)) & junctions
    junctions = cv2.dilate(junctions, np.ones((9, 9), np.uint8)) & ink
    missing = coverage(ink, 3) < .009
    covered = ((coverage(colored) >= .025) | (coverage(long_mark[labels] | junctions) >= .02)
               | filled | missing)
    covered.setflags(write=False)
    return covered
