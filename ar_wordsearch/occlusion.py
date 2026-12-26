"""Cell visibility from a single rectified camera image, before recognition."""
from __future__ import annotations

import cv2
import numpy as np


# Use a constant pitch so that component lengths are measured in cells.
_PITCH = 32


def _reject_warm_shadows(gray, warmth, warm, color, colored):
    """Discard gradual color casts over readable print in this frame."""
    # Bridge printed strokes before measuring the color step across a
    # quarter cell. A smooth lighting gradient has no clear object edge.
    smooth = cv2.morphologyEx(warmth, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    smooth = cv2.blur(smooth, (7, 7))
    step = smooth - cv2.erode(smooth, np.ones((17, 17), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(warm)
    area = stats[:, cv2.CC_STAT_AREA]
    edge = np.bincount(labels[step >= 10], minlength=count)

    # A low-contrast hand can also be identified by the area of print
    # it hides. Look for dark letter strokes within roughly half a cell.
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((13, 13), np.uint8))
    bare = cv2.dilate(ink, np.ones((43, 43), np.uint8)) < 60
    blank = np.bincount(labels[bare], minlength=count)
    shadow = (edge < 2 * np.sqrt(area)) & (blank < .2 * area)
    shadow[0] = False
    rejected = shadow[labels]
    warm[rejected] = 0
    # Retain saturated objects even when they cross a shadow.
    colored[rejected & (color < 42)] = 0


def _color_mask(gray, cr, cb):
    """Keep narrow saturated objects and recover broad, shaded fingers."""
    sample = gray[::4, ::4]
    low, high = np.percentile(sample, (20, 75))

    def chroma(region):
        return tuple(int(np.median(c[::4, ::4][region])) for c in (cr, cb))

    # Include shadowed paper for pens. When a large hand dominates the
    # median, prefer the brighter, cooler part of this same frame.
    base_cr, base_cb = chroma(sample >= low)
    bright = sample >= high
    paper_cr, paper_cb = chroma(bright)
    paper_level = int(np.median(sample[bright]))
    if (base_cr - base_cb) - (paper_cr - paper_cb) >= 18:
        base_cr, base_cb = paper_cr, paper_cb
    color = cv2.add(cv2.absdiff(cr, base_cr), cv2.absdiff(cb, base_cb))
    small = np.ones((5, 5), np.uint8)
    colored = cv2.morphologyEx((color >= 23).astype(np.uint8), cv2.MORPH_OPEN, small)

    warmth = cv2.subtract(cr, cb, dtype=cv2.CV_16S) - (paper_cr - paper_cb)
    # Use local peak brightness so ink on warm, well-lit paper cannot
    # join up into a finger when small gaps are closed.
    warm = ((warmth >= 7) & (cr >= paper_cr + 2)
            & (cv2.dilate(gray, small) < paper_level - 12)).astype(np.uint8)
    warm = cv2.morphologyEx(warm, cv2.MORPH_CLOSE, small)
    warm = cv2.morphologyEx(warm, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    if warm.any():
        _reject_warm_shadows(gray, warmth, warm, color, colored)
    if not warm.any():
        return colored

    colored |= cv2.dilate(warm, np.ones((3, 3), np.uint8))
    colored = cv2.morphologyEx(colored, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    # Fill small enclosed gaps such as pale nails, leaving large openings clear.
    contours, hierarchy = cv2.findContours(colored, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for i, contour in enumerate(contours):
        if hierarchy[0, i, 3] >= 0 and cv2.contourArea(contour) < _PITCH ** 2:
            cv2.drawContours(colored, contours, i, 1, cv2.FILLED)
    return colored


def _pen_strokes(dark, labels, stats, long_mark):
    """Separate long strokes from letters touching a pen at any angle."""
    strokes = np.zeros_like(dark)
    for label in np.flatnonzero(long_mark):
        x, y, w, h = stats[label, :4]
        roi = np.s_[y:y+h, x:x+w]
        piece = (labels[roi] == label).astype(np.uint8) & dark[roi]
        points = cv2.findNonZero(piece)
        if points is None or len(points) < _PITCH:
            continue
        # Open along the fitted pen axis, keeping even narrow continuous ink.
        vx, vy = cv2.fitLine(points, cv2.DIST_L2, 0, .01, .01).ravel()[:2]
        radius = _PITCH // 2 - 2
        dx, dy = round(vx * radius), round(vy * radius)
        kernel = np.zeros((2*abs(dy)+1, 2*abs(dx)+1), np.uint8)
        cv2.line(kernel, (abs(dx)-dx, abs(dy)-dy), (abs(dx)+dx, abs(dy)+dy), 1)
        strokes[roi] |= cv2.morphologyEx(piece, cv2.MORPH_OPEN, kernel, borderValue=0)
    return strokes


def detect_occluded_cells(board: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Return just the conservative grid used for recognition."""
    return detect_occlusion(board, rows, cols)[0]


def detect_occlusion(board: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Return blocked OCR cells and a board-sized pixel mask for display.

    Both masks are read-only and use only this exposure. A clear board
    needs no pixel buffer.
    """
    if (not isinstance(board, np.ndarray) or board.dtype != np.uint8
            or board.ndim not in (2, 3) or (board.ndim == 3 and board.shape[2] != 3)
            or rows <= 0 or cols <= 0 or not board.size):
        raise ValueError("expected a nonempty uint8 board and positive grid dimensions")
    p = _PITCH
    view = cv2.resize(board, (cols * p, rows * p), interpolation=cv2.INTER_AREA)
    if view.ndim == 3:
        gray, cr, cb = cv2.split(cv2.cvtColor(view, cv2.COLOR_BGR2YCrCb))
        colored = _color_mask(gray, cr, cb)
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
        if not inset:
            return cv2.resize(mask.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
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
    dark = long_mark[labels] | junctions
    if dark.any():
        # Blurred print can bridge two cells but lacks the dark core of a pen.
        local_light = cv2.dilate(gray, np.ones((21, 21), np.uint8))
        dark &= gray < cv2.convertScaleAbs(local_light, alpha=.50)
    has_color = coverage(colored) >= .025
    has_mark = coverage(dark) >= .02
    missing = coverage(ink, 3) < .009
    covered = has_color | has_mark | filled | missing
    covered.setflags(write=False)
    if not covered.any():
        return covered, None

    # Keep only object pixels in partially covered cells. Where a pale or
    # solid object has erased the print there may be no outline to follow.
    def expand(cells):
        return cv2.resize(cells.astype(np.uint8), (cols*p, rows*p), interpolation=cv2.INTER_NEAREST)

    if has_mark.any():
        strokes = _pen_strokes(dark, labels, stats, long_mark)
        # Fall back to the original evidence at short tips and junctions.
        dark = np.where(expand(coverage(strokes) >= .02), strokes | junctions, dark)
    pixels = (colored & expand(has_color)) | (dark & expand(has_mark))
    pixels |= expand((missing | (filled & ~has_mark)) & ~has_color)
    # Cover the transition at the object edge after sampling and projection.
    pixels = cv2.dilate(pixels, np.ones((3, 3), np.uint8))
    pixels = cv2.resize(pixels, board.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
    pixels.setflags(write=False)
    return covered, pixels
