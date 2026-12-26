"""Read a printed uppercase word list just below a puzzle's grid."""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

import cv2
import numpy as np

from .letter_features import FeatureLetterReader
from .letter_reader import LetterReading
from .perspective import transform_points
from .templates import normalize_glyph

_WIDTH = 800
_MARGIN = 30
_HEADINGS = ("FINDTHESEWORDS", "FINDTHEWORDS", "WORDSTOFIND", "WORDBANK", "WORDLIST")


@dataclass(frozen=True)
class _GlyphBox:
    component: int
    x: int
    y: int
    width: int
    height: int

    @property
    def bottom(self) -> int:
        return self.y + self.height


def _strip(gray: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rectify the margin below an oriented grid, using the same plane."""
    edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    height = round(_WIDTH * np.clip((edges[1] + edges[3]) / (edges[0] + edges[2]), .6, 1.6))
    top = round(height * .025)
    bottom = round(height * .46)
    quad = np.float32([[_MARGIN, -height - top], [_WIDTH + _MARGIN, -height - top],
                       [_WIDTH + _MARGIN, -top], [_MARGIN, -top]])
    perspective = cv2.getPerspectiveTransform(corners, quad)
    return (cv2.warpPerspective(gray, perspective, (_WIDTH + 2 * _MARGIN, bottom - top),
                                borderValue=255), perspective)


def _rows(boxes: list[_GlyphBox]) -> list[list[_GlyphBox]]:
    """Follow a curved baseline without splitting the ends of a printed word."""
    rows: list[list[_GlyphBox]] = []
    for box in sorted(boxes, key=lambda item: item.bottom):
        if rows:
            row = rows[-1]
            # Compare consecutive baselines. Bound the total drift so that
            # stray components between two lines cannot join them together.
            height = min(box.height, row[-1].height)
            if (box.bottom - row[-1].bottom <= .35 * height
                    and box.bottom - row[0].bottom <= .9 * height):
                row.append(box)
                continue
        rows.append([box])
    return [sorted(row, key=lambda item: item.x) for row in rows if len(row) >= 2]


def _split(row: list[_GlyphBox]) -> list[list[_GlyphBox]]:
    height = np.median([box.height for box in row])
    groups: list[list[_GlyphBox]] = []
    for box in row:
        if not groups or box.x - (groups[-1][-1].x + groups[-1][-1].width) > .42 * height:
            groups.append([])
        groups[-1].append(box)
    return groups


def _glyph_boxes(labels: np.ndarray, stats: np.ndarray) -> list[_GlyphBox]:
    boxes = []
    for component, values in enumerate(stats[1:], 1):
        x, y, w, h, area = map(int, values)
        if (not 12 <= h <= 55 or not 2 <= w <= 4.5 * h or area < .1 * w * h
                or x <= 0 or y <= 0 or x + w >= labels.shape[1] or y + h >= labels.shape[0]):
            continue
        if w <= 1.25 * h:
            boxes.append(_GlyphBox(component, x, y, w, h))
            continue
        # A few printing fonts join adjacent glyphs after thresholding.
        ink = labels[y:y + h, x:x + w] == component
        profile = np.count_nonzero(ink, axis=0)
        count = max(2, round(w / (.83 * h)))
        cuts = [0]
        for i in range(1, count):
            center = w * i / count
            start = max(cuts[-1] + 3, round(center - .18 * h))
            end = min(w - 3, round(center + .18 * h))
            positions = np.arange(start, end + 1)
            cuts.append(int(positions[np.argmin(profile[positions] + .15 * np.abs(positions - center))]))
        for left, right in zip(cuts, cuts[1:] + [w]):
            coords = cv2.findNonZero(ink[:, left:right].astype(np.uint8))
            if coords is None:
                continue
            dx, dy, width, height = cv2.boundingRect(coords)
            if height >= .70 * h and width >= 2:
                boxes.append(_GlyphBox(component, x + left + dx, y + dy, width, height))
    return boxes


def _printed_letter(ink: np.ndarray, reading: LetterReading) -> str:
    """Resolve close template scores using the strokes of printed sans-serif type."""
    h, w = ink.shape
    letter = reading.letter
    if w / h < .23:
        return "I"
    close = {c.letter for c in reading.candidates if reading.confidence - c.score <= .075}
    if letter == "O" and "D" in close and ink[:, :max(1, round(.12 * w))].mean() > .62:
        letter = "D"
    if letter == "D" and "B" in close:
        # Blur can break the middle stroke of B, merging its two holes.
        # Look for the remaining stroke between two lighter bands inside the glyph.
        interior = ink[:, round(.23 * w):round(.77 * w)].mean(axis=1)
        upper = interior[round(.22 * h):round(.37 * h)].mean()
        middle = interior[round(.39 * h):round(.60 * h)].max()
        lower = interior[round(.63 * h):round(.78 * h)].mean()
        if middle - max(upper, lower) >= .30:
            return "B"
    if letter in ("C", "G") and {"C", "G"} <= close:
        spur = ink[round(.48 * h):round(.69 * h), round(.52 * w):round(.90 * w)]
        if spur.size:
            ink_fraction = spur.mean()
            if ink_fraction < .18:
                return "C"
            if ink_fraction > .35:
                return "G"
    return letter


class PrintedWordListReader:
    """Segment neighboring printed glyphs and read them with the T3 templates."""

    def __init__(self, reader: FeatureLetterReader) -> None:
        self._reader = reader

    def _read_strip(self, gray: np.ndarray) -> tuple[tuple[str, ...], float, int]:
        ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 41, 6)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        boxes = _glyph_boxes(labels, stats)
        # A strip with dense unstructured detail is unlikely to contain the list.
        if not 6 <= len(boxes) <= 180:
            return (), 0.0, 0
        rows = _rows(boxes)
        groups = [(i, group) for i, row in enumerate(rows)
                  for group in _split(row) if 2 <= len(group) <= 24]
        crops = []
        glyphs = []
        for box in (box for _, group in groups for box in group):
            crop = labels[box.y:box.bottom, box.x:box.x + box.width] == box.component
            crops.append(crop)
            binary = np.where(crop, 0, 255).astype(np.uint8)
            pad = max(4, round(.18 * box.height))
            glyphs.append(normalize_glyph(cv2.copyMakeBorder(binary, pad, pad, pad, pad,
                                                            cv2.BORDER_CONSTANT, value=255)))
        readings = iter(zip(crops, self._reader.read_glyphs(glyphs)))
        lines: dict[int, list[tuple[str, float]]] = {}
        for row_id, group in groups:
            letters = []
            scores = []
            for _ in group:
                crop, reading = next(readings)
                letters.append(_printed_letter(crop, reading))
                scores.append(reading.confidence)
            if "?" not in letters and min(scores) >= .60:
                lines.setdefault(row_id, []).append(("".join(letters), float(np.mean(scores))))

        heading = None
        for row_id, line in lines.items():
            text = "".join(word for word, _ in line)
            similarity = max(SequenceMatcher(None, text, hint).ratio() for hint in _HEADINGS)
            if similarity >= .76:
                heading = row_id
                break
        accepted = [(row_id, word, score) for row_id, line in lines.items()
                    if heading is None or row_id > heading
                    for word, score in line if len(word) <= 16 and score >= .72]
        words = tuple(dict.fromkeys(word for _, word, _ in accepted))
        if len(words) < (1 if heading is not None else 3) or len(words) > 24:
            return (), 0.0, 0
        # Blur can split a printed word into several plausible short words.
        # Repeated frames can reproduce the same fragments, so check the
        # glyphs before the application votes on a list.
        heights = np.array([box.height for row_id, group in groups
                            if heading is None or row_id > heading for box in group])
        broken = np.count_nonzero(heights < .75 * np.median(heights))
        confidence = float(np.mean([score for _, _, score in accepted]))
        if broken > .06 * len(heights) or (broken and confidence < .91):
            return (), 0.0, 0
        if confidence < .90 and sum(len(word) == 2 for word in words) * 4 >= len(words):
            return (), 0.0, 0
        last_row = rows[accepted[-1][0]]
        bottom = max(box.bottom for box in last_row) + round(.55 * np.median([box.height for box in last_row]))
        score = (2.0 if heading is not None else 0.0) + confidence + .02 * min(len(words), 10)
        return words, score, bottom

    def read(self, frame: np.ndarray, corners: np.ndarray) -> tuple[str, ...]:
        """Find the list in the four possible orientations of the detected grid."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners = np.asarray(corners, dtype=np.float32)
        if (corners.shape != (4, 2) or not np.isfinite(corners).all() or not cv2.isContourConvex(corners)
                or np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1).min() < 240):
            return ()
        best, best_score = (), 0.0
        for turn in range(4):
            strip, forward = _strip(gray, np.roll(corners, turn, axis=0))
            words, score, bottom = self._read_strip(strip)
            if score <= best_score or bottom >= strip.shape[0]:
                continue
            limits = np.array([[_MARGIN, 0], [_WIDTH + _MARGIN, 0],
                               [_WIDTH + _MARGIN, bottom], [_MARGIN, bottom]])
            image_corners = transform_points(limits, np.linalg.inv(forward))
            if ((image_corners >= 0).all()
                    and (image_corners < (gray.shape[1], gray.shape[0])).all()):
                best, best_score = words, score
        return best
