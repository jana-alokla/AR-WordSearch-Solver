"""T3.3: choose a corrective rotation by exact word count, not OCR score alone."""
from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .cell_map import Cell, CellMap, DIRECTIONS
from .letter_features import FeatureLetterReader
from .letter_reader import LetterReader, LetterReading
from .word_search import WordResult, load_words, normalize_word, search_words

ANGLES = (0, 90, 180, 270)  # clockwise correction of the already warped grid


def rotation_matrix(width: int, height: int, angle: int) -> np.ndarray:
    """Map input pixel centers (x,y) to clockwise-rotated pixel centers."""
    matrices = {
        0: ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        90: ((0, -1, height-1), (1, 0, 0), (0, 0, 1)),
        180: ((-1, 0, width-1), (0, -1, height-1), (0, 0, 1)),
        270: ((0, 1, 0), (-1, 0, width-1), (0, 0, 1)),
    }
    if angle not in matrices or min(width, height) < 1:
        raise ValueError('Expected a valid size and a multiple of 90 in [0,270]')
    return np.array(matrices[angle], dtype=np.float64)


def rotate_image(image: np.ndarray, angle: int) -> np.ndarray:
    if angle not in ANGLES:
        raise ValueError('Unsupported angle')
    return np.ascontiguousarray(np.rot90(image, k=-(angle//90))).copy()


def original_cell(row: int, col: int, rows: int, cols: int, angle: int) -> tuple[int, int]:
    """Map a corrected cell index to the unrotated CellMap index."""
    if angle not in ANGLES:
        raise ValueError('Unsupported angle')
    nr, nc = (cols, rows) if angle in (90, 270) else (rows, cols)
    if not (0 <= row < nr and 0 <= col < nc):
        raise ValueError('Cell outside corrected grid')
    if angle == 0:
        return row, col
    if angle == 90:
        return rows-1-col, row
    if angle == 180:
        return rows-1-row, cols-1-col
    return col, cols-1-row


def rotate_cell_map(base: CellMap, angle: int) -> CellMap:
    """Rotate actual pixels and geometry, preserving full-frame locations."""
    h, w = base.warped_grid.shape[:2]
    s = base.cell_size
    if (h, w) != (base.rows*s, base.cols*s):
        raise ValueError('Invalid base square-cell grid')
    rotation = rotation_matrix(w, h, angle)
    image = rotate_image(base.warped_grid, angle)
    rows, cols = image.shape[0]//s, image.shape[1]//s
    cells = {}
    for r in range(rows):
        for c in range(cols):
            original = base.cells[original_cell(r, c, base.rows, base.cols, angle)]
            neighbors = tuple((r+dr, c+dc) for dr, dc in DIRECTIONS
                              if 0 <= r+dr < rows and 0 <= c+dc < cols)
            cells[r,c] = Cell(r, c, (c*s,r*s,(c+1)*s,(r+1)*s),
                              (c*s+(s-1)/2,r*s+(s-1)/2),
                              original.center_frame, neighbors)
    return CellMap(rows, cols, s, cells, image,
                   rotation @ base.homography,
                   base.inverse_homography @ np.linalg.inv(rotation))


@dataclass(frozen=True)
class OrientationTrial:
    angle: int
    cell_map: CellMap
    readings: tuple[tuple[LetterReading, ...], ...]
    words: tuple[WordResult, ...]
    found_count: int
    mean_confidence: float
    elapsed_ms: float

    @property
    def matrix(self) -> tuple[str, ...]:
        return tuple(''.join(rd.letter for rd in row) for row in self.readings)


@dataclass(frozen=True)
class OrientationResult:
    selected: OrientationTrial
    trials: tuple[OrientationTrial, ...]
    resolved: bool
    tied_angles: tuple[int, ...]
    reason: str


def choose_trial(trials: tuple[OrientationTrial, ...]) -> OrientationResult:
    if not trials:
        raise ValueError('At least one trial required')
    best_count = max(t.found_count for t in trials)
    tied = tuple(t for t in trials if t.found_count == best_count)
    # Confidence can order provisional candidates but cannot resolve a word-count tie.
    selected = max(tied, key=lambda t: (t.mean_confidence, -t.angle))
    resolved = best_count > 0 and len(tied) == 1
    reason = ('unique_max_exact_words' if resolved else
              'no_exact_word_evidence' if best_count == 0 else 'exact_word_count_tie')
    return OrientationResult(selected, trials, resolved, tuple(t.angle for t in tied), reason)


def detect_orientation(
    base: CellMap, words: Iterable[str], reader: LetterReader | None = None, *,
    timings_ms: dict[str, float | None] | None = None,
) -> OrientationResult:
    """Evaluate all four rotations and optionally report disjoint stage times.

    Letter recognition includes reader construction and all four reads. Exact
    search covers all four trials. Orientation covers the remaining work.
    """
    started = time.perf_counter()
    words = tuple(dict.fromkeys(normalize_word(w) for w in words))
    if not words:
        raise ValueError('Word list must not be empty')
    stage_started = time.perf_counter()
    if reader is None:
        reader = FeatureLetterReader(hole_weight=.05, aspect_weight=0.)
    recognition_ms = (time.perf_counter() - stage_started) * 1000
    exact_ms = 0.0
    trials = []
    for angle in ANGLES:
        start = time.perf_counter()
        cmap = rotate_cell_map(base, angle)
        stage_started = time.perf_counter()
        readings = reader.read_grid(cmap)
        recognition_ms += (time.perf_counter() - stage_started) * 1000
        matrix = tuple(''.join(rd.letter for rd in row) for row in readings)
        stage_started = time.perf_counter()
        results = search_words(matrix, words)
        exact_ms += (time.perf_counter() - stage_started) * 1000
        confidence = sum(rd.confidence for row in readings for rd in row)/(cmap.rows*cmap.cols)
        trials.append(OrientationTrial(angle, cmap, readings, results,
                                       sum(w.found for w in results), float(confidence),
                                       (time.perf_counter()-start)*1000))
    result = choose_trial(tuple(trials))
    if timings_ms is not None:
        elapsed_ms = (time.perf_counter() - started) * 1000
        timings_ms.update(letter_recognition=recognition_ms, exact_search=exact_ms,
                          orientation=elapsed_ms - recognition_ms - exact_ms)
    return result


def save_result(out: Path, base: CellMap, result: OrientationResult, elapsed_ms: float,
                input_rotation: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    selected = result.selected
    cmap = selected.cell_map
    rows = []
    for word in selected.words:
        matches = []
        for match in word.matches:
            matches.append({**asdict(match),
                            'original_warp_cells': [original_cell(r,c,base.rows,base.cols,selected.angle)
                                                    for r,c in match.cells],
                            'frame_centers_xy': [cmap.cells[r,c].center_frame for r,c in match.cells]})
        rows.append({'word': word.word, 'found': word.found, 'matches': matches})
    trials = [{'angle_clockwise': t.angle, 'found_words': t.found_count,
               'mean_confidence': t.mean_confidence, 'elapsed_ms': t.elapsed_ms,
               'matrix': t.matrix, 'found': [w.word for w in t.words if w.found]}
              for t in result.trials]
    data = {'indexing': 'zero-based row,col; frame centers x,y',
            'angle_convention': 'clockwise correction applied to detected warp',
            'input_rotation_clockwise': input_rotation,
            'selected_angle': selected.angle, 'resolved': result.resolved,
            'reason': result.reason, 'tied_angles': result.tied_angles,
            'orientation_ms': elapsed_ms, 'rows': cmap.rows, 'cols': cmap.cols,
            'found_words': selected.found_count, 'total_words': len(selected.words),
            'homography': cmap.homography.tolist(),
            'inverse_homography': cmap.inverse_homography.tolist(),
            'trials': trials, 'results': rows}
    (out/'orientation_results.json').write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    (out/'matrix.txt').write_text('\n'.join(' '.join(row) for row in selected.matrix)+'\n', encoding='utf-8')
    (out/'readings.json').write_text(json.dumps({'resolved': result.resolved,
        'selected_angle': selected.angle, 'readings': [[asdict(rd) for rd in row] for row in selected.readings]},
        indent=2, allow_nan=False), encoding='utf-8')
    for t in result.trials:
        if not cv2.imwrite(str(out/f'warp_{t.angle:03d}.png'), t.cell_map.warped_grid):
            raise IOError('Failed to save rotated warp')


def main():
    from .cell_map_debug import inspect_cells
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, help='Image path')
    p.add_argument('--words', type=Path, default=Path('words.txt'))
    p.add_argument('--out', type=Path, default=Path('experiments/t3/orientation'))
    p.add_argument('--rotate-input', type=int, choices=ANGLES, default=0,
                   help='Synthetic clockwise rotation of full input image, for testing')
    args = p.parse_args()
    frame = cv2.imread(args.source)
    if frame is None:
        p.error(f'Cannot read {args.source}')
    words = load_words(args.words)
    if not words:
        p.error('Word list is empty')
    frame = rotate_image(frame, args.rotate_input)
    _, _, base, _, message = inspect_cells(frame)
    if base is None:
        p.error(f'Grid detection failed: {message}')
    reader = FeatureLetterReader(hole_weight=.05, aspect_weight=0.)
    start = time.perf_counter()
    result = detect_orientation(base, words, reader)
    elapsed = (time.perf_counter()-start)*1000
    for t in result.trials:
        print(f'CW {t.angle:3d} | EXACT {t.found_count}/{len(t.words)} | mean confidence {t.mean_confidence:.4f} | {t.elapsed_ms:.2f} ms')
    print(f'SELECTED CW {result.selected.angle} | resolved={result.resolved} | {result.reason} | total {elapsed:.2f} ms')
    for word in result.selected.words:
        print(f'{word.word}: {"FOUND" if word.found else "NOT FOUND"}')
    save_result(args.out, base, result, elapsed, args.rotate_input)
    print(f'Saved: {args.out}')


if __name__ == '__main__':
    main()
