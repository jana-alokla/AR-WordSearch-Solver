"""T3 exact straight-line word search. Coordinates are zero-based (row, col)."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import string
import time

DIRECTIONS = ((0, 1), (0, -1), (1, 0), (-1, 0),
              (1, 1), (1, -1), (-1, 1), (-1, -1))
Coord = tuple[int, int]


@dataclass(frozen=True)
class Match:
    start: Coord
    direction: Coord
    cells: tuple[Coord, ...]


@dataclass(frozen=True)
class WordResult:
    word: str
    found: bool
    matches: tuple[Match, ...]


def normalize_grid(grid):
    rows = tuple(tuple(str(c).upper() for c in row) for row in grid)
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError('Expected a nonempty rectangular grid')
    if any(len(c) != 1 or c not in string.ascii_uppercase + '?' for row in rows for c in row):
        raise ValueError('Grid must contain A-Z or ? only')
    return rows


def normalize_word(word: str) -> str:
    word = word.strip().upper()
    if not word or any(c not in string.ascii_uppercase for c in word):
        raise ValueError('Words must be nonempty and contain A-Z only')
    return word


def load_words(path: str | Path) -> tuple[str, ...]:
    return tuple(dict.fromkeys(normalize_word(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()))


def search_words(grid, words) -> tuple[WordResult, ...]:
    """Return every distinct physical occurrence of each requested word.

    Palindromes are deduplicated by path vs reversed path. Overlap is allowed.
    Unknown cells never count as exact matches. No paths bend or wrap around.
    """
    rows = normalize_grid(grid)
    h, w = len(rows), len(rows[0])
    results = []
    for word in dict.fromkeys(normalize_word(word) for word in words):
        matches = []
        seen = set()
        for r in range(h):
            for c in range(w):
                if rows[r][c] != word[0]:
                    continue
                directions = DIRECTIONS if len(word) > 1 else ((0, 0),)
                for dr, dc in directions:
                    er, ec = r + (len(word)-1)*dr, c + (len(word)-1)*dc
                    if not (0 <= er < h and 0 <= ec < w):
                        continue
                    cells = tuple((r+i*dr, c+i*dc) for i in range(len(word)))
                    if any(rows[y][x] != letter for (y, x), letter in zip(cells, word)):
                        continue
                    key = min(cells, cells[::-1])
                    if key not in seen:
                        seen.add(key)
                        matches.append(Match((r,c), (dr,dc), cells))
        results.append(WordResult(word, bool(matches), tuple(matches)))
    return tuple(results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--source', help='Upright image path (not a camera)')
    source.add_argument('--matrix', type=Path, help='Text grid, spaced or unspaced rows')
    p.add_argument('--words', type=Path, default=Path('words.txt'))
    p.add_argument('--out', type=Path, default=Path('experiments/t3/exact_search'))
    args = p.parse_args()
    words = load_words(args.words)
    if not words:
        p.error('Word list is empty')
    if args.matrix:
        grid = [''.join(line.split()) for line in args.matrix.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        reader = 'matrix_input'
    else:
        import cv2
        from .cell_map_debug import inspect_cells
        from .letter_features import FeatureLetterReader
        frame = cv2.imread(args.source)
        if frame is None:
            p.error(f'Cannot read {args.source}')
        _, _, cmap, _, message = inspect_cells(frame)
        if cmap is None:
            p.error(f'Grid detection failed: {message}')
        readings = FeatureLetterReader(hole_weight=.05, aspect_weight=0.).read_grid(cmap)
        grid = [''.join(rd.letter for rd in row) for row in readings]
        reader = 'hole_only'
    grid = normalize_grid(grid)
    start = time.perf_counter()
    results = search_words(grid, words)
    elapsed = (time.perf_counter() - start) * 1000
    args.out.mkdir(parents=True, exist_ok=True)
    found = sum(x.found for x in results)
    print(f'GRID {len(grid)}x{len(grid[0])} | EXACT {found}/{len(results)} | search {elapsed:.3f} ms')
    for item in results:
        print(f'{item.word}: {"FOUND" if item.found else "NOT FOUND"} | {len(item.matches)} occurrence(s)')
        for match in item.matches:
            print(f'  start={match.start} direction={match.direction} cells={match.cells}')
    (args.out/'matrix.txt').write_text('\n'.join(' '.join(row) for row in grid)+'\n', encoding='utf-8')
    (args.out/'exact_results.json').write_text(json.dumps({
        'indexing': 'zero-based row,col', 'reader': reader, 'grid': grid,
        'found_words': found, 'total_words': len(results), 'search_ms': elapsed,
        'results': [asdict(item) for item in results],
    }, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Saved: {args.out}')


if __name__ == '__main__':
    main()
