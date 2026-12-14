"""T3.5: conservative, candidate-constrained search after exact search fails."""
from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

from .letter_reader import Candidate, LetterReading
from .word_search import DIRECTIONS, Match, WordResult, normalize_grid, load_words, search_words


@dataclass(frozen=True)
class SearchPolicy:
    max_substitutions: int = 2
    max_top1_score: float = .90
    max_score_gap: float = .03
    min_candidate_score: float = .80
    min_word_length: int = 4
    min_length_for_two: int = 6

    def __post_init__(self):
        if self.max_substitutions not in (1, 2):
            raise ValueError('max_substitutions must be 1 or 2')
        if any(not 0 <= v <= 1 for v in (self.max_top1_score, self.max_score_gap, self.min_candidate_score)):
            raise ValueError('Score thresholds must be in [0,1]')
        if self.min_word_length < 4 or self.min_length_for_two < max(6, self.min_word_length):
            raise ValueError('Require at least 4 letters, or at least 6 for two substitutions')


@dataclass(frozen=True)
class Substitution:
    cell: tuple[int, int]
    observed: str
    replacement: str
    top1_score: float
    candidate_score: float
    rank: int
    score_gap: float


@dataclass(frozen=True)
class TolerantMatch:
    match: Match
    substitutions: tuple[Substitution, ...]


@dataclass(frozen=True)
class SearchResult:
    word: str
    status: str  # exact, uncertain, not_found, ambiguous
    exact_matches: tuple[Match, ...] = ()
    tolerant_matches: tuple[TolerantMatch, ...] = ()
    rejected_paths: int = 0

    @property
    def found(self):
        return self.status in ('exact', 'uncertain')


def validate_readings(readings):
    rows = tuple(tuple(row) for row in readings)
    matrix = normalize_grid([[rd.letter for rd in row] for row in rows])
    for row in rows:
        for rd in row:
            if not math.isfinite(rd.confidence) or not 0 <= rd.confidence <= 1:
                raise ValueError('Invalid confidence')
            cs = rd.candidates
            if rd.letter == '?':
                if cs or rd.confidence != 0:
                    raise ValueError('Unknown cells must have no candidates and zero confidence')
                continue
            if (not 1 <= len(cs) <= 3 or cs[0].letter != rd.letter
                    or abs(cs[0].score-rd.confidence) > 1e-6):
                raise ValueError('Invalid top candidates')
            if any(c.letter not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' or len(c.letter) != 1
                   or not math.isfinite(c.score) or not 0 <= c.score <= 1 for c in cs):
                raise ValueError('Invalid candidate')
            if len({c.letter for c in cs}) != len(cs) or any(a.score < b.score for a,b in zip(cs,cs[1:])):
                raise ValueError('Candidates must be unique and ordered by score')
    return rows, matrix


def substitution(rd, expected, cell, policy):
    if rd.letter == '?' or rd.confidence > policy.max_top1_score:
        return None
    for rank, candidate in enumerate(rd.candidates[1:], 2):
        gap = rd.confidence - candidate.score
        if (candidate.letter == expected and candidate.score >= policy.min_candidate_score
                and 0 <= gap <= policy.max_score_gap):
            return Substitution(cell, rd.letter, expected, rd.confidence, candidate.score, rank, gap)
    return None


def tolerant_paths(rows, word, policy):
    if len(word) < policy.min_word_length:
        return ()
    h, w = len(rows), len(rows[0])
    limit = policy.max_substitutions if len(word) >= policy.min_length_for_two else 1
    paths = {}
    for r in range(h):
        for c in range(w):
            for dr, dc in DIRECTIONS:
                er, ec = r+(len(word)-1)*dr, c+(len(word)-1)*dc
                if not (0 <= er < h and 0 <= ec < w):
                    continue
                cells = tuple((r+i*dr, c+i*dc) for i in range(len(word)))
                subs = []
                for cell, expected in zip(cells, word):
                    y,x = cell
                    rd = rows[y][x]
                    if rd.letter == expected:
                        continue
                    sub = substitution(rd, expected, cell, policy)
                    if sub is None:
                        break
                    subs.append(sub)
                    if len(subs) > limit:
                        break
                else:
                    if subs:
                        key = min(cells, cells[::-1])
                        paths.setdefault(key, TolerantMatch(Match((r,c),(dr,dc),cells),tuple(subs)))
    return tuple(paths.values())


def search_with_tolerance(readings, words, policy=None):
    """Exact wins per word. Only one plausible physical tolerant path is accepted.

    Never edit readings; uncertainty and each substitution are returned explicitly.
    Scores are template similarities, not calibrated probabilities.
    """
    rows, matrix = validate_readings(readings)
    return _complete_search(rows, search_words(matrix, words), policy)


def complete_search(
    readings: Iterable[Iterable[LetterReading]], exact_results: Iterable[WordResult],
    policy: SearchPolicy | None = None,
) -> tuple[SearchResult, ...]:
    """Use exact results from these same readings and try tolerance for misses."""
    rows, _ = validate_readings(readings)
    return _complete_search(rows, exact_results, policy)


def _complete_search(
    rows: tuple[tuple[LetterReading, ...], ...], exact_results: Iterable[WordResult],
    policy: SearchPolicy | None,
) -> tuple[SearchResult, ...]:
    if policy is None:
        policy = SearchPolicy()
    results = []
    for exact in exact_results:
        if exact.found:
            results.append(SearchResult(exact.word, 'exact', exact_matches=exact.matches))
            continue
        paths = tolerant_paths(rows, exact.word, policy)
        if len(paths) == 1:
            results.append(SearchResult(exact.word, 'uncertain', tolerant_matches=paths))
        elif paths:
            results.append(SearchResult(exact.word, 'ambiguous', rejected_paths=len(paths)))
        else:
            results.append(SearchResult(exact.word, 'not_found'))
    return tuple(results)


def load_readings(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if data.get('resolved') is not True:
        raise ValueError('Orientation is unresolved; do not search provisional readings')
    rows = tuple(tuple(LetterReading(rd['letter'], float(rd['confidence']),
                    tuple(Candidate(c['letter'], float(c['score'])) for c in rd['candidates']))
                    for rd in row) for row in data['readings'])
    return rows, data['selected_angle']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--readings', type=Path, help='Saved orientation readings.json')
    inputs.add_argument('--source', help='Input still image')
    p.add_argument('--rotate-input', type=int, choices=(0,90,180,270), default=0)
    p.add_argument('--words', type=Path, default=Path('words.txt'))
    p.add_argument('--out', type=Path, default=Path('experiments/t3/tolerant_search'))
    args = p.parse_args()
    words = load_words(args.words)
    if not words:
        p.error('Word list is empty')
    cmap = None
    if args.readings:
        if args.rotate_input:
            p.error('--rotate-input requires --source')
        try:
            readings, angle = load_readings(args.readings)
        except (ValueError, KeyError, OSError) as e:
            p.error(str(e))
    else:
        import cv2
        from .cell_map_debug import inspect_cells
        from .orientation import detect_orientation, rotate_image
        frame = cv2.imread(args.source)
        if frame is None:
            p.error(f'Cannot read {args.source}')
        _, _, base, _, message = inspect_cells(rotate_image(frame, args.rotate_input))
        if base is None:
            p.error(f'Grid detection failed: {message}')
        orientation = detect_orientation(base, words)
        if not orientation.resolved:
            p.error(f'Orientation unresolved: {orientation.reason}')
        selected = orientation.selected
        readings, angle, cmap = selected.readings, selected.angle, selected.cell_map
    policy = SearchPolicy()
    start = time.perf_counter()
    results = search_with_tolerance(readings, words, policy)
    elapsed = (time.perf_counter()-start)*1000
    exact = sum(r.status == 'exact' for r in results)
    uncertain = sum(r.status == 'uncertain' for r in results)
    print(f'SELECTED CW {angle} | EXACT {exact}/{len(results)} | UNCERTAIN {uncertain} | search {elapsed:.3f} ms')
    data = []
    for r in results:
        label = {'exact':'FOUND EXACT', 'uncertain':'FOUND WITH UNCERTAINTY',
                 'ambiguous':'NOT FOUND (AMBIGUOUS)', 'not_found':'NOT FOUND'}[r.status]
        print(f'{r.word}: {label}')
        item = {**asdict(r), 'found': r.found}
        for match in r.tolerant_matches:
            print(f'  start={match.match.start} direction={match.match.direction} cells={match.match.cells}')
            for sub in match.substitutions:
                print(f'  cell={sub.cell}: {sub.observed}->{sub.replacement} | rank={sub.rank} | gap={sub.score_gap:.4f}')
        if cmap is not None:
            for match in item['exact_matches']:
                match['frame_centers_xy'] = [cmap.cells[tuple(cell)].center_frame for cell in match['cells']]
            for match in item['tolerant_matches']:
                m = match['match']
                m['frame_centers_xy'] = [cmap.cells[tuple(cell)].center_frame for cell in m['cells']]
        data.append(item)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'tolerant_results.json').write_text(json.dumps({
        'indexing':'zero-based row,col', 'selected_angle':angle,
        'policy':asdict(policy), 'exact_found':exact, 'uncertain_found':uncertain,
        'total_words':len(results), 'search_ms':elapsed, 'results':data,
        'frame_centers_available':cmap is not None,
    }, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Saved: {args.out}')


if __name__ == '__main__':
    main()
