"""T3.2: evaluate upright images with manual ground truth, baseline vs geometry."""
from __future__ import annotations
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import time
import cv2
import numpy as np
from .cell_map_debug import inspect_cells
from .letter_reader import LetterReader
from .letter_features import FeatureLetterReader, shape_features
from .templates import ALPHABET, normalize_glyph

LABELS = ALPHABET + '?'


def load_truth(path: Path) -> list[str]:
    rows = [''.join(line.split()).upper() for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not rows or any(len(row) != len(rows[0]) or any(c not in ALPHABET for c in row) for row in rows):
        raise ValueError(f'Invalid ground truth: {path}')
    return rows


def confusion_matrix(truth, predicted):
    if len(truth) != len(predicted) or any(len(t) != len(p) for t, p in zip(truth, predicted)):
        raise ValueError('Ground truth and prediction dimensions differ')
    cm = np.zeros((26, 27), dtype=np.int64)
    for t, p in zip(truth, predicted):
        for a, b in zip(t, p):
            cm[ALPHABET.index(a), LABELS.index(b)] += 1
    return cm


def metrics(cm):
    n = int(cm.sum())
    correct = int(np.trace(cm[:, :26]))
    return {
        'total': n,
        'correct': correct,
        'errors': n - correct,
        'unknown': int(cm[:, -1].sum()),
        'accuracy': correct / n if n else 0.,
    }


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(rows)


def save_confusion(out, name, cm):
    write_csv(
        out / f'{name}_confusion.csv',
        [['actual / predicted', *LABELS],
         *[[l, *map(int, row)] for l, row in zip(ALPHABET, cm)]]
    )
    s = 30
    x0 = 66
    y0 = 83
    image = np.full((y0 + 26*s + 24, x0 + 27*s + 15, 3), 255, np.uint8)
    cv2.putText(image, name + ' | rows: actual, columns: predicted',
                (12, 25), 0, .65, (20, 20, 20), 1, cv2.LINE_AA)
    for j, l in enumerate(LABELS):
        cv2.putText(image, l, (x0 + j*s + 9, y0 - 10),
                    0, .48, (20, 20, 20), 1, cv2.LINE_AA)
    for i, l in enumerate(ALPHABET):
        cv2.putText(image, l, (40, y0 + i*s + 20),
                    0, .48, (20, 20, 20), 1, cv2.LINE_AA)
        for j in range(27):
            n = int(cm[i, j])
            x = x0 + j*s
            y = y0 + i*s
            color = (218, 239, 220) if n and i == j else (185, 191, 255) if n else (247, 247, 247)
            cv2.rectangle(image, (x, y), (x+s-1, y+s-1), color, -1)
            if n:
                cv2.putText(image, str(n), (x+3, y+20),
                            0, .43, (25, 25, 25), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(out / f'{name}_confusion.png'), image):
        raise IOError('Cannot save confusion image')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', nargs='+', required=True)
    p.add_argument('--truth-dir', default='experiments/t3_ground_truth')
    p.add_argument('--out', default='experiments/t3/evaluation')

    # Ablation-study controls. These weights affect FeatureLetterReader only.
    p.add_argument('--hole-weight', type=float, default=0.05)
    p.add_argument('--aspect-weight', type=float, default=0.0)

    args = p.parse_args()

    # Validate weights before starting the evaluation.
    for option, value in (
        ('--hole-weight', args.hole_weight),
        ('--aspect-weight', args.aspect_weight),
    ):
        if not 0.0 <= value <= 1.0:
            p.error(f'{option} must be between 0 and 1')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    readers = {
        'baseline': LetterReader(),
        'features': FeatureLetterReader(
            hole_weight=args.hole_weight,
            aspect_weight=args.aspect_weight,
        ),
    }
    totals = {k: np.zeros((26, 27), np.int64) for k in readers}
    summary = []
    errors = []
    changes = []
    all_cells = []

    for path in map(Path, args.images):
        truth = load_truth(Path(args.truth_dir) / (path.stem + '.txt'))
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f'Cannot read {path}')

        _, _, cmap, _, message = inspect_cells(frame)
        if cmap is None:
            raise ValueError(f'{path}: {message}; detection failed, not a recognition-only sample')
        if (len(truth), len(truth[0])) != (cmap.rows, cmap.cols):
            raise ValueError(f'{path}: detected size differs from truth')

        # Both readers receive the same normalized glyphs.
        # Preprocessing/normalization is not included in matching time.
        start = time.perf_counter()
        glyphs = [
            normalize_glyph(cmap.crop(r, c))
            for r in range(cmap.rows)
            for c in range(cmap.cols)
        ]
        norm_ms = (time.perf_counter() - start) * 1000

        results = {}
        for name, reader in readers.items():
            start = time.perf_counter()
            flat = reader.read_glyphs(glyphs)
            ms = (time.perf_counter() - start) * 1000
            results[name] = flat

            pred = [
                ''.join(x.letter for x in flat[r*cmap.cols:(r+1)*cmap.cols])
                for r in range(cmap.rows)
            ]
            cm = confusion_matrix(truth, pred)
            totals[name] += cm
            m = metrics(cm)
            top3 = sum(
                any(t == a.letter for a in rd.candidates)
                for t, rd in zip(''.join(truth), flat)
            )
            summary.append([
                path.name, name, m['total'], m['correct'], m['errors'],
                m['unknown'], m['accuracy'], top3, norm_ms, ms
            ])
            print(
                f"{path.name} | {name}: {m['correct']}/{m['total']} "
                f"({m['accuracy']:.2%}) | top3 {top3}/{m['total']} | "
                f"matching {ms:.2f} ms"
            )

        for i, t in enumerate(''.join(truth)):
            r, c = divmod(i, cmap.cols)
            g = glyphs[i]
            a = results['baseline'][i]
            b = results['features'][i]
            shape_data = asdict(shape_features(g)) if g is not None else None

            all_cells.append({
                'image': path.name,
                'row': r,
                'col': c,
                'actual': t,
                'shape': shape_data,
                'baseline': asdict(a),
                'features': asdict(b),
            })

            for name, rd in [('baseline', a), ('features', b)]:
                if rd.letter != t:
                    errors.append([
                        path.name, name, r+1, c+1, t, rd.letter,
                        rd.confidence,
                        '; '.join(f'{x.letter}:{x.score:.4f}' for x in rd.candidates),
                        shape_data['holes'] if shape_data else '',
                        shape_data['aspect_ratio'] if shape_data else '',
                    ])

            if a.letter != b.letter:
                effect = (
                    'corrected' if b.letter == t
                    else 'regression' if a.letter == t
                    else 'still_wrong'
                )
                changes.append([
                    path.name, r+1, c+1, t, a.letter, b.letter, effect
                ])

    for name, cm in totals.items():
        save_confusion(out, name, cm)
        m = metrics(cm)
        print(f"TOTAL {name}: {m['correct']}/{m['total']} ({m['accuracy']:.2%})")

    write_csv(out / 'summary.csv', [[
        'image', 'reader', 'total', 'correct', 'errors', 'unknown',
        'accuracy', 'top3_correct', 'normalization_ms', 'matching_ms'
    ], *summary])

    write_csv(out / 'errors.csv', [[
        'image', 'reader', 'row_1based', 'col_1based', 'actual',
        'prediction', 'score', 'top3', 'holes', 'aspect_ratio'
    ], *errors])

    write_csv(out / 'changes.csv', [[
        'image', 'row_1based', 'col_1based', 'actual',
        'baseline', 'features', 'effect'
    ], *changes])

    evaluation_data = {
        'indexing': 'zero-based',
        'weights': {
            'holes': args.hole_weight,
            'aspect': args.aspect_weight,
        },
        'cells': all_cells,
    }
    (out / 'readings.json').write_text(
        json.dumps(evaluation_data, indent=2, allow_nan=False),
        encoding='utf-8',
    )
    print(f'Saved: {out}')


if __name__ == '__main__':
    main()
