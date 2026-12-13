"""Standalone T2.1 diagnostic; T1's original entry point stays unchanged."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .grid_detection import rank_candidates
from .preprocessing import process_frame
from .sources import VideoSource


def inspect_frame(frame: np.ndarray, detect_width: int = 640):
    # Use the existing T1 interface. Detection is performed on the small image.
    result = process_frame(frame, detect_max_width=detect_width)
    t0 = time.perf_counter()
    candidates = rank_candidates(result.downscaled)
    elapsed = (time.perf_counter() - t0) * 1000
    scale = np.float32([frame.shape[1] / result.downscaled.shape[1],
                        frame.shape[0] / result.downscaled.shape[0]])
    accepted = bool(candidates and candidates[0].score >= .78)
    canvas = frame.copy()
    # Orange: other candidates. Green: accepted frame. Red dots: coarse corners.
    for i, candidate in reversed(list(enumerate(candidates))):
        q = np.rint(candidate.corners * scale).astype(np.int32)
        chosen = i == 0 and accepted
        cv2.polylines(canvas, [q], True, (0, 210, 0) if chosen else (0, 150, 255), 3)
        center = q.mean(axis=0).astype(int)
        label = f'{candidate.score:.2f}'
        cv2.putText(canvas, label, tuple(center + np.array([0, i*22])),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 120, 0) if chosen else (0, 90, 200), 2)
        if chosen:
            for k, point in enumerate(q):
                cv2.circle(canvas, tuple(point), 7, (0, 0, 255), -1)
                cv2.putText(canvas, str(k), tuple(point + [9, 0]),
                            cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
    best = candidates[0].score if candidates else 0.
    msg = f"{'GRID FOUND' if accepted else 'NO GRID'} | candidates: {len(candidates)} | score: {best:.2f} | T2.1: {elapsed:.1f} ms"
    # Put status in a separate band, so it does not hide a corner.
    band = np.full((58, canvas.shape[1], 3), 25, np.uint8)
    cv2.putText(band, msg, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .5, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(band, 'S: save preview | Q/Esc: quit', (10, 46),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (210, 210, 210), 1, cv2.LINE_AA)
    return np.vstack([band, canvas]), msg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='0')
    parser.add_argument('--detect-width', type=int, default=640)
    parser.add_argument('--display-width', type=int, default=850)
    parser.add_argument('--out', default='experiments/t2_debug')
    parser.add_argument('--no-gui', action='store_true', help='Process one frame, save and exit')
    args = parser.parse_args()
    out = Path(args.out)
    def save(img):
        out.mkdir(parents=True, exist_ok=True)
        path = out / f'grid_{time.time_ns()}.png'
        if not cv2.imwrite(str(path), img):
            raise IOError(f'Cannot write {path}')
        print(f'Saved: {path}')
    try:
        with VideoSource(args.source) as source:
            cached = None
            while True:
                ok, frame = source.read()
                if not ok or frame is None:
                    break
                if cached is None or source.mode != 'image':
                    cached = inspect_frame(frame, args.detect_width)
                canvas, msg = cached
                if args.no_gui:
                    print(msg)
                    save(canvas)
                    break
                h, w = canvas.shape[:2]
                ratio = min(1., args.display_width / w, 850 / h) if args.display_width > 0 else 1.
                shown = cv2.resize(canvas, (max(1, round(w*ratio)), max(1, round(h*ratio)))) if ratio < 1 else canvas
                cv2.imshow('T2.1 - Grid candidates', shown)
                key = cv2.waitKey(20) & 255
                if key in (ord('q'), 27):
                    break
                if key == ord('s'):
                    print(msg)
                    save(canvas)
    finally:
        if not args.no_gui:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
