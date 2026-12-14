"""T3 camera snapshot diagnostic; not a tracker or a real-time AR renderer."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class SampleResult:
    directory: Path
    returncode: int
    elapsed_ms: float
    message: str
    overlay: np.ndarray | None = None


def solve_snapshot(frame: np.ndarray, words: Path, directory: Path,
                   timeout: float = 60.0) -> SampleResult:
    """Use the already verified visual-debug CLI on a frozen, unmodified frame."""
    directory.mkdir(parents=True, exist_ok=False)
    source = directory / 'capture.png'
    output = directory / 'result'
    if not cv2.imwrite(str(source), frame):
        raise OSError(f'Cannot save {source}')
    start = time.perf_counter()
    command = [sys.executable, '-B', '-m', 'ar_wordsearch.solver_visual_debug',
               '--source', str(source.resolve()), '--words', str(words.resolve()),
               '--out', str(output.resolve())]
    try:
        proc = subprocess.run(command, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', timeout=timeout,
                              check=False)
        log = proc.stdout + '\n' + proc.stderr
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        log = f'Solver exceeded timeout ({timeout:g} seconds)'
        rc = 124
    except OSError as exc:
        log = f'Cannot launch solver: {exc}'
        rc = 1
    elapsed = (time.perf_counter() - start) * 1000
    (directory / 'solver.log').write_text(log, encoding='utf-8')
    overlay_path = output / 'overlay.png'
    overlay = cv2.imread(str(overlay_path)) if overlay_path.is_file() else None
    result_path = output / 'solver_result.json'
    result_status = None
    valid_json = False
    if result_path.is_file():
        try:
            data = json.loads(result_path.read_text(encoding='utf-8-sig'))
            if isinstance(data, dict):
                valid_json = True
                result_status = data.get('status')
        except (ValueError, OSError):
            pass
    if rc == 0 and overlay is not None and valid_json:
        message = f'Solver output ready (status={result_status or "see JSON"})'
    else:
        if rc == 0:
            rc = 1
        message = f'No complete overlay/JSON (exit={rc}); see solver.log'
    (directory / 'capture_info.json').write_text(json.dumps({
        'width': int(frame.shape[1]), 'height': int(frame.shape[0]),
        'diagnostic_wall_ms': elapsed, 'returncode': rc,
        'solver_status': result_status, 'message': message,
    }, indent=2), encoding='utf-8')
    return SampleResult(directory, rc, elapsed, message, overlay)


def fit_display(image: np.ndarray, max_width: int = 1000,
                max_height: int = 760) -> np.ndarray:
    """Resize only a display copy; saved evidence retains its original pixels."""
    h, w = image.shape[:2]
    scale = min(1., max_width / w, max_height / h)
    if scale == 1.:
        return image.copy()
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def panel(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    view = fit_display(frame)
    # Put status below, not on the input passed to the solver.
    view = cv2.copyMakeBorder(view, 0, 30 * len(lines) + 10, 0, 0,
                              cv2.BORDER_CONSTANT, value=(25, 25, 25))
    for i, line in enumerate(lines):
        cv2.putText(view, line, (12, view.shape[0] - 30 * (len(lines)-i) + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, .58, (240, 240, 240), 1, cv2.LINE_AA)
    return view


def open_camera(index: int, width: int, height: int):
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == 'win32' else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            return cap
        cap.release()
    raise RuntimeError(f'Cannot open camera {index}; close other camera apps or try --camera 1')


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--words', type=Path, default=Path('words.txt'))
    p.add_argument('--out', type=Path, default=Path('experiments/t3/live_test'))
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--warmup', type=float, default=10., help='Seconds before first automatic capture')
    p.add_argument('--interval', type=float, default=5., help='Seconds after each result before next capture')
    p.add_argument('--samples', type=int, default=5, help='Number of captures; 0 means unlimited')
    p.add_argument('--hold', type=float, default=5., help='Seconds to show the last result before exit')
    p.add_argument('--timeout', type=float, default=60., help='Timeout per solver invocation')
    args = p.parse_args(argv)
    if args.samples < 0 or args.width <= 0 or args.height <= 0 or args.timeout <= 0 or min(args.warmup, args.interval, args.hold) < 0:
        p.error('Invalid camera size, sample count or timing')
    if not args.words.is_file():
        p.error(f'Words file not found: {args.words}')
    run = args.out / ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True, exist_ok=False)
    print(f'Evidence directory: {run}', flush=True)
    try:
        cap = open_camera(args.camera, args.width, args.height)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    preview_name = 'T3 Live Camera - automatic capture'
    result_name = 'T3 Solved Snapshot - frozen image, NOT tracking'
    executor = ThreadPoolExecutor(max_workers=1)
    pending = None
    count = 0
    completed = 0
    next_at = time.monotonic() + args.warmup
    finish_at = None
    status = 'Position the printed grid in view'
    result_view = None
    exit_code = 0
    try:
        cv2.namedWindow(preview_name, cv2.WINDOW_NORMAL)
        cv2.namedWindow(result_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(preview_name, 800, 500)
        cv2.resizeWindow(result_name, 800, 550)
        cv2.moveWindow(preview_name, 10, 40)
        cv2.moveWindow(result_name, 820, 40)
        blank = np.zeros((220, 650, 3), dtype=np.uint8)
        result_view = panel(blank, ['Waiting for first solved snapshot'])
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError('Cannot read camera frame')
            now = time.monotonic()
            if pending is not None and pending.done():
                completed += 1
                try:
                    result = pending.result()
                    status = f'Sample {count}: {result.message}'
                    print(f'{result.directory}: {result.message} | {result.elapsed_ms:.1f} ms diagnostic wall', flush=True)
                    if result.overlay is not None:
                        result_view = panel(result.overlay, [f'Solved snapshot {count} - not a live overlay'])
                    else:
                        result_view = panel(blank, [f'Sample {count}: no overlay; see solver.log'])
                    if result.returncode != 0:
                        exit_code = 1
                except Exception as exc:
                    status = f'Sample {count} failed; see terminal'
                    print(f'{status}: {exc}', file=sys.stderr, flush=True)
                    result_view = panel(blank, [status])
                    exit_code = 1
                pending = None
                next_at = now + args.interval
                if args.samples and completed >= args.samples:
                    finish_at = now + args.hold
            if finish_at is not None and now >= finish_at:
                break
            if pending is not None:
                countdown = 'Solving frozen sample; live preview continues'
            elif finish_at is not None:
                countdown = f'Finished. Closing in {max(0, finish_at-now):.1f}s'
            else:
                countdown = f'Next capture in {max(0, next_at-now):.1f}s | S optional | Q/ESC exit'
            cv2.imshow(preview_name, panel(frame, [f'Camera {frame.shape[1]}x{frame.shape[0]} | samples {completed}/{args.samples or "unlimited"}', countdown, status]))
            cv2.imshow(result_name, result_view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break
            if pending is None and finish_at is None and (now >= next_at or key in (ord('s'), ord('S'))):
                count += 1
                sample_dir = run / f'sample_{count:03d}'
                pending = executor.submit(solve_snapshot, frame.copy(), args.words, sample_dir, args.timeout)
                status = f'Solving sample {count}'
                # Avoid showing an older successful overlay as this sample's result.
                result_view = panel(blank, [status])
    except KeyboardInterrupt:
        print('Stopped by user', flush=True)
    except (RuntimeError, cv2.error) as exc:
        print(f'Camera diagnostic error: {exc}', file=sys.stderr, flush=True)
        exit_code = 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
        # A running solve is allowed to finish so its evidence is not corrupted.
        executor.shutdown(wait=True)
        if pending is not None:
            try:
                result = pending.result()
                print(f'Last sample: {result.directory} | {result.message}', flush=True)
            except Exception as exc:
                print(f'Last sample failed: {exc}', file=sys.stderr, flush=True)
    print(f'Finished. Evidence: {run}', flush=True)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
