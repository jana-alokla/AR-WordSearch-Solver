"""Independent T2.2 runner: detect, refine, warp, and save images + matrices."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np

from .sources import VideoSource
from .preprocessing import process_frame
from .grid_detection import detect_grid
from .perspective import warp_grid, transform_points


def inspect_frame(frame, detect_width=640):
    prep = process_frame(frame, detect_max_width=detect_width)
    start = time.perf_counter()
    corners = detect_grid(prep.downscaled, frame.shape)
    detect_ms = (time.perf_counter()-start)*1000
    start = time.perf_counter()
    result = warp_grid(frame, corners) if corners is not None else None
    warp_ms = (time.perf_counter()-start)*1000 if result is not None else 0.
    canvas = frame.copy()
    meta = {'grid_found': result is not None, 'frame_size_wh': [frame.shape[1], frame.shape[0]],
            'detection_ms': detect_ms, 'warp_ms': warp_ms}
    msg = f'NO GRID | detection: {detect_ms:.1f} ms'
    if result is not None:
        r = result
        coarse = np.rint(r.ordered_corners).astype(np.int32)
        refined = np.rint(r.refined_corners).astype(np.int32)
        cv2.polylines(canvas, [refined], True, (0, 210, 0), 2)
        for i, (a, b) in enumerate(zip(coarse, refined)):
            cv2.circle(canvas, tuple(a), 6, (0, 150, 255), 1)
            cv2.circle(canvas, tuple(b), 3, (0, 0, 255), -1)
            cv2.putText(canvas, str(i), tuple(b+[7, -5]), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 255), 2)
        h, w = r.warped_grid.shape[:2]
        dst = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
        back = transform_points(dst, r.inverse_homography)
        err = float(np.max(np.linalg.norm(back-r.refined_corners, axis=1)))
        meta.update(ordered_corners=r.ordered_corners.tolist(), refined_corners=r.refined_corners.tolist(),
                    refined_mask=r.refined_mask.tolist(),
                    corner_shift_px=np.linalg.norm(r.refined_corners-r.ordered_corners,axis=1).tolist(),
                    warped_size_wh=[w,h], homography=r.homography.tolist(),
                    inverse_homography=r.inverse_homography.tolist(),
                    max_corner_roundtrip_error_px=err)
        msg = f'GRID FOUND | warp: {w}x{h} | detection: {detect_ms:.1f} ms | T2.2: {warp_ms:.1f} ms'
    return canvas, result, meta, msg


def save_result(out, frame, canvas, result, meta, msg):
    out.mkdir(parents=True, exist_ok=True)
    stem = f'perspective_{time.time_ns()}'
    def save(suffix, image):
        p = out / (stem+suffix+'.png')
        if not cv2.imwrite(str(p), image):
            raise IOError(f'Cannot write {p}')
        print(f'Saved: {p}')
    print(msg)
    save('_original', frame)
    save('_corners', canvas)
    if result is not None:
        save('_warped', result.warped_grid)
    path = out / (stem+'_metadata.json')
    path.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Saved: {path}')


def fit(img, width, height=800):
    h,w = img.shape[:2]
    scale = min(1.,width/w,height/h)
    return cv2.resize(img,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA) if scale<1 else img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='0')
    parser.add_argument('--detect-width',type=int,default=640)
    parser.add_argument('--display-width',type=int,default=850)
    parser.add_argument('--out',default='experiments/t2_perspective')
    parser.add_argument('--no-gui',action='store_true')
    args = parser.parse_args()
    if min(args.detect_width,args.display_width)<1:
        parser.error('Widths must be positive')
    try:
        with VideoSource(args.source) as source:
            cached=None
            while True:
                ok,frame=source.read()
                if not ok or frame is None:
                    break
                if cached is None or source.mode!='image':
                    cached=inspect_frame(frame,args.detect_width)
                canvas,r,meta,msg=cached
                if args.no_gui:
                    save_result(Path(args.out),frame,canvas,r,meta,msg)
                    break
                shown=fit(canvas,args.display_width)
                band=np.full((50,shown.shape[1],3),25,np.uint8)
                cv2.putText(band,msg,(5,18),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
                cv2.putText(band,'S: save | Q/Esc: quit',(5,39),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow('T2.2 - Corners',np.vstack([band,shown]))
                if r is not None:
                    cv2.imshow('T2.2 - Warped grid',fit(r.warped_grid,args.display_width))
                else:
                    # Do not keep a stale warp when the grid disappears.
                    cv2.imshow('T2.2 - Warped grid',np.full((180,320,3),245,np.uint8))
                key=cv2.waitKey(20)&255
                if key in (ord('q'),27):
                    break
                if key==ord('s'):
                    save_result(Path(args.out),frame,canvas,r,meta,msg)
    finally:
        if not args.no_gui:
            cv2.destroyAllWindows()


if __name__=='__main__':
    main()
