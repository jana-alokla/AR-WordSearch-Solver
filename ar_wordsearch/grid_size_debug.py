"""T2.3 runner: save detected dimensions, square cells and ink projections."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np

from .sources import VideoSource
from .perspective_debug import inspect_frame, fit
from .grid_size import rectify_square_cells


def draw_profiles(result):
    """Plot actual projection profiles with inferred cell boundaries."""
    canvas = np.full((400, 720, 3), 255, np.uint8)
    for i, (name, est) in enumerate((('Columns', result.col_estimate), ('Rows', result.row_estimate))):
        x0, x1 = 30, 690
        y0, y1 = 35+i*200, 175+i*200
        cv2.putText(canvas, f'{name}: {est.count} | score {est.score:.3f}', (x0,y0-12), cv2.FONT_HERSHEY_SIMPLEX,.65,(30,30,30),1,cv2.LINE_AA)
        for k in range(est.count+1):
            x=round(x0+(x1-x0)*k/est.count)
            cv2.line(canvas,(x,y0),(x,y1),(0,170,255),1)
        p=est.profile
        points=np.column_stack([np.linspace(x0,x1,len(p)),y1-(y1-y0)*p/max(1,p.max())]).round().astype(np.int32)
        cv2.polylines(canvas,[points],False,(190,85,20),2,cv2.LINE_AA)
    return canvas


def inspect_size(frame, detect_width=640, cell_size=None):
    canvas, provisional, meta, _ = inspect_frame(frame, detect_width)
    start=time.perf_counter()
    r=rectify_square_cells(frame, provisional, cell_size) if provisional is not None else None
    ms=(time.perf_counter()-start)*1000
    meta.update(size_found=r is not None, size_ms=ms)
    msg='NO GRID' if provisional is None else 'GRID SIZE UNCERTAIN'
    if r is not None:
        h,w=r.warped_grid.shape[:2]
        meta.update(rows=r.rows, cols=r.cols, cell_size_px=r.cell_size,
                    provisional_homography=meta['homography'],
                    provisional_inverse_homography=meta['inverse_homography'],
                    provisional_warped_size_wh=meta['warped_size_wh'],
                    warped_size_wh=[w,h], homography=r.homography.tolist(),
                    inverse_homography=r.inverse_homography.tolist(),
                    row_scores=r.row_estimate.scores, column_scores=r.col_estimate.scores,
                    row_margin=r.row_estimate.margin, column_margin=r.col_estimate.margin,
                    occupancy=r.occupancy)
        msg=f'GRID {r.rows}x{r.cols} | cell {r.cell_size}px | warp {w}x{h} | T2.3 {ms:.1f} ms'
    return canvas,r,meta,msg


def cell_preview(r):
    image=r.warped_grid.copy()
    h,w=image.shape[:2]
    for x in range(r.cell_size,w,r.cell_size):
        cv2.line(image,(x,0),(x,h-1),(0,170,255),1)
    for y in range(r.cell_size,h,r.cell_size):
        cv2.line(image,(0,y),(w-1,y),(0,170,255),1)
    return image


def save(out, frame, canvas, r, meta, msg):
    out.mkdir(parents=True,exist_ok=True)
    stem=f'grid_size_{time.time_ns()}'
    images={'original':frame,'corners':canvas}
    if r is not None:
        images.update(warped=r.warped_grid, cells=cell_preview(r), profiles=draw_profiles(r), ink=r.ink_mask*255)
    print(msg)
    for suffix,image in images.items():
        path=out/f'{stem}_{suffix}.png'
        if not cv2.imwrite(str(path),image):
            raise IOError(f'Cannot write {path}')
        print(f'Saved: {path}')
    path=out/f'{stem}_metadata.json'
    path.write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8')
    print(f'Saved: {path}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='0')
    p.add_argument('--display-width',type=int,default=850)
    p.add_argument('--detect-width',type=int,default=640)
    p.add_argument('--cell-size',type=int,default=None)
    p.add_argument('--out',default='experiments/t2_grid_size')
    p.add_argument('--no-gui',action='store_true')
    args=p.parse_args()
    if min(args.display_width,args.detect_width)<1 or (args.cell_size is not None and not 8<=args.cell_size<=256):
        p.error('Positive widths required; cell-size must be 8..256')
    try:
        with VideoSource(args.source) as source:
            cached=None
            while True:
                ok,frame=source.read()
                if not ok or frame is None: break
                if cached is None or source.mode!='image':
                    cached=inspect_size(frame,args.detect_width,args.cell_size)
                canvas,r,meta,msg=cached
                if args.no_gui:
                    save(Path(args.out),frame,canvas,r,meta,msg)
                    break
                shown=fit(canvas,args.display_width)
                band=np.full((50,shown.shape[1],3),25,np.uint8)
                cv2.putText(band,msg,(5,18),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
                cv2.putText(band,'S: save | Q/Esc: quit',(5,39),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow('T2.3 - Detection',np.vstack([band,shown]))
                empty=np.full((180,320,3),245,np.uint8)
                cv2.imshow('T2.3 - Square cells',fit(cell_preview(r),args.display_width) if r else empty)
                cv2.imshow('T2.3 - Profiles',fit(draw_profiles(r),args.display_width) if r else empty)
                key=cv2.waitKey(20)&255
                if key in (ord('q'),27): break
                if key==ord('s'): save(Path(args.out),frame,canvas,r,meta,msg)
    finally:
        if not args.no_gui: cv2.destroyAllWindows()


if __name__=='__main__':
    main()
