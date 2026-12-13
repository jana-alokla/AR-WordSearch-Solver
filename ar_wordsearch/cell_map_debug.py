"""T2.4 debug runner: select a cell, show neighbors, export geometry."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import cv2
import numpy as np
from .sources import VideoSource
from .grid_size_debug import inspect_size, cell_preview
from .perspective_debug import fit
from .cell_map import build_cell_map


def inspect_cells(frame, detect_width=640, cell_size=None):
    canvas,grid,meta,msg = inspect_size(frame,detect_width,cell_size)
    start = time.perf_counter()
    cmap = build_cell_map(grid) if grid is not None else None
    ms = (time.perf_counter()-start)*1000
    meta.update(cell_map_found=cmap is not None, cell_map_ms=ms)
    if cmap is not None:
        msg = f'GRID {cmap.rows}x{cmap.cols} | {len(cmap.cells)} cells | T2.4 {ms:.2f} ms'
    return canvas,grid,cmap,meta,msg


def draw_selection(canvas, grid, cmap, selected):
    original=canvas.copy()
    warped=cell_preview(grid)
    chosen=cmap.cells[selected]
    for key in (*chosen.neighbors,selected):
        cell=cmap.cells[key]
        color=(0,140,255) if key==selected else (255,120,0)
        x0,y0,x1,y1=cell.bounds
        cv2.rectangle(warped,(x0+1,y0+1),(x1-2,y1-2),color,2)
        p=tuple(np.rint(cell.center_grid).astype(int))
        q=tuple(np.rint(cell.center_frame).astype(int))
        cv2.circle(warped,p,max(2,cmap.cell_size//14),color,-1)
        cv2.circle(original,q,max(3,min(original.shape[:2])//180),color,-1)
        if key!=selected:
            cv2.line(original,tuple(np.rint(chosen.center_frame).astype(int)),q,color,1,cv2.LINE_AA)
    return original,warped


def save(out,frame,canvas,grid,cmap,meta,msg,selected):
    out.mkdir(parents=True,exist_ok=True)
    stem=f'cell_map_{time.time_ns()}'
    images={'original':frame,'corners':canvas}
    data=dict(meta,index_base=0,coordinate_order='x,y',bounds_end='exclusive')
    if cmap is not None:
        orig,warped=draw_selection(canvas,grid,cmap,selected)
        images.update(warped=cmap.warped_grid, neighbors_grid=warped, neighbors_frame=orig, selected_crop=cmap.crop(*selected))
        data.update(selected=list(selected),cells=[asdict(c) for c in cmap.cells.values()],
                    neighbor_count=len(cmap.cells[selected].neighbors))
    print(msg)
    for suffix,img in images.items():
        p=out/f'{stem}_{suffix}.png'
        if not cv2.imwrite(str(p),img): raise IOError(f'Cannot write {p}')
        print(f'Saved: {p}')
    p=out/f'{stem}_metadata.json'
    p.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    print(f'Saved: {p}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='0')
    p.add_argument('--display-width',type=int,default=850)
    p.add_argument('--detect-width',type=int,default=640)
    p.add_argument('--cell-size',type=int,default=None)
    p.add_argument('--row',type=int,default=None)
    p.add_argument('--col',type=int,default=None)
    p.add_argument('--out',default='experiments/t2_cell_map')
    p.add_argument('--no-gui',action='store_true')
    a=p.parse_args()
    if min(a.display_width,a.detect_width)<1 or (a.cell_size is not None and not 8<=a.cell_size<=256): p.error('Invalid width or cell size')
    if any(v is not None and v<0 for v in (a.row,a.col)): p.error('Row/col must be zero-based nonnegative')
    selection=None
    display={'map':None,'shape':None}
    def click(event,x,y,flags,param):
        nonlocal selection
        m=display['map']; shape=display['shape']
        if event==cv2.EVENT_LBUTTONDOWN and m is not None and shape is not None:
            h,w=shape
            selection=(min(m.rows-1,y*m.rows//h),min(m.cols-1,x*m.cols//w))
    try:
        with VideoSource(a.source) as source:
            cached=None
            if not a.no_gui:
                cv2.namedWindow('T2.4 - Neighbors grid',cv2.WINDOW_AUTOSIZE)
                cv2.setMouseCallback('T2.4 - Neighbors grid',click)
            while True:
                ok,frame=source.read()
                if not ok or frame is None: break
                if cached is None or source.mode!='image': cached=inspect_cells(frame,a.detect_width,a.cell_size)
                canvas,grid,cmap,meta,msg=cached
                if cmap is not None:
                    if selection is None:
                        selection=(a.row if a.row is not None else cmap.rows//2,a.col if a.col is not None else cmap.cols//2)
                        if selection not in cmap.cells: p.error('Selected row/col outside detected grid')
                    selection=(min(selection[0],cmap.rows-1),min(selection[1],cmap.cols-1))
                    msg+=f' | ({selection[0]},{selection[1]}) neighbors: {len(cmap.cells[selection].neighbors)}'
                if a.no_gui:
                    save(Path(a.out),frame,canvas,grid,cmap,meta,msg,selection)
                    break
                if cmap is not None:
                    orig,warped=draw_selection(canvas,grid,cmap,selection)
                    small=fit(warped,a.display_width)
                    display.update(map=cmap,shape=small.shape[:2])
                else:
                    orig=canvas; small=np.full((180,320,3),245,np.uint8)
                    display.update(map=None,shape=None)
                shown=fit(orig,a.display_width)
                band=np.full((50,shown.shape[1],3),25,np.uint8)
                cv2.putText(band,msg,(5,18),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
                cv2.putText(band,'Click cell | S: save | Q/Esc: quit',(5,39),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow('T2.4 - Original',np.vstack([band,shown]))
                cv2.imshow('T2.4 - Neighbors grid',small)
                key=cv2.waitKey(20)&255
                if key in (ord('q'),27): break
                if key==ord('s'): save(Path(a.out),frame,canvas,grid,cmap,meta,msg,selection)
    finally:
        if not a.no_gui: cv2.destroyAllWindows()

if __name__=='__main__': main()
