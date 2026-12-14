"""T3.1 debug runner: upright image -> letter matrix and ranked alternatives."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import cv2
import numpy as np
from .cell_map_debug import inspect_cells
from .letter_reader import LetterReader
from .templates import template_sheet
from .perspective_debug import fit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',help='Path to an upright still image')
    p.add_argument('--templates-only',action='store_true')
    p.add_argument('--out',default='experiments/t3_letter_reader')
    p.add_argument('--no-gui',action='store_true')
    p.add_argument('--display-width',type=int,default=850)
    args=p.parse_args()
    if not args.templates_only and not args.source:
        p.error('Provide --source or --templates-only')
    if args.display_width<1: p.error('Display width must be positive')
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    reader=LetterReader()
    def save(name,img):
        path=out/name
        if not cv2.imwrite(str(path),img): raise IOError(f'Cannot write {path}')
        print(f'Saved: {path}')
    if args.templates_only:
        sheet=template_sheet(reader.templates)
        save('templates.png',sheet)
        print(f'{len(reader.templates)} templates | 26 letters | 4 fonts | 3 thicknesses')
        if not args.no_gui:
            cv2.imshow('T3.1 - Templates',sheet); cv2.waitKey(0); cv2.destroyAllWindows()
        return
    frame=cv2.imread(args.source)
    if frame is None: p.error(f'Cannot read {args.source}')
    _,_,cmap,meta,msg=inspect_cells(frame)
    if cmap is None:
        print(msg)
        (out/'reading.json').write_text(json.dumps({'status':'NO GRID','t2':meta},indent=2,allow_nan=False),encoding='utf-8')
        return
    start=time.perf_counter(); readings=reader.read_grid(cmap); ms=(time.perf_counter()-start)*1000
    rows=[''.join(x.letter for x in row) for row in readings]
    print(f'GRID {cmap.rows}x{cmap.cols} | T3.1 {ms:.2f} ms | unknown {sum(x.count("?") for x in rows)}')
    print('\n'.join(' '.join(row) for row in rows))
    (out/'matrix.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    (out/'reading.json').write_text(json.dumps({'status':'OK','source':args.source,'rows':cmap.rows,'cols':cmap.cols,'reader_ms':ms,'confidence_definition':'(NCC+1)/2; not probability','matrix':rows,'cells':[[asdict(x) for x in row] for row in readings]},indent=2,allow_nan=False),encoding='utf-8')
    save('warped.png',cmap.warped_grid)
    s=48; pred=np.full((s*cmap.rows,s*cmap.cols,3),255,np.uint8)
    for r,row in enumerate(readings):
        for c,x in enumerate(row):
            cv2.rectangle(pred,(c*s,r*s),((c+1)*s-1,(r+1)*s-1),(215,215,215),1)
            cv2.putText(pred,x.letter,(c*s+13,r*s+28),cv2.FONT_HERSHEY_SIMPLEX,.8,(15,15,15),2,cv2.LINE_AA)
            cv2.putText(pred,f'{x.confidence:.2f}',(c*s+8,r*s+43),cv2.FONT_HERSHEY_SIMPLEX,.34,(100,100,100),1,cv2.LINE_AA)
    save('predictions.png',pred)
    print(f'Saved: {out / "matrix.txt"} and reading.json')
    if not args.no_gui:
        cv2.imshow('T3.1 - Warped grid',fit(cmap.warped_grid,args.display_width))
        cv2.imshow('T3.1 - Predictions',fit(pred,args.display_width))
        cv2.waitKey(0); cv2.destroyAllWindows()

if __name__=='__main__': main()
