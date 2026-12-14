"""T3.1: deterministic glyph templates and connected-component normalization."""
from __future__ import annotations
from dataclasses import dataclass
import string
import cv2
import numpy as np

ALPHABET = string.ascii_uppercase
SIZE = 40
FONTS = {
    'simplex': cv2.FONT_HERSHEY_SIMPLEX,
    'duplex': cv2.FONT_HERSHEY_DUPLEX,
    'complex': cv2.FONT_HERSHEY_COMPLEX,
    'triplex': cv2.FONT_HERSHEY_TRIPLEX,
}

@dataclass(frozen=True)
class Glyph:
    image: np.ndarray  # white foreground, black background, 40x40
    aspect_ratio: float


def normalize_glyph(crop: np.ndarray) -> Glyph | None:
    """Dark printed letter on light background; retain the main ink component.

    Return None for empty/low-contrast or implausible cells. This is a
    preliminary upright Latin-letter reader, not an occlusion detector.
    """
    if crop is None or crop.dtype != np.uint8 or crop.ndim not in (2,3) or min(crop.shape[:2]) < 8:
        return None
    if crop.ndim == 3 and crop.shape[2] != 3:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h,w = gray.shape
    my,mx = max(1,round(h*.06)),max(1,round(w*.06))
    gray = gray[my:h-my,mx:w-mx]
    if int(gray.max())-int(gray.min()) < 15:
        return None
    _,ink = cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    n,labels,stats,centroids = cv2.connectedComponentsWithStats(ink,connectivity=8)
    h,w = gray.shape
    choices=[]
    for i in range(1,n):
        x,y,bw,bh,area = map(int,stats[i])
        cx,cy=centroids[i]
        if area < max(4,.008*h*w) or area > .65*h*w or bh < .23*h or bw < 2:
            continue
        # Reject frame/grid rules that span the entire crop.
        if bw >= .96*w or bh >= .96*h:
            continue
        distance=((cx-(w-1)/2)/w)**2+((cy-(h-1)/2)/h)**2
        choices.append((area/(1+8*distance),i))
    if not choices:
        return None
    i=max(choices)[1]
    x,y,bw,bh,_=map(int,stats[i])
    mask=(labels[y:y+bh,x:x+bw]==i).astype(np.uint8)*255
    scale=(SIZE-8)/max(bw,bh)
    nw,nh=max(1,round(bw*scale)),max(1,round(bh*scale))
    patch=cv2.resize(mask,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    out=np.zeros((SIZE,SIZE),np.uint8)
    x0,y0=(SIZE-nw)//2,(SIZE-nh)//2
    out[y0:y0+nh,x0:x0+nw]=patch
    return Glyph(out,bw/bh)

@dataclass(frozen=True)
class Template:
    letter: str
    font: str
    thickness: int
    glyph: Glyph


def generate_templates() -> tuple[Template,...]:
    """26 letters x 4 distinct Hershey fonts x 3 stroke widths = 312."""
    result=[]
    for font_name,font in FONTS.items():
        for thickness in (3,5,7):
            for letter in ALPHABET:
                canvas=np.full((120,120),255,np.uint8)
                (w,h),base=cv2.getTextSize(letter,font,2.4,thickness)
                cv2.putText(canvas,letter,((120-w)//2,(120+h)//2),font,2.4,0,thickness,cv2.LINE_AA)
                glyph=normalize_glyph(canvas)
                if glyph is None:
                    raise RuntimeError(f'Cannot normalize {letter}/{font_name}/{thickness}')
                result.append(Template(letter,font_name,thickness,glyph))
    return tuple(result)


def template_sheet(templates: tuple[Template,...]) -> np.ndarray:
    """Show one stroke variant per font; labels are not part of templates."""
    sheet=np.full((4*64+32,26*42+90),255,np.uint8)
    for c,letter in enumerate(ALPHABET):
        cv2.putText(sheet,letter,(98+c*42,20),cv2.FONT_HERSHEY_SIMPLEX,.45,0,1,cv2.LINE_AA)
    for r,font in enumerate(FONTS):
        y=32+r*64
        cv2.putText(sheet,font,(3,y+24),cv2.FONT_HERSHEY_SIMPLEX,.42,0,1,cv2.LINE_AA)
        for c,letter in enumerate(ALPHABET):
            t=next(t for t in templates if t.font==font and t.letter==letter and t.thickness==5)
            sheet[y:y+SIZE,90+c*42:90+c*42+SIZE]=255-t.glyph.image
    return sheet
