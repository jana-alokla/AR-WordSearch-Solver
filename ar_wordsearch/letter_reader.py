"""T3.1: upright letter recognition using normalized cross-correlation only."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .templates import ALPHABET, Glyph, generate_templates, normalize_glyph
from .cell_map import CellMap

@dataclass(frozen=True)
class Candidate:
    letter: str
    score: float  # NCC mapped to [0,1]; not a probability

@dataclass(frozen=True)
class LetterReading:
    letter: str
    confidence: float
    candidates: tuple[Candidate,...]


def _unit_rows(a: np.ndarray) -> np.ndarray:
    a=a.astype(np.float32)
    a=a-a.mean(axis=1,keepdims=True)
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)

class LetterReader:
    def __init__(self):
        self.templates=generate_templates()
        self._bank=_unit_rows(np.stack([t.glyph.image.ravel() for t in self.templates]))
        self._indices={l:np.array([i for i,t in enumerate(self.templates) if t.letter==l]) for l in ALPHABET}

    def read_glyphs(self, glyphs: list[Glyph | None]) -> list[LetterReading]:
        result=[LetterReading('?',0.,()) for _ in glyphs]
        valid=[i for i,g in enumerate(glyphs) if g is not None]
        if not valid:
            return result
        vectors=_unit_rows(np.stack([glyphs[i].image.ravel() for i in valid]))
        # NCC at zero displacement: same-size centered images. Vectorized
        # equivalent of cv2.matchTemplate(..., TM_CCOEFF_NORMED).
        ncc=np.clip(vectors @ self._bank.T,-1,1)
        scores=np.column_stack([ncc[:,idx].max(axis=1) for idx in self._indices.values()])
        for j,i in enumerate(valid):
            order=np.argsort(-scores[j],kind='stable')[:3]
            candidates=tuple(Candidate(ALPHABET[k],float((scores[j,k]+1)/2)) for k in order)
            result[i]=LetterReading(candidates[0].letter,candidates[0].score,candidates)
        return result

    def read(self,crop: np.ndarray) -> LetterReading:
        return self.read_glyphs([normalize_glyph(crop)])[0]

    def read_grid(self,cmap: CellMap) -> tuple[tuple[LetterReading,...],...]:
        glyphs=[normalize_glyph(cmap.crop(r,c)) for r in range(cmap.rows) for c in range(cmap.cols)]
        readings=self.read_glyphs(glyphs)
        return tuple(tuple(readings[r*cmap.cols:(r+1)*cmap.cols]) for r in range(cmap.rows))
