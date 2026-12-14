"""T3.2: deterministic geometric penalties on template NCC; no training."""
from dataclasses import dataclass

import cv2
import numpy as np

from .templates import ALPHABET, Glyph
from .letter_reader import LetterReader, LetterReading, Candidate, _unit_rows


@dataclass(frozen=True)
class ShapeFeatures:
    holes: int
    aspect_ratio: float


def shape_features(glyph: Glyph) -> ShapeFeatures:
    """Extract simple geometric features from a normalized glyph."""
    mask = (glyph.image >= 128).astype(np.uint8)
    contours, hierarchy = cv2.findContours(
        mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    holes = 0 if hierarchy is None else sum(
        int(hierarchy[0, i, 3]) >= 0 and cv2.contourArea(contour) >= 3
        for i, contour in enumerate(contours)
    )
    return ShapeFeatures(holes, float(glyph.aspect_ratio))


class FeatureLetterReader(LetterReader):
    """Template NCC reader with optional geometric penalties.

    The default configuration uses hole count only. Aspect-ratio weighting
    is disabled by default because the current evaluation showed that it
    reduced accuracy on the available examples.

    Weights are deterministic, hand-selected penalties, not trained values.
    Confidence remains a similarity score, not a probability.
    """

    def __init__(
        self,
        hole_weight: float = 0.05,
        aspect_weight: float = 0.0,
    ):
        if not (0 <= hole_weight <= 1):
            raise ValueError("hole_weight must be in [0,1]")
        if not (0 <= aspect_weight <= 1):
            raise ValueError("aspect_weight must be in [0,1]")

        super().__init__()

        self.hole_weight = float(hole_weight)
        self.aspect_weight = float(aspect_weight)

        features = [shape_features(template.glyph) for template in self.templates]
        self._holes = np.array([feature.holes for feature in features])
        self._aspect = np.log(
            np.array([feature.aspect_ratio for feature in features])
        )

    def read_glyphs(
        self, glyphs: list[Glyph | None]
    ) -> list[LetterReading]:
        result = [LetterReading("?", 0.0, ()) for _ in glyphs]
        valid = [i for i, glyph in enumerate(glyphs) if glyph is not None]

        if not valid:
            return result

        vectors = _unit_rows(
            np.stack([glyphs[i].image.ravel() for i in valid])
        )
        scores = (np.clip(vectors @ self._bank.T, -1, 1) + 1) / 2

        features = [shape_features(glyphs[i]) for i in valid]
        holes = np.array([feature.holes for feature in features])[:, None]
        aspect = np.log(
            np.array([feature.aspect_ratio for feature in features])
        )[:, None]

        # Apply each penalty only when its weight is non-zero.
        if self.hole_weight:
            scores -= self.hole_weight * np.minimum(
                np.abs(holes - self._holes), 2
            )

        if self.aspect_weight:
            scores -= self.aspect_weight * np.minimum(
                np.abs(aspect - self._aspect), 1
            )

        scores = np.clip(scores, 0, 1)

        pooled = np.column_stack([
            scores[:, indices].max(axis=1)
            for indices in self._indices.values()
        ])

        for j, i in enumerate(valid):
            order = np.argsort(-pooled[j], kind="stable")[:3]
            candidates = tuple(
                Candidate(ALPHABET[k], float(pooled[j, k]))
                for k in order
            )
            result[i] = LetterReading(
                candidates[0].letter,
                candidates[0].score,
                candidates,
            )

        return result
