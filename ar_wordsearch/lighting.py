"""Classical illumination normalization for the rectified recognition input."""
from __future__ import annotations

import cv2
import numpy as np

from .preprocessing import apply_clahe

LIGHTING_METHODS = ("none", "clahe", "background", "adaptive")


def tracking_texture(frame: np.ndarray) -> np.ndarray:
    """Center local print contrast at mid-gray for brightness-stable optical flow."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.addWeighted(gray, 1, cv2.blur(gray, (31, 31)), -1, 128)


def normalize_recognition_image(
    image: np.ndarray,
    method: str = "none",
    *,
    background_sigma_fraction: float = 0.12,
    adaptive_block_size: int = 31,
    adaptive_c: float = 11.0,
) -> np.ndarray:
    """Prepare a grayscale recognition grid without changing the source image.

    Apply this to a rectified board image immediately before cell crops and
    ``normalize_glyph``. ``background`` divides by a broad Gaussian estimate
    and rescales to the estimate's median; ``clahe`` reuses the T1 operation;
    ``adaptive`` returns a binary image that the existing glyph normalizer can
    consume. These are experimental alternatives, not T1/T3 behavior changes.
    """
    if method not in LIGHTING_METHODS:
        raise ValueError(f"Unknown lighting method: {method}")
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim not in (2, 3) or image.size == 0
            or min(image.shape[:2]) < 8
            or (image.ndim == 3 and image.shape[2] != 3)):
        raise ValueError("Expected a nonempty uint8 grayscale or BGR recognition image")
    if (not np.isfinite(background_sigma_fraction)
            or background_sigma_fraction <= 0):
        raise ValueError("background_sigma_fraction must be positive and finite")
    if (type(adaptive_block_size) is not int or adaptive_block_size < 3
            or adaptive_block_size % 2 == 0):
        raise ValueError("adaptive_block_size must be an odd integer of at least 3")
    if not np.isfinite(adaptive_c):
        raise ValueError("adaptive_c must be finite")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if method == "none":
        return gray.copy()
    if method == "clahe":
        return apply_clahe(gray)
    if method == "background":
        height, width = gray.shape
        scale = 8
        small_size = (max(8, width // scale), max(8, height // scale))
        small = cv2.resize(gray, small_size, interpolation=cv2.INTER_AREA)
        sigma = max(1.0, min(small.shape) * background_sigma_fraction)
        small_background = cv2.GaussianBlur(
            small, (0, 0), sigmaX=sigma, sigmaY=sigma,
            borderType=cv2.BORDER_REPLICATE,
        )
        background = cv2.resize(
            small_background, (width, height), interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)
        reference = float(np.median(background))
        normalized = gray.astype(np.float32) * reference / np.maximum(background, 1.0)
        return np.uint8(np.clip(normalized, 0, 255))

    block_size = min(adaptive_block_size, min(gray.shape) | 1)
    if block_size % 2 == 0:
        block_size -= 1
    if block_size < 3:
        raise ValueError("Recognition image is too small for adaptive thresholding")
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        adaptive_c,
    )
