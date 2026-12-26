"""T1: classical image preprocessing, blur indication, and experiment metrics."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

FILTERS = ("none", "gaussian", "median", "bilateral")
THRESHOLDS = ("otsu", "adaptive")


@dataclass
class PreprocessResult:
    # Keep the original grayscale frame for measurements and later letter reading.
    gray: np.ndarray
    # Contrast-enhanced grayscale frame (same as gray when CLAHE is disabled).
    enhanced: np.ndarray
    filtered: np.ndarray
    binary: np.ndarray
    # A separate, smaller image for the future T2 grid-detection stage.
    downscaled: np.ndarray
    blur_score: float
    times_ms: dict[str, float]


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0,
                tile_grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Improve local contrast using classical CLAHE (no trained model)."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("CLAHE expects an 8-bit grayscale image")
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=tuple(map(int, tile_grid_size)),
    )
    return clahe.apply(gray)


def apply_filter(gray: np.ndarray, name: str) -> np.ndarray:
    """Apply one of the classical denoising filters."""
    if name == "none":
        return gray.copy()
    if name == "gaussian":
        return cv2.GaussianBlur(gray, (5, 5), sigmaX=1.0)
    if name == "median":
        return cv2.medianBlur(gray, 5)
    if name == "bilateral":
        return cv2.bilateralFilter(gray, d=5, sigmaColor=45, sigmaSpace=45)
    raise ValueError(f"Unknown filter: {name}; choose from {FILTERS}")


def apply_threshold(gray: np.ndarray, name: str) -> np.ndarray:
    if name == "otsu":
        _, result = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return result
    if name == "adaptive":
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, blockSize=31, C=11
        )
    raise ValueError(f"Unknown threshold: {name}; choose from {THRESHOLDS}")


def laplacian_variance(gray: np.ndarray) -> float:
    """Return a classical sharpness indicator; lower often means more blur."""
    if gray.ndim != 2:
        raise ValueError("Blur score expects a grayscale image")
    if gray.dtype == np.uint8:
        # A four-neighbor Laplacian of 8-bit pixels fits in signed 16 bits.
        _, deviation = cv2.meanStdDev(cv2.Laplacian(gray, cv2.CV_16S))
        return float(deviation[0, 0] ** 2)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_blurry(gray: np.ndarray, threshold: float = 100.0) -> bool:
    """Heuristic blur flag. Calibrate threshold for the camera and grid ROI."""
    return laplacian_variance(gray) < float(threshold)


def process_frame(frame: np.ndarray, filter_name: str = "gaussian",
                  threshold_name: str = "adaptive", detect_max_width: int = 640,
                  clahe: bool = False) -> PreprocessResult:
    """Preprocess one BGR frame while retaining full-resolution grayscale data."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a BGR color frame (height x width x 3)")
    if detect_max_width <= 0:
        raise ValueError("detect_max_width must be positive")

    t0 = time.perf_counter()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    t1 = time.perf_counter()

    blur_score = laplacian_variance(gray)
    t2 = time.perf_counter()

    enhanced = apply_clahe(gray) if clahe else gray.copy()
    t3 = time.perf_counter()

    filtered = apply_filter(enhanced, filter_name)
    t4 = time.perf_counter()

    binary = apply_threshold(filtered, threshold_name)
    t5 = time.perf_counter()

    ratio = min(1.0, detect_max_width / frame.shape[1])
    downscaled = (
        cv2.resize(enhanced, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        if ratio < 1.0 else enhanced.copy()
    )
    t6 = time.perf_counter()

    return PreprocessResult(
        gray=gray,
        enhanced=enhanced,
        filtered=filtered,
        binary=binary,
        downscaled=downscaled,
        blur_score=blur_score,
        times_ms={
            "gray_ms": (t1 - t0) * 1e3,
            "blur_ms": (t2 - t1) * 1e3,
            "clahe_ms": (t3 - t2) * 1e3,
            "filter_ms": (t4 - t3) * 1e3,
            "threshold_ms": (t5 - t4) * 1e3,
            "downscale_ms": (t6 - t5) * 1e3,
            "preprocess_ms": (t6 - t0) * 1e3,
        },
    )


def psnr(reference: np.ndarray, actual: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio; compare to a known clean reference."""
    if reference.shape != actual.shape:
        raise ValueError("PSNR images need the same shape")
    mse = float(np.mean((reference.astype(np.float32) - actual.astype(np.float32)) ** 2))
    return math.inf if mse == 0 else 10 * math.log10((255.0 ** 2) / mse)


def apply_motion_blur(gray: np.ndarray, kernel_size: int = 11) -> np.ndarray:
    """Simulate horizontal motion blur with a normalized line kernel."""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    if kernel_size == 1:
        return gray.copy()
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    return cv2.filter2D(gray, -1, kernel)


def corrupt_image(gray: np.ndarray, kind: str,
                  rng: np.random.Generator) -> np.ndarray:
    """Create repeatable synthetic degradations against a clean reference."""
    if kind == "gaussian_noise":
        noisy = gray.astype(np.float32) + rng.normal(0, 18, size=gray.shape)
        return np.uint8(np.clip(noisy, 0, 255))
    if kind == "salt_pepper":
        noisy = gray.copy()
        r = rng.random(gray.shape)
        noisy[r < 0.015] = 0
        noisy[(r >= 0.015) & (r < 0.03)] = 255
        return noisy
    if kind == "motion_blur":
        return apply_motion_blur(gray, kernel_size=11)
    if kind == "uneven_light":
        h, w = gray.shape
        gradient = np.linspace(0.48, 1.0, w, dtype=np.float32)
        return np.uint8(np.clip(gray.astype(np.float32) * gradient[np.newaxis, :], 0, 255))
    raise ValueError(f"Unknown corruption type: {kind}")
