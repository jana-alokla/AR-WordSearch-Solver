"""Unified image, image-directory, video, and webcam input.

No machine learning and no OCR are used.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class VideoSource:
    """Provide an OpenCV BGR frame via the same read() interface for any source.

    Supported sources: camera index ('0'), video file, single image, image folder.
    An image stays on screen, and a folder rotates through photos automatically.
    """

    def __init__(self, source: str, width: int = 1280, height: int = 720,
                 image_hold_sec: float = 2.0) -> None:
        self.path = Path(source)
        self.capture: Optional[cv2.VideoCapture] = None
        self.images: list[Path] = []
        self.image_index = 0
        self.image_hold_sec = image_hold_sec
        self.next_change = 0.0
        self.cached_image: Optional[np.ndarray] = None
        self.mode: str

        if source.isdecimal():
            self.mode = "camera"
            self.capture = cv2.VideoCapture(int(source))
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        elif self.path.is_dir():
            self.mode = "directory"
            self.images = sorted(
                p for p in self.path.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not self.images:
                raise ValueError(f"No supported images in folder: {self.path}")
        elif self.path.is_file() and self.path.suffix.lower() in IMAGE_EXTENSIONS:
            self.mode = "image"
            self.images = [self.path]
        elif self.path.is_file():
            self.mode = "video"
            self.capture = cv2.VideoCapture(str(self.path))
        else:
            raise FileNotFoundError(f"Source not found: {source}")

        if self.capture is not None and not self.capture.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if self.capture is not None:
            return self.capture.read()
        now = time.perf_counter()
        if self.cached_image is None or (self.mode == "directory" and now >= self.next_change):
            filename = self.images[self.image_index]
            image = cv2.imread(str(filename), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Could not decode image: {filename}")
            self.cached_image = image
            if self.mode == "directory":
                self.image_index = (self.image_index + 1) % len(self.images)
                self.next_change = now + self.image_hold_sec
        # Copy to ensure drawing overlays never changes the source image.
        return True, self.cached_image.copy()

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *args: object) -> None:
        self.release()
