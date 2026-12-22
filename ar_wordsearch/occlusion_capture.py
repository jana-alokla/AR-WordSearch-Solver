"""One-frame FI.4.1 diagnostics and camera-free, read-only replay."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from enum import Enum
import json
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from .occlusion import BoardOcclusionDetector, OcclusionConfig


ROOT = Path(__file__).resolve().parents[1] / "diagnostic_captures"


def _json_value(value):
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


class FrameTrace:
    """Hold stage outputs until waitKey. Only C computes summaries and writes."""

    def __init__(self):
        self.images = {}
        self.masks = {}
        self.fit = None
        self.registration = dict(attempted=False, accepted=False, rejection_reason="partial_view",
                                 valid_correspondences=0, inliers=0, quadrants=[], transform=None,
                                 rms_displacement_px=None, reprojection_errors_px=None)
        self.data = {"registration": self.registration}

    def _summarize_fit(self):
        if self.fit is None:
            return
        source, target, motion, mask = self.fit
        h, w = self.images["reference"].shape[:2]
        corners = np.float32([[[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]])
        delta = cv2.perspectiveTransform(corners, motion) - corners
        keep = mask.ravel() != 0
        points = source[keep]
        quadrants = (points[:, 0] >= w / 2) + 2 * (points[:, 1] >= h / 2)
        projected = cv2.perspectiveTransform(source[None], motion)[0]
        errors = np.linalg.norm(projected - target, axis=1)
        self.registration.update(
            transform=motion, inliers=len(points), quadrants=np.unique(quadrants),
            source_xy=source, target_xy=target, inlier_flags=keep, reprojection_errors_px=errors,
            corner_delta_xy=delta[0], max_corner_px=np.linalg.norm(delta, axis=2).max(),
        )
        if len(points):
            self.registration.update(
                rms_displacement_px=np.sqrt(np.mean(np.sum((target[keep] - points)**2, axis=1))),
                rms_reprojection_px=np.sqrt(np.mean(errors[keep]**2)),
            )

    def save(self):
        self._summarize_fit()
        data = self.data
        data["comparison_size_wh"] = self.images["reference"].shape[1::-1]
        data["camera_size_wh"] = self.images["camera"].shape[1::-1]
        data["mask_area_percent"] = {
            name: 100 * cv2.countNonZero(mask) / mask.size for name, mask in self.masks.items()
        }
        metadata = json.dumps(data, indent=2, default=_json_value, allow_nan=False)
        folder = ROOT / f"frame_{data['frame_id']:08d}_{uuid4().hex[:10]}"
        folder.mkdir(parents=True)
        for name, image in {**self.images, **self.masks}.items():
            if name == "delta_y":
                # Preserve the signed, pre-compensation luminance difference.
                image = (image + 255).astype(np.uint16)
            if not cv2.imwrite(str(folder / (name + ".png")), image):
                raise OSError(f"Cannot save {name}")
        # A bundle without this final file is incomplete.
        (folder / "metadata.json").write_text(metadata, encoding="utf-8")
        return folder


def describe(raw, pose, config):
    return dict(
        opencv=cv2.__version__, numpy=np.__version__, config=asdict(config),
        frame_id=raw.frame_id, puzzle_generation=raw.puzzle_generation,
        result_revision=raw.result_revision, rows=raw.canonical_rows, cols=raw.canonical_cols,
        canonical_size_wh=(raw.canonical_board_width_px, raw.canonical_board_height_px),
        cell_size_px=raw.canonical_cell_size_px, orientation_angle=raw.orientation_angle,
        raw_board_to_frame=raw.board_to_frame_homography, raw_frame_to_board=raw.frame_to_board_homography,
        display_board_to_frame=pose.board_to_frame_homography,
        display_frame_to_board=pose.frame_to_board_homography,
        status=raw.status, tracking_valid=raw.tracking_valid, results_trusted=raw.results_trusted,
        quality=asdict(raw.quality_result) if raw.quality_result is not None else None,
        reanchor_accepted=raw.reanchor_accepted, solver_stages_ms=raw.stage_timings_ms,
    )


def replay(folder: Path) -> dict:
    """Rebuild from lossless BGR inputs and pre-registration geometry only."""
    data = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))

    def read(name):
        image = cv2.imread(str(folder / (name + ".png")), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Missing or invalid {name}.png")
        return image

    reference = read("reference")
    detector = BoardOcclusionDetector(OcclusionConfig(**data["config"]))
    detector._enroll(reference, data["rows"], data["cols"])
    trace = FrameTrace()
    result = detector._compare(read("camera"), np.float64(data["comparison_to_frame"]),
                               reference.shape[1::-1], data["inside"], trace)
    if result.mask is not None:
        trace.masks["camera_mask"] = result.mask
    differences = {}
    for name in sorted(trace.masks.keys() | data["mask_area_percent"].keys()):
        if name not in trace.masks or name not in data["mask_area_percent"]:
            differences[name] = "stage presence differs"
            continue
        saved = read(name)
        actual = trace.masks[name]
        differences[name] = (int(np.count_nonzero(actual != saved))
                             if actual.shape == saved.shape else "shape differs")
    return dict(frame_id=data["frame_id"], expected=data["status_occlusion"], actual=result.status,
                differing_pixels=differences, opencv_saved=data["opencv"], opencv_now=cv2.__version__,
                match=result.status == data["status_occlusion"] and not any(differences.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    try:
        report = replay(parser.parse_args().folder)
    except (OSError, ValueError, KeyError, cv2.error) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    if not report["match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
