"""Synthetic occlusion, lighting, and temporal-compatibility benchmarks."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import statistics
import time
import zlib
from typing import Any

import cv2
import numpy as np

from .cell_map import Cell, CellMap, DIRECTIONS, build_cell_map
from .geometry_benchmark import (
    DEFAULT_EXAMPLES,
    DEFAULT_TRUTH_DIR,
    DEFAULT_WORDS,
    FRAME_SIZE_WH,
    GeometryBenchmark,
    _corner_error,
    _corner_errors,
    render_projected_board,
)
from .grid_detection import detect_grid
from .grid_size import rectify_square_cells
from .letter_features import FeatureLetterReader
from .lighting import LIGHTING_METHODS, normalize_recognition_image
from .orientation import detect_orientation
from .perspective import warp_grid
from .preprocessing import laplacian_variance, process_frame
from .puzzle_replacement import PuzzleReplacementConfig, PuzzleReplacementDetector
from .solver import solve_image
from .temporal import TemporalConfig, TemporalQualityGate
from .temporal_voting import TemporalLetterVoter, TemporalVotingConfig
from .tolerant_search import complete_search
from .tracking import PlanarGridTracker

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "experiments" / "t4" / "robustness_benchmark"
OCCLUSION_FRACTIONS = (0.10, 0.15, 0.25, 0.35)
LIGHTING_CONDITIONS = ("clean", "brightness", "reduced_contrast", "gradient", "shadow", "combined")
TRACKING_PITCH_PX = 40.0
TESTED_OCCLUSION_FRACTION = 0.25


def apply_lighting_condition(frame: np.ndarray, condition: str) -> np.ndarray:
    """Apply a deterministic full-frame exposure, gradient, or soft shadow."""
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
        raise ValueError("Expected a nonempty uint8 BGR frame")
    if condition not in LIGHTING_CONDITIONS:
        raise ValueError(f"Unknown lighting condition: {condition}")
    source = frame.astype(np.float32)
    height, width = frame.shape[:2]
    if condition == "clean":
        return frame.copy()
    if condition == "brightness":
        result = source * 0.65 + 34.0
    elif condition == "reduced_contrast":
        result = (source - 127.5) * 0.55 + 127.5
    elif condition == "gradient":
        gradient = np.linspace(0.55, 1.0, width, dtype=np.float32)[None, :, None]
        result = source * gradient
    else:
        result = source.copy()
        if condition == "combined":
            result *= np.linspace(0.62, 1.0, width, dtype=np.float32)[None, :, None]
            result = (result - 127.5) * 0.72 + 127.5
        shadow = np.zeros((height, width), dtype=np.uint8)
        center = (int(width * 0.55), int(height * 0.52))
        axes = (max(4, int(width * 0.19)), max(4, int(height * 0.34)))
        cv2.ellipse(shadow, center, axes, -18, 0, 360, 180, -1, cv2.LINE_AA)
        shadow = cv2.GaussianBlur(shadow, (0, 0), sigmaX=max(2.0, width * 0.035))
        alpha = (shadow.astype(np.float32) / 255.0 * (0.43 if condition == "shadow" else 0.35))
        result *= (1.0 - alpha[:, :, None])
    return np.uint8(np.clip(result, 0, 255))


def _fit_mask_area(mask_factory, height: int, width: int, target_fraction: float) -> np.ndarray:
    total = height * width
    target_count = int(round(total * target_fraction))
    low, high = 0.0, 3.0
    best = np.zeros((height, width), dtype=np.uint8)
    for _ in range(24):
        scale = (low + high) / 2
        candidate = mask_factory(scale)
        count = int(np.count_nonzero(candidate))
        if count <= target_count:
            best, low = candidate, scale
        else:
            high = scale
    return best


def build_occlusion_mask(
    rows: int,
    cols: int,
    cell_size_px: int,
    area_fraction: float,
    *,
    arrangement: str = "contiguous",
    texture: str = "hand",
    offset_fraction: float = 0.0,
) -> np.ndarray:
    """Return a board-local mask with measured area close to the requested share.

    Distributed masks use deterministic cell-centered patches/strokes. Hand
    masks use an irregular palm-and-fingers silhouette; pen masks use a bundle
    of thin diagonal strokes. At large requested shares, a dense pen bundle is
    intentionally used rather than implying one physical pen covers that area.
    """
    if (type(rows) is not int or type(cols) is not int or type(cell_size_px) is not int
            or min(rows, cols, cell_size_px) < 1):
        raise ValueError("Grid dimensions and cell size must be positive integers")
    if (not math.isfinite(area_fraction) or not 0 <= area_fraction <= 0.8
            or arrangement not in ("contiguous", "distributed")
            or texture not in ("hand", "pen")
            or not math.isfinite(offset_fraction)):
        raise ValueError("Invalid occlusion fraction, arrangement, texture, or offset")
    height, width = rows * cell_size_px, cols * cell_size_px
    if area_fraction == 0:
        return np.zeros((height, width), dtype=np.uint8)
    cx = width * (0.5 + offset_fraction)
    cy = height * 0.5

    if texture == "hand" and arrangement == "contiguous":
        polygon = np.array([
            (0.20, 0.12), (0.37, 0.16), (0.43, 0.02), (0.54, 0.04),
            (0.55, 0.19), (0.68, 0.08), (0.77, 0.13), (0.69, 0.30),
            (0.88, 0.33), (0.91, 0.43), (0.72, 0.48), (0.80, 0.62),
            (0.72, 0.71), (0.58, 0.57), (0.58, 0.90), (0.48, 0.93),
            (0.42, 0.64), (0.33, 0.80), (0.23, 0.74), (0.29, 0.52),
            (0.11, 0.56), (0.08, 0.45), (0.27, 0.35), (0.11, 0.24),
        ], dtype=np.float32)

        def polygon_mask(scale: float) -> np.ndarray:
            points = np.column_stack((
                cx + (polygon[:, 0] - 0.5) * width * scale,
                cy + (polygon[:, 1] - 0.5) * height * scale,
            ))
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 255)
            return mask

        return _fit_mask_area(polygon_mask, height, width, area_fraction)

    if arrangement == "distributed" and texture == "hand":
        count = max(1, int(round(rows * cols * area_fraction)))
        indices = np.linspace(0, rows * cols - 1, count, dtype=int)
        patch_size = max(1, min(
            cell_size_px,
            int(round(cell_size_px * math.sqrt(area_fraction * rows * cols / count))),
        ))
        mask = np.zeros((height, width), dtype=np.uint8)
        half = patch_size // 2
        for index in indices:
            row, col = divmod(int(index), cols)
            center_x = int((col + 0.5) * cell_size_px + offset_fraction * width)
            center_y = int((row + 0.5) * cell_size_px)
            cv2.rectangle(
                mask,
                (center_x - half, center_y - half),
                (center_x + (patch_size - half - 1), center_y + (patch_size - half - 1)),
                255, -1,
            )
        return mask

    def strokes(thickness: int) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        if arrangement == "contiguous":
            count = 8 if texture == "pen" else 5
            x_start, x_end = int(width * 0.28), int(width * 0.72)
            y_start, y_end = int(height * 0.18), int(height * 0.82)
            for index in range(count):
                offset = (index / max(1, count - 1) - 0.5) * height * 0.35
                cv2.line(mask, (x_start, int(cy + offset)), (x_end, int(cy + offset - height * 0.20)),
                         255, max(1, thickness), cv2.LINE_8)
        else:
            count = max(1, int(math.ceil(rows * cols * area_fraction * 0.8)))
            indices = np.linspace(0, rows * cols - 1, count, dtype=int)
            for index in indices:
                row, col = divmod(int(index), cols)
                x = int((col + 0.5) * cell_size_px + offset_fraction * width)
                y = int((row + 0.5) * cell_size_px)
                span = max(2, int(cell_size_px * 0.85))
                cv2.line(mask, (x - span // 2, y + span // 2),
                         (x + span // 2, y - span // 2), 255,
                         max(1, thickness), cv2.LINE_8)
        return mask

    low, high = 1, max(2, min(height, width) // 2)
    target_count = int(round(height * width * area_fraction))
    best = strokes(low)
    best_error = abs(int(np.count_nonzero(best)) - target_count)
    for _ in range(18):
        middle = (low + high) // 2
        candidate = strokes(middle)
        count = int(np.count_nonzero(candidate))
        if abs(count - target_count) < best_error:
            best, best_error = candidate, abs(count - target_count)
        if count <= target_count:
            low = middle + 1
        else:
            high = middle - 1
    if np.count_nonzero(best) == 0:
        best = strokes(1)
    return best


def measure_occlusion(mask: np.ndarray, rows: int, cols: int, *, cell_fraction_threshold: float = 0.10) -> dict[str, float | int]:
    """Measure pixel-area share and cells with at least the threshold covered."""
    if (not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.uint8
            or min(mask.shape, default=0) < 1 or rows < 1 or cols < 1):
        raise ValueError("Invalid mask or grid dimensions")
    if not 0 <= cell_fraction_threshold <= 1:
        raise ValueError("cell_fraction_threshold must be in [0,1]")
    height, width = mask.shape
    changed = mask > 0
    covered_cells = 0
    cell_coverages = []
    for row in range(rows):
        y0, y1 = round(row * height / rows), round((row + 1) * height / rows)
        for col in range(cols):
            x0, x1 = round(col * width / cols), round((col + 1) * width / cols)
            coverage = float(changed[y0:y1, x0:x1].mean())
            cell_coverages.append(coverage)
            covered_cells += coverage >= cell_fraction_threshold
    return {
        "occluded_area_fraction": float(changed.mean()),
        "affected_cell_count": int(covered_cells),
        "affected_cell_fraction": covered_cells / (rows * cols),
        "mean_cell_area_coverage": float(statistics.mean(cell_coverages)),
    }


def _texture_image(mask: np.ndarray, texture: str, seed: int) -> np.ndarray:
    height, width = mask.shape
    rng = np.random.default_rng(seed)
    if texture == "hand":
        noise = rng.normal(0, 12, size=(height, width, 1))
        base = np.empty((height, width, 3), dtype=np.float32)
        base[:] = (112, 154, 188)
        base += noise
        texture_image = np.uint8(np.clip(base, 0, 255))
        texture_image = cv2.GaussianBlur(texture_image, (5, 5), 0.8)
    else:
        texture_image = np.full((height, width, 3), (36, 42, 52), dtype=np.uint8)
        cv2.line(texture_image, (0, height // 2), (width, height // 2),
                 (105, 118, 130), max(1, height // 120), cv2.LINE_AA)
        cv2.line(texture_image, (width // 2, 0), (width // 2, height),
                 (19, 24, 31), max(1, width // 240), cv2.LINE_AA)
    return texture_image


def _overlay_occluder(
    frame: np.ndarray, homography: np.ndarray, mask: np.ndarray,
    texture: str, seed: int,
) -> tuple[np.ndarray, float]:
    frame_height, frame_width = frame.shape[:2]
    texture_image = _texture_image(mask, texture, seed)
    projected = cv2.warpPerspective(
        texture_image, homography, (frame_width, frame_height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
    )
    projected_mask = cv2.warpPerspective(
        mask, homography, (frame_width, frame_height),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
    ) > 0
    board_mask = cv2.warpPerspective(
        np.full(mask.shape, 255, dtype=np.uint8), homography,
        (frame_width, frame_height), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
    ) > 0
    result = frame.copy()
    result[projected_mask] = projected[projected_mask]
    area = int(np.count_nonzero(projected_mask & board_mask))
    board_area = int(np.count_nonzero(board_mask))
    return result, area / board_area if board_area else 0.0


def _board_cell_map(board: dict[str, Any]) -> CellMap:
    rows, cols, size = board["rows"], board["cols"], board["cell_size"]
    cells = {}
    for row in range(rows):
        for col in range(cols):
            neighbors = tuple(
                (row + dr, col + dc) for dr, dc in DIRECTIONS
                if 0 <= row + dr < rows and 0 <= col + dc < cols
            )
            cells[row, col] = Cell(
                row, col,
                (col * size, row * size, (col + 1) * size, (row + 1) * size),
                (col * size + (size - 1) / 2, row * size + (size - 1) / 2),
                (col * size + (size - 1) / 2, row * size + (size - 1) / 2),
                neighbors,
            )
    identity = np.eye(3, dtype=np.float64)
    return CellMap(rows, cols, size, cells, board["board"].copy(), identity, identity)


class RobustnessBenchmark:
    """Run reproducible synthetic experiments using the existing T1-T4 pipeline."""

    def __init__(
        self,
        *,
        examples: tuple[Path, ...] = DEFAULT_EXAMPLES,
        words_path: Path = DEFAULT_WORDS,
        truth_dir: Path = DEFAULT_TRUTH_DIR,
        output_dir: Path = DEFAULT_OUTPUT,
        frame_size_wh: tuple[int, int] = FRAME_SIZE_WH,
    ) -> None:
        self.examples = tuple(Path(path) for path in examples)
        self.words_path = Path(words_path)
        self.truth_dir = Path(truth_dir)
        self.output_dir = Path(output_dir)
        self.frame_size_wh = frame_size_wh
        self._geometry = GeometryBenchmark(
            examples=self.examples,
            words_path=self.words_path,
            truth_dir=self.truth_dir,
            output_dir=self.output_dir,
            frame_size_wh=frame_size_wh,
        )
        self.words = self._geometry.words
        self.boards = self._geometry._boards

    def run(self, mode: str = "all") -> dict[str, Any]:
        if mode not in ("occlusion", "lighting", "all"):
            raise ValueError("mode must be occlusion, lighting, or all")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        selected = ("occlusion", "lighting") if mode == "all" else (mode,)
        summaries: dict[str, Any] = {}
        for selected_mode in selected:
            if selected_mode == "occlusion":
                rows, summary = self._run_occlusion()
            else:
                rows, summary = self._run_lighting()
            csv_path = self.output_dir / f"{selected_mode}_results.csv"
            self._write_csv(csv_path, rows)
            summaries[selected_mode] = {
                "mode": selected_mode,
                "synthetic_only": True,
                "results_csv": csv_path.name,
                **summary,
            }
            summary_path = self.output_dir / f"{selected_mode}_summary.json"
            summary_path.write_text(
                json.dumps(summaries[selected_mode], indent=2, allow_nan=False),
                encoding="utf-8",
            )
        if mode == "all":
            rows, summary = self._run_temporal_compatibility()
            csv_path = self.output_dir / "temporal_compatibility_results.csv"
            self._write_csv(csv_path, rows)
            summaries["temporal_compatibility"] = {
                "mode": "temporal_compatibility",
                "synthetic_only": True,
                "results_csv": csv_path.name,
                **summary,
            }
            combined = {
                "modes": summaries,
                "synthetic_only": True,
                "real_camera_validation": "not performed; use the manual tracking-diagnostic protocol",
            }
            (self.output_dir / "summary.json").write_text(
                json.dumps(combined, indent=2, allow_nan=False), encoding="utf-8",
            )
            return combined
        return summaries[mode]

    def _render_frame(self, board: dict[str, Any], index: int, *, moving: bool):
        rotation = index * 0.8 if moving else 0.0
        pitch = TRACKING_PITCH_PX + (min(index, 4) if moving else 0) * 0.5
        if moving and index > 4:
            pitch = TRACKING_PITCH_PX + (8 - index) * 0.5
        return render_projected_board(
            board["board"], rows=board["rows"], cols=board["cols"],
            cell_size_px=board["cell_size"], projected_pitch_px=pitch,
            rotation_deg=rotation, frame_size_wh=self.frame_size_wh,
        )

    def _initialize_tracker(
        self, frame: np.ndarray, board: dict[str, Any],
    ) -> tuple[PlanarGridTracker | None, Any, float, str | None]:
        started = time.perf_counter()
        tracker = PlanarGridTracker()
        try:
            prep = process_frame(frame)
            corners = detect_grid(prep.downscaled, frame.shape)
            if corners is None:
                return None, None, (time.perf_counter() - started) * 1000, "grid_not_found"
            provisional = warp_grid(frame, corners)
            target = np.float32([
                [0, 0], [board["cols"] * board["cell_size"] - 1, 0],
                [board["cols"] * board["cell_size"] - 1,
                 board["rows"] * board["cell_size"] - 1],
                [0, board["rows"] * board["cell_size"] - 1],
            ])
            frame_to_board = cv2.getPerspectiveTransform(
                provisional.refined_corners.astype(np.float32), target,
            )
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            result = tracker.initialize(gray, provisional.refined_corners, frame_to_board)
            if not result.valid:
                return None, result, (time.perf_counter() - started) * 1000, result.failure_reason.name
            return tracker, result, (time.perf_counter() - started) * 1000, None
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            return None, None, (time.perf_counter() - started) * 1000, f"{type(exc).__name__}: {exc}"

    def _run_occlusion(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        output: list[dict[str, Any]] = []
        grouped: dict[str, list[dict[str, Any]]] = {}
        for example, board in self.boards.items():
            definitions = [("no_occlusion_board_motion", 0.0, "none", "hand", "none", True)]
            for fraction in OCCLUSION_FRACTIONS:
                for arrangement in ("contiguous", "distributed"):
                    for texture in ("hand", "pen"):
                        for motion in ("static", "moving"):
                            definitions.append((
                                f"{int(fraction * 100)}_{arrangement}_{texture}_{motion}",
                                fraction, arrangement, texture, motion, False,
                            ))
            # Explicit moving-occluder plus gradual board-pose sequence.
            definitions.append(("25_contiguous_hand_moving_with_board_motion",
                                0.25, "contiguous", "hand", "moving", True))

            for name, fraction, arrangement, texture, motion, board_motion in definitions:
                records, metrics = self._run_occlusion_sequence(
                    example, board, name, fraction, arrangement, texture,
                    motion == "moving", board_motion,
                )
                output.extend(records)
                grouped[f"{example}/{name}"] = metrics
        return output, {
            "examples_and_sequences": grouped,
            "occlusion_fraction_targets": list(OCCLUSION_FRACTIONS),
            "affected_cell_threshold_fraction": 0.10,
            "board_area_measurement": "projected mask pixels intersecting projected board pixels",
            "tracking_only": True,
            "reacquisition_policy": "retry existing detection pipeline only after occlusion removal",
        }

    def _run_occlusion_sequence(
        self,
        example: str,
        board: dict[str, Any],
        name: str,
        fraction: float,
        arrangement: str,
        texture: str,
        moving_occluder: bool,
        moving_board: bool,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        frames_and_gt = [self._render_frame(board, index, moving=moving_board)
                         for index in range(8)]
        first_frame = frames_and_gt[0][0]
        tracker, initialized, init_ms, init_error = self._initialize_tracker(first_frame, board)
        initial_error = (
            _corner_error(frames_and_gt[0][1], initialized.board_corners_xy)
            if initialized is not None and initialized.valid else None
        )
        records: list[dict[str, Any]] = []
        initialized_ok = tracker is not None
        failures = 0 if initialized_ok else 1
        update_attempts = successes = 0
        recovery_latency: int | None = None
        clear_start = 5
        rows, cols = board["rows"], board["cols"]
        rows_out = [{
            "example": example, "sequence": name, "frame_index": 0,
            "target_occlusion_fraction": fraction, "arrangement": arrangement,
            "texture": texture, "occluder_motion": "moving" if moving_occluder else "static",
            "board_motion": moving_board, "tracking_valid": initialized_ok,
            "failure_reason": init_error, "occluded_area_fraction": 0.0,
            "affected_cell_fraction": 0.0, "ground_truth_corner_error_px": initial_error,
            "accumulated_corner_drift_px": 0.0 if initial_error is not None else None,
            "inlier_count": initialized.inlier_count if initialized else 0,
            "inlier_ratio": initialized.inlier_ratio if initialized else 0.0,
            "replenished_count": initialized.replenished_count if initialized else 0,
            "reacquired": False, "reacquisition_ms": None,
            "processing_ms": init_ms, "update_ms": 0.0,
        }]
        for index in range(1, 8):
            frame, gt_corners, _, homography = frames_and_gt[index]
            overlay_mask = np.zeros((rows * board["cell_size"], cols * board["cell_size"]), np.uint8)
            actual_area = 0.0
            occluded = 1 <= index <= 4 and fraction > 0
            if occluded:
                offset = (((index - 1) - 1.5) * 0.035 if moving_occluder else 0.0)
                overlay_mask = build_occlusion_mask(
                    rows, cols, board["cell_size"], fraction,
                    arrangement=arrangement, texture=texture,
                    offset_fraction=offset,
                )
                frame, actual_area = _overlay_occluder(
                    frame, homography, overlay_mask, texture,
                    seed=zlib.crc32(f"{example}/{name}/{index}".encode("utf-8")),
                )
            occluder_center_xy = None
            if occluded and np.any(overlay_mask):
                local_y, local_x = np.nonzero(overlay_mask)
                local_center = np.float32([[
                    float(np.mean(local_x)), float(np.mean(local_y)),
                ]])
                occluder_center_xy = cv2.perspectiveTransform(
                    local_center.reshape(-1, 1, 2), homography,
                ).reshape(2)
            mask_stats = measure_occlusion(overlay_mask, rows, cols)
            start = time.perf_counter()
            result = None
            reason = None
            reacquired = False
            reacquisition_ms = None
            update_ms = 0.0
            if tracker is not None and tracker.tracking_valid:
                update_attempts += 1
                update_started = time.perf_counter()
                result = tracker.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                update_ms = (time.perf_counter() - update_started) * 1000
                if result.valid:
                    successes += 1
                else:
                    failures += 1
                    reason = result.failure_reason.name if result.failure_reason else "unknown"
                    tracker = None
            elif not occluded:
                tracker, result, reacquisition_ms, reason = self._initialize_tracker(frame, board)
                reacquired = tracker is not None
                if reacquired and recovery_latency is None:
                    recovery_latency = index - clear_start + 1
                if not reacquired:
                    failures += 1
            else:
                reason = "tracker_inactive_during_occlusion"
                failures += 1
            elapsed = (time.perf_counter() - start) * 1000
            valid = bool(result is not None and result.valid)
            error = _corner_error(gt_corners, result.board_corners_xy) if valid else None
            corner_errors = _corner_errors(gt_corners, result.board_corners_xy) if valid else None
            drift = abs(error - initial_error) if error is not None and initial_error is not None else None
            toward_occluder = None
            if (valid and result.replenished_count > 0
                    and occluder_center_xy is not None):
                center_error = (
                    np.asarray(result.board_corners_xy, dtype=np.float64).mean(axis=0)
                    - np.asarray(gt_corners, dtype=np.float64).mean(axis=0)
                )
                direction = occluder_center_xy - np.asarray(gt_corners).mean(axis=0)
                toward_occluder = bool(np.dot(center_error, direction) > 0)
            if index >= clear_start and valid and recovery_latency is None:
                recovery_latency = index - clear_start + 1
            rows_out.append({
                "example": example, "sequence": name, "frame_index": index,
                "target_occlusion_fraction": fraction, "arrangement": arrangement,
                "texture": texture, "occluder_motion": "moving" if moving_occluder else "static",
                "board_motion": moving_board, "tracking_valid": valid,
                "failure_reason": reason, "occluded_area_fraction": actual_area,
                "affected_cell_count": mask_stats["affected_cell_count"],
                "affected_cell_fraction": mask_stats["affected_cell_fraction"],
                "mean_cell_area_coverage": mask_stats["mean_cell_area_coverage"],
                "ground_truth_corner_error_px": error,
                "ground_truth_corner_max_error_px": (
                    float(np.max(corner_errors)) if corner_errors is not None else None
                ),
                "accumulated_corner_drift_px": drift,
                "replenishment_drift_toward_occluder": toward_occluder,
                "inlier_count": result.inlier_count if result else 0,
                "inlier_ratio": result.inlier_ratio if result else 0.0,
                "replenished_count": result.replenished_count if result else 0,
                "reacquired": reacquired, "reacquisition_ms": reacquisition_ms,
                "processing_ms": elapsed, "update_ms": update_ms,
            })
            if index == 2 and fraction in (0.25, 0.35):
                outcome = "success" if valid else "failure"
                self._save_image(f"occlusion_{example}_{name}_{outcome}", frame)
            if not valid and occluded and fraction > 0:
                self._save_image(
                    f"occlusion_{example}_{name}_frame_{index}_failure", frame,
                )

        update_rate = successes / update_attempts if update_attempts else 0.0
        valid_errors = [
            row["ground_truth_corner_error_px"] for row in rows_out
            if row["ground_truth_corner_error_px"] is not None
        ]
        summary = {
            "initial_detection_success": initialized_ok,
            "tracking_update_attempts": update_attempts,
            "tracking_update_successes": successes,
            "tracking_update_success_rate": update_rate,
            "tracking_failures": failures,
            "median_corner_error_px": statistics.median(valid_errors) if valid_errors else None,
            "maximum_corner_error_px": max(valid_errors) if valid_errors else None,
            "maximum_accumulated_corner_drift_px": max(
                (row["accumulated_corner_drift_px"] for row in rows_out
                 if row["accumulated_corner_drift_px"] is not None), default=None,
            ),
            "median_inlier_count": statistics.median(
                [row["inlier_count"] for row in rows_out[1:]]
            ) if len(rows_out) > 1 else None,
            "median_inlier_ratio": statistics.median(
                [row["inlier_ratio"] for row in rows_out[1:]]
            ) if len(rows_out) > 1 else None,
            "reacquisition_latency_after_removal_frames": recovery_latency,
            "measured_occlusion_area_fraction": statistics.mean(
                row["occluded_area_fraction"] for row in rows_out
                if row["target_occlusion_fraction"] > 0
                and row["occluded_area_fraction"] > 0
            ) if fraction > 0 else 0.0,
            "maximum_affected_cell_fraction": max(
                row.get("affected_cell_fraction", 0.0) for row in rows_out
            ),
            "feature_replenishment_frames": sum(
                row.get("replenished_count", 0) > 0 for row in rows_out
            ),
            "replenishment_error_toward_occluder_frames": sum(
                row.get("replenishment_drift_toward_occluder") is True
                for row in rows_out
            ),
            "median_corner_error_when_replenished_px": statistics.median(
                row["ground_truth_corner_error_px"] for row in rows_out
                if row.get("replenished_count", 0) > 0
                and row.get("ground_truth_corner_error_px") is not None
            ) if any(
                row.get("replenished_count", 0) > 0
                and row.get("ground_truth_corner_error_px") is not None
                for row in rows_out
            ) else None,
            "median_update_processing_ms": statistics.median(
                [row["processing_ms"] for row in rows_out[1:]]
            ) if len(rows_out) > 1 else None,
        }
        return rows_out, summary

    def _detect_warp(self, frame: np.ndarray):
        prep = process_frame(frame)
        corners = detect_grid(prep.downscaled, frame.shape)
        if corners is None:
            return None, None, None, None
        provisional = warp_grid(frame, corners)
        grid = rectify_square_cells(frame, provisional)
        if grid is None:
            return None, None, None, None
        return grid, build_cell_map(grid), corners, provisional

    def _run_lighting(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        records: list[dict[str, Any]] = []
        method_accuracy: dict[str, list[float]] = {}
        method_clean_accuracy: dict[str, list[float]] = {}
        for example, board in self.boards.items():
            reader = FeatureLetterReader(hole_weight=0.05, aspect_weight=0.0)
            for condition in LIGHTING_CONDITIONS:
                frame = apply_lighting_condition(board["frame"], condition)
                self._save_image(f"lighting_{example}_{condition}", frame)
                solver_started = time.perf_counter()
                full_report = solve_image(frame, self.words_path)
                solver_ms = (time.perf_counter() - solver_started) * 1000
                baseline_record = self._evaluate_solver_lighting(
                    example, condition, full_report, solver_ms, board,
                )
                records.append(baseline_record)
                outcome = (
                    "success" if baseline_record["grid_detection_success"]
                    and baseline_record["orientation_resolved"]
                    and baseline_record["letter_accuracy"] is not None
                    and baseline_record["letter_accuracy"] >= 0.95
                    else "failure"
                )
                self._save_image(
                    f"lighting_{example}_{condition}_{outcome}", frame,
                )
                direct_started = time.perf_counter()
                grid, base_map, _, _ = self._detect_warp(frame)
                detection_ms = (time.perf_counter() - direct_started) * 1000
                if grid is None or base_map is None:
                    for method in LIGHTING_METHODS:
                        records.append({
                            "example": example, "condition": condition,
                            "method": method, "grid_detection_success": False,
                            "detected_rows": None, "detected_cols": None,
                            "dimensions_correct": False, "orientation_resolved": False,
                            "letter_accuracy": None, "unknown_cell_rate": None,
                            "exact_found_words": "[]", "uncertain_found_words": "[]",
                            "missing_words": json.dumps(sorted(
                                word.word for word in board["truth_words"] if word.found
                            )),
                            "word_completeness": 0.0, "shared_detection_ms": detection_ms,
                            "preprocessing_ms": None, "recognition_search_ms": None,
                            "pipeline_total_ms": None,
                        })
                    continue
                for method in LIGHTING_METHODS:
                    prep_started = time.perf_counter()
                    recognition_image = normalize_recognition_image(grid.warped_grid, method)
                    prep_ms = (time.perf_counter() - prep_started) * 1000
                    method_grid = replace(grid, warped_grid=recognition_image)
                    method_map = build_cell_map(method_grid)
                    recognition_started = time.perf_counter()
                    orientation = detect_orientation(method_map, self.words, reader)
                    recognition_search_ms = (time.perf_counter() - recognition_started) * 1000
                    record = self._evaluate_orientation_lighting(
                        example, condition, method, orientation, board,
                    )
                    record.update({
                        "grid_detection_success": True,
                        "grid_detection_success": True,
                        "detected_rows": grid.rows, "detected_cols": grid.cols,
                        "dimensions_correct": (grid.rows, grid.cols) ==
                            (board["rows"], board["cols"]),
                        "shared_detection_ms": detection_ms,
                        "preprocessing_ms": prep_ms,
                        "recognition_search_ms": recognition_search_ms,
                        "pipeline_total_ms": detection_ms + prep_ms + recognition_search_ms,
                    })
                    records.append(record)
                    if record["letter_accuracy"] is not None:
                        method_accuracy.setdefault(method, []).append(record["letter_accuracy"])
                        if condition == "clean":
                            method_clean_accuracy.setdefault(method, []).append(record["letter_accuracy"])
                    if condition == "combined" and method in ("none", "background"):
                        self._save_image(f"recognition_{example}_{method}_combined",
                                         recognition_image)

        degraded = {}
        for method, accuracies in method_accuracy.items():
            degraded[method] = statistics.mean(
                row["letter_accuracy"] for row in records
                if row.get("method") == method and row.get("condition") != "clean"
                and row.get("letter_accuracy") is not None
            )
        clean = {
            method: statistics.mean(values)
            for method, values in method_clean_accuracy.items() if values
        }
        by_method = {}
        for method in sorted({row["method"] for row in records}):
            group = [row for row in records if row["method"] == method]

            def mean_of(field: str) -> float | None:
                values = [
                    float(row[field]) for row in group
                    if row.get(field) not in (None, "")
                ]
                return statistics.mean(values) if values else None

            def median_of(field: str) -> float | None:
                values = [
                    float(row[field]) for row in group
                    if row.get(field) not in (None, "")
                ]
                return statistics.median(values) if values else None

            by_method[method] = {
                "runs": len(group),
                "grid_detection_successes": sum(
                    row.get("grid_detection_success") is True for row in group
                ),
                "correct_dimensions": sum(
                    row.get("dimensions_correct") is True for row in group
                ),
                "orientation_resolved": sum(
                    row.get("orientation_resolved") is True for row in group
                ),
                "mean_letter_accuracy": mean_of("letter_accuracy"),
                "mean_unknown_cell_rate": mean_of("unknown_cell_rate"),
                "mean_word_completeness": mean_of("word_completeness"),
                "median_pipeline_total_ms": median_of("pipeline_total_ms"),
                "median_preprocessing_ms": median_of("preprocessing_ms"),
                "median_recognition_search_ms": median_of("recognition_search_ms"),
            }
        baseline_degraded = degraded.get("none")
        candidates = [
            method for method in degraded
            if method == "none" or clean.get(method, 0.0) >= clean.get("none", 0.0) - 0.01
        ]
        selected = max(candidates, key=lambda method: degraded[method]) if candidates else "none"
        return records, {
            "lighting_conditions": list(LIGHTING_CONDITIONS),
            "recognition_methods": list(LIGHTING_METHODS),
            "recognition_stage": "after detected and square-cell rectification, before cell crop/glyph normalization",
            "detection_method": "unchanged process_frame and detect_grid path shared by recognition variants",
            "mean_degraded_letter_accuracy_by_method": degraded,
            "mean_clean_letter_accuracy_by_method": clean,
            "selected_provisional_strategy": selected,
            "selection_rule": (
                "highest mean accuracy over non-clean synthetic conditions, excluding methods "
                "with more than 1 percentage-point mean clean-image regression versus none"
            ),
            "baseline_mean_degraded_accuracy": baseline_degraded,
            "clean_accuracy_delta_from_none": {
                method: clean.get(method, 0.0) - clean.get("none", 0.0) for method in clean
            },
            "metrics_by_method": by_method,
            "full_solver_baseline_included": True,
            "ground_truth_use": "evaluation only",
        }

    def _evaluate_solver_lighting(
        self, example: str, condition: str, report: dict[str, Any],
        elapsed_ms: float, board: dict[str, Any],
    ) -> dict[str, Any]:
        grid = report.get("grid")
        recognized = grid.get("recognized_matrix") if grid else None
        accuracy, unknown_rate = self._letter_metrics(recognized, board["truth"])
        words = {item["word"]: item for item in report.get("words", [])}
        exact = sorted(word for word, result in words.items()
                       if result["status"] == "FOUND" and result["method"] == "EXACT")
        uncertain = sorted(word for word, result in words.items()
                           if result["status"] == "FOUND_WITH_UNCERTAINTY")
        expected = {item.word for item in board["truth_words"] if item.found}
        found = set(exact) | set(uncertain)
        return {
            "example": example, "condition": condition, "method": "full_solver_baseline",
            "grid_detection_success": grid is not None,
            "detected_rows": grid.get("rows") if grid else None,
            "detected_cols": grid.get("cols") if grid else None,
            "dimensions_correct": bool(grid and
                (grid["rows"], grid["cols"]) == (board["rows"], board["cols"])),
            "orientation_resolved": bool((report.get("orientation") or {}).get("resolved")),
            "letter_accuracy": accuracy, "unknown_cell_rate": unknown_rate,
            "exact_found_words": json.dumps(exact),
            "uncertain_found_words": json.dumps(uncertain),
            "missing_words": json.dumps(sorted(expected - found)),
            "word_completeness": len(expected & found) / len(expected) if expected else 1.0,
            "shared_detection_ms": None, "preprocessing_ms": None,
            "recognition_search_ms": None, "pipeline_total_ms": elapsed_ms,
            "solver_total_ms": elapsed_ms,
        }

    def _evaluate_orientation_lighting(
        self, example: str, condition: str, method: str, orientation: Any,
        board: dict[str, Any],
    ) -> dict[str, Any]:
        trial = orientation.selected
        accuracy, unknown_rate = self._letter_metrics(trial.matrix, board["truth"])
        tolerant = complete_search(trial.readings, trial.words)
        exact = sorted(result.word for result in trial.words if result.found)
        uncertain = sorted(result.word for result in tolerant if result.status == "uncertain")
        expected = {item.word for item in board["truth_words"] if item.found}
        found = set(exact) | set(uncertain)
        return {
            "example": example, "condition": condition, "method": method,
            "orientation_resolved": orientation.resolved,
            "orientation_correction_deg": trial.angle,
            "letter_accuracy": accuracy, "unknown_cell_rate": unknown_rate,
            "exact_found_words": json.dumps(exact),
            "uncertain_found_words": json.dumps(uncertain),
            "missing_words": json.dumps(sorted(expected - found)),
            "word_completeness": len(expected & found) / len(expected) if expected else 1.0,
            "detection_success": True,
        }

    @staticmethod
    def _letter_metrics(matrix: Any, truth: tuple[str, ...]) -> tuple[float | None, float | None]:
        if matrix is None:
            return None, None
        if not isinstance(matrix, (tuple, list)) or len(matrix) != len(truth):
            return None, None
        predicted = tuple("".join(row) if not isinstance(row, str) else row for row in matrix)
        if any(len(row) != len(expected) for row, expected in zip(predicted, truth)):
            return None, None
        total = sum(map(len, truth))
        correct = sum(actual == expected for row, expected in zip(predicted, truth)
                      for actual, expected in zip(row, expected))
        unknown = sum(row.count("?") for row in predicted)
        return correct / total if total else None, unknown / total if total else None

    def _run_temporal_compatibility(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        output = []
        for example, board in self.boards.items():
            for case in ("clean", "occlusion_25", "shadow", "motion_blur"):
                image = board["board"].copy()
                if case == "occlusion_25":
                    mask = build_occlusion_mask(
                        board["rows"], board["cols"], board["cell_size"], 0.25,
                        arrangement="contiguous", texture="hand",
                    )
                    texture = _texture_image(mask, "hand", 324)
                    image[mask > 0] = texture[mask > 0]
                elif case == "shadow":
                    image = apply_lighting_condition(image, "shadow")
                elif case == "motion_blur":
                    image = cv2.GaussianBlur(image, (31, 31), sigmaX=0)
                output.append(self._evaluate_temporal_case(example, board, case, image))
        return output, {
            "cases": ["clean", "occlusion_25", "shadow", "motion_blur"],
            "gate_corner_input": "fixed synthetic ground-truth corners to isolate temporal gating",
            "gate_sharpness_threshold": (
                "0.5 times the clean rectified-board Laplacian variance, calibrated per example "
                "for this synthetic grid scale; existing default is not changed"
            ),
            "tested_occlusion_area_fraction": TESTED_OCCLUSION_FRACTION,
            "replacement_min_changed_cell_fraction": (
                PuzzleReplacementConfig().min_changed_cell_fraction
            ),
            "no_component_mutation": True,
        }

    def _evaluate_temporal_case(
        self, example: str, board: dict[str, Any], case: str, image: np.ndarray,
    ) -> dict[str, Any]:
        corners = np.float32([[100, 100], [500, 100], [500, 500], [100, 500]])
        clean_gray = cv2.cvtColor(board["board"], cv2.COLOR_BGR2GRAY)
        clean_blur_score = laplacian_variance(clean_gray)
        gate_threshold = clean_blur_score * 0.5
        gate = TemporalQualityGate(TemporalConfig(sharpness_threshold=gate_threshold))
        qualities = []
        gate_times = []
        for _ in range(7):
            started = time.perf_counter()
            quality = gate.evaluate(
                corners, image, tracking_valid=True,
                rows=board["rows"], cols=board["cols"],
            )
            gate_times.append((time.perf_counter() - started) * 1000)
            qualities.append(quality)

        cell_map = _board_cell_map(board)
        reader = FeatureLetterReader(hole_weight=0.05, aspect_weight=0.0)
        # The cell map keeps the exact canonical grid geometry while swapping
        # only the observed pixels for this controlled synthetic condition.
        observed_map = replace(cell_map, warped_grid=image.copy())
        readings = reader.read_grid(observed_map)
        voter = TemporalLetterVoter(TemporalVotingConfig(window_size=3))
        accepted = 0
        ready = False
        for frame_id, quality in enumerate(qualities):
            result = voter.observe(
                frame_id, readings, quality,
                puzzle_generation=1, orientation_angle=0,
                orientation_resolved=True, canonical_geometry_id="canonical",
            )
            accepted = result.accepted_observations
            ready = result.consensus_ready

        reference_cells = self._cell_images(board["board"], board)
        observed_cells = self._cell_images(image, board)
        detector = PuzzleReplacementDetector()
        quality = next((item for item in reversed(qualities) if item.recognition_eligible), qualities[-1])
        init = detector.initialize_reference(
            reference_cells, quality=quality, trusted=True, orientation_angle=0,
            canonical_cell_identity="canonical",
        )
        replacement_results = [
            detector.observe(
                observed_cells, quality=quality, orientation_angle=0,
                canonical_cell_identity="canonical",
            )
            for _ in range(4)
        ]
        final = replacement_results[-1]
        return {
            "example": example, "condition": case,
            "recognition_eligible_frames": sum(item.recognition_eligible for item in qualities),
            "gate_sharp_frames": sum(item.sharp for item in qualities),
            "median_gate_processing_ms": statistics.median(gate_times),
            "clean_board_blur_score": clean_blur_score,
            "gate_sharpness_threshold_used": gate_threshold,
            "accepted_voting_observations": accepted,
            "voting_consensus_ready": ready,
            "replacement_reference_initialized": init.reference_available,
            "replacement_initialization_status": init.status.name,
            "replacement_status": final.status.name,
            "replacement_confirmed": final.replacement_confirmed,
            "replacement_changed_cell_fraction": final.changed_cell_fraction,
            "replacement_comparable_cell_fraction": final.comparable_cell_fraction,
            "replacement_sustained_confirmation_count": final.consecutive_replacement_confirmations,
            "replacement_occlusion_false_positive": (
                case == "occlusion_25" and final.replacement_confirmed
            ),
            "replacement_detector_median_ms": statistics.median(
                result.processing_time_ms for result in replacement_results
            ),
            "reader_reading_ms": None,
            "occluded_area_fraction": 0.25 if case == "occlusion_25" else 0.0,
        }

    @staticmethod
    def _cell_images(image: np.ndarray, board: dict[str, Any]) -> tuple[tuple[np.ndarray, ...], ...]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        size = board["cell_size"]
        return tuple(
            tuple(gray[row * size:(row + 1) * size, col * size:(col + 1) * size].copy()
                  for col in range(board["cols"]))
            for row in range(board["rows"])
        )

    def _save_image(self, name: str, image: np.ndarray) -> None:
        folder = self.output_dir / "images"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.png"
        if not cv2.imwrite(str(path), image):
            raise IOError(f"Cannot save synthetic benchmark image: {path}")

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("occlusion", "lighting", "all"), default="all")
    parser.add_argument("--examples", nargs="+", type=Path, default=DEFAULT_EXAMPLES)
    parser.add_argument("--words", type=Path, default=DEFAULT_WORDS)
    parser.add_argument("--truth-dir", type=Path, default=DEFAULT_TRUTH_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    benchmark = RobustnessBenchmark(
        examples=tuple(args.examples), words_path=args.words,
        truth_dir=args.truth_dir, output_dir=args.out,
    )
    summary = benchmark.run(args.mode)
    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"Saved experiments to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
