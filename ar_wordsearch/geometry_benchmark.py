"""Synthetic rotation, distance, tilt, and tracking robustness experiments."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

import cv2
import numpy as np

from .grid_detection import detect_grid
from .grid_size import rectify_square_cells
from .letter_evaluation import load_truth
from .orientation import detect_orientation
from .perspective import warp_grid
from .preprocessing import process_frame
from .solver import solve_image
from .tracking import PlanarGridTracker
from .word_search import load_words, search_words
from .cell_map import build_cell_map

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DEFAULT_EXAMPLES = (EXAMPLES / "example_1.png", EXAMPLES / "example_2.jpg")
DEFAULT_WORDS = ROOT / "words.txt"
DEFAULT_TRUTH_DIR = ROOT / "experiments" / "t3_ground_truth"
DEFAULT_OUTPUT = ROOT / "experiments" / "t4" / "geometry_benchmark"
DISTANCE_PITCHES_PX = (8, 10, 12, 16, 20, 24, 32, 40)
ROTATION_ANGLES_DEG = tuple(range(0, 361, 15))
TILT_ANGLES_DEG = tuple(range(0, 76, 5))
FRAME_SIZE_WH = (1280, 960)
FOCAL_LENGTH_PX = 1200.0
ACCEPTANCE_LETTER_ACCURACY = 0.95


def _project_points(points_xy: np.ndarray, homography: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(
        np.asarray(points_xy, dtype=np.float64).reshape(-1, 1, 2),
        np.asarray(homography, dtype=np.float64),
    ).reshape(-1, 2)


def _corner_error(
    expected_xy: np.ndarray | None,
    actual_xy: np.ndarray | None,
) -> float | None:
    errors = _corner_errors(expected_xy, actual_xy)
    return float(np.mean(errors)) if errors is not None else None


def _corner_errors(
    expected_xy: np.ndarray | None,
    actual_xy: np.ndarray | None,
) -> np.ndarray | None:
    if expected_xy is None or actual_xy is None:
        return None
    expected = np.asarray(expected_xy, dtype=np.float64).reshape(4, 2)
    actual = np.asarray(actual_xy, dtype=np.float64).reshape(4, 2)
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        return None
    candidates = []
    for sequence in (actual, actual[::-1]):
        for offset in range(4):
            aligned = np.roll(sequence, offset, axis=0)
            candidates.append(np.linalg.norm(expected - aligned, axis=1))
    return min(candidates, key=lambda values: float(values.mean()))


def _rotation_matrix_x(angle_rad: float) -> np.ndarray:
    cosine, sine = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]],
        dtype=np.float64,
    )


def _rotation_matrix_y(angle_rad: float) -> np.ndarray:
    cosine, sine = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
        dtype=np.float64,
    )


def _rotation_matrix_z(angle_rad: float) -> np.ndarray:
    cosine, sine = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def pinhole_homography(
    board_shape_hw: tuple[int, int],
    *,
    cell_size_px: float,
    projected_cell_pitch_px: float,
    frame_size_wh: tuple[int, int] = FRAME_SIZE_WH,
    focal_length_px: float = FOCAL_LENGTH_PX,
    rotation_deg: float = 0.0,
    tilt_axis: str | None = None,
    tilt_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a planar board through a pinhole camera model.

    The board lies in local Z=0, is centered in front of the camera at
    ``distance=focal_length*cell_size/projected_pitch``, and is rotated around
    its center. Positive X/Y tilt rotates around camera-horizontal/vertical
    axes respectively. Coordinates use image-right/image-down/camera-forward.
    """
    height, width = board_shape_hw
    frame_width, frame_height = frame_size_wh
    if (min(height, width, frame_width, frame_height) < 2
            or not math.isfinite(cell_size_px) or cell_size_px <= 0
            or not math.isfinite(projected_cell_pitch_px)
            or projected_cell_pitch_px <= 0
            or not math.isfinite(focal_length_px) or focal_length_px <= 0
            or not math.isfinite(rotation_deg) or not math.isfinite(tilt_deg)):
        raise ValueError("Invalid pinhole scene dimensions or camera parameters")
    if tilt_axis not in (None, "horizontal", "vertical"):
        raise ValueError("tilt_axis must be horizontal, vertical, or None")

    distance = focal_length_px * cell_size_px / projected_cell_pitch_px
    tilt = math.radians(tilt_deg)
    in_plane = _rotation_matrix_z(math.radians(rotation_deg))
    if tilt_axis == "horizontal":
        rotation = _rotation_matrix_x(tilt) @ in_plane
    elif tilt_axis == "vertical":
        rotation = _rotation_matrix_y(tilt) @ in_plane
    else:
        rotation = in_plane

    center_x, center_y = (width - 1) / 2.0, (height - 1) / 2.0
    corners = np.array(
        [
            [-center_x, -center_y, 0.0],
            [width - 1 - center_x, -center_y, 0.0],
            [width - 1 - center_x, height - 1 - center_y, 0.0],
            [-center_x, height - 1 - center_y, 0.0],
        ],
        dtype=np.float64,
    )
    camera = corners @ rotation.T
    camera[:, 2] += distance
    if (camera[:, 2] <= 0).any():
        raise ValueError("Board crosses the camera plane")
    projected = np.column_stack(
        (
            focal_length_px * camera[:, 0] / camera[:, 2] + frame_width / 2,
            focal_length_px * camera[:, 1] / camera[:, 2] + frame_height / 2,
        )
    )
    source = np.float32(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    )
    homography = cv2.getPerspectiveTransform(source, projected.astype(np.float32))
    return homography, projected


def projected_cell_pitch(
    homography: np.ndarray,
    rows: int,
    cols: int,
    cell_size_px: int,
) -> float:
    """Measure actual projected source-frame pitch at board cell centers."""
    measurements = []
    for row in range(rows):
        y = (row + 0.5) * cell_size_px
        for col in range(cols):
            x = (col + 0.5) * cell_size_px
            center = np.array([[x, y]], dtype=np.float64)
            if col + 1 < cols:
                adjacent = np.array([[x + cell_size_px, y]], dtype=np.float64)
                measurements.append(
                    float(np.linalg.norm(
                        _project_points(center, homography)[0]
                        - _project_points(adjacent, homography)[0]
                    ))
                )
            if row + 1 < rows:
                adjacent = np.array([[x, y + cell_size_px]], dtype=np.float64)
                measurements.append(
                    float(np.linalg.norm(
                        _project_points(center, homography)[0]
                        - _project_points(adjacent, homography)[0]
                    ))
                )
    return float(statistics.mean(measurements)) if measurements else 0.0


def render_projected_board(
    board_bgr: np.ndarray,
    *,
    rows: int,
    cols: int,
    cell_size_px: int,
    projected_pitch_px: float,
    rotation_deg: float = 0.0,
    tilt_axis: str | None = None,
    tilt_deg: float = 0.0,
    frame_size_wh: tuple[int, int] = FRAME_SIZE_WH,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Render a rectified board on a neutral canvas and retain its GT transform."""
    height, width = board_bgr.shape[:2]
    homography, corners = pinhole_homography(
        (height, width),
        cell_size_px=cell_size_px,
        projected_cell_pitch_px=projected_pitch_px,
        frame_size_wh=frame_size_wh,
        rotation_deg=rotation_deg,
        tilt_axis=tilt_axis,
        tilt_deg=tilt_deg,
    )
    frame_width, frame_height = frame_size_wh
    canvas = np.full((frame_height, frame_width, 3), 246, dtype=np.uint8)
    frame = cv2.warpPerspective(
        board_bgr,
        homography,
        frame_size_wh,
        dst=canvas,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_TRANSPARENT,
    )
    cv2.polylines(
        frame,
        [np.rint(corners).astype(np.int32)],
        isClosed=True,
        color=(30, 30, 30),
        thickness=max(2, int(round(projected_pitch_px * 0.07))),
        lineType=cv2.LINE_AA,
    )
    pitch = projected_cell_pitch(homography, rows, cols, cell_size_px)
    return frame, corners, pitch, homography


class GeometryBenchmark:
    """Run reproducible full-solver and tracking-only synthetic experiments."""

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
        self.words = load_words(self.words_path)
        if not self.words:
            raise ValueError(f"Word list is empty: {self.words_path}")
        self._boards = {path.stem: self._load_board(path) for path in self.examples}

    def run(
        self,
        mode: str,
        *,
        pitches: tuple[int, ...] = DISTANCE_PITCHES_PX,
        rotation_angles: tuple[int, ...] = ROTATION_ANGLES_DEG,
        tilt_angles: tuple[int, ...] = TILT_ANGLES_DEG,
    ) -> dict[str, Any]:
        if mode not in ("rotation", "distance", "tilt", "tracking", "all"):
            raise ValueError("mode must be rotation, distance, tilt, tracking, or all")
        selected_modes = (
            ("rotation", "distance", "tilt", "tracking") if mode == "all" else (mode,)
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        outputs = {}
        for selected in selected_modes:
            if selected == "tracking":
                rows, summary = self._run_tracking()
            else:
                rows, summary = self._run_solver_sweep(
                    selected,
                    pitches=pitches,
                    rotation_angles=rotation_angles,
                    tilt_angles=tilt_angles,
                )
            csv_path = self.output_dir / f"{selected}_results.csv"
            self._write_csv(csv_path, rows)
            summary_path = self.output_dir / f"{selected}_summary.json"
            summary_data = {
                "mode": selected,
                "synthetic_only": True,
                "acceptance_letter_accuracy": ACCEPTANCE_LETTER_ACCURACY,
                "frame_size_wh": list(self.frame_size_wh),
                "results_csv": csv_path.name,
                **summary,
            }
            summary_path.write_text(
                json.dumps(summary_data, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            outputs[selected] = summary_data
        if mode == "all":
            combined = {
                "modes": outputs,
                "synthetic_only": True,
                "real_camera_validation": "not performed; requires manual protocol",
            }
            (self.output_dir / "summary.json").write_text(
                json.dumps(combined, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            return combined
        return outputs[mode]

    def _load_board(self, path: Path) -> dict[str, Any]:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Cannot read example image: {path}")
        truth_path = self.truth_dir / f"{path.stem}.txt"
        truth = tuple(load_truth(truth_path))
        prep = process_frame(frame)
        detected = detect_grid(prep.downscaled, frame.shape)
        if detected is None:
            raise ValueError(f"Initial example detection failed: {path}")
        provisional = warp_grid(frame, detected)
        grid = rectify_square_cells(frame, provisional)
        if grid is None:
            raise ValueError(f"Initial grid-size inference failed: {path}")
        orientation = detect_orientation(build_cell_map(grid), self.words)
        if not orientation.resolved:
            raise ValueError(f"Initial orientation unresolved: {path}")
        board = orientation.selected.cell_map.warped_grid.copy()
        if board.ndim == 2:
            board = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)
        if (len(truth), len(truth[0])) != (
            orientation.selected.cell_map.rows, orientation.selected.cell_map.cols,
        ):
            raise ValueError(f"Ground-truth dimensions differ from detected example: {path}")
        return {
            "path": path,
            "frame": frame,
            "board": board,
            "rows": len(truth),
            "cols": len(truth[0]),
            "cell_size": orientation.selected.cell_map.cell_size,
            "truth": truth,
            "truth_words": search_words(truth, self.words),
        }

    def _run_solver_sweep(
        self,
        mode: str,
        *,
        pitches: tuple[int, ...],
        rotation_angles: tuple[int, ...],
        tilt_angles: tuple[int, ...],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        rows = []
        grouped = {}
        if mode == "rotation":
            experiments = (
                (name, {"rotation_deg": angle, "projected_pitch_px": 32.0})
                for name in self._boards
                for angle in rotation_angles
            )
        elif mode == "distance":
            experiments = (
                (name, {"projected_pitch_px": float(pitch)})
                for name in self._boards
                for pitch in pitches
            )
        else:
            experiments = (
                (
                    name,
                    {
                        "tilt_axis": axis,
                        "tilt_deg": angle,
                        "projected_pitch_px": 32.0,
                    },
                )
                for name in self._boards
                for axis in ("horizontal", "vertical")
                for angle in tilt_angles
            )

        for example, parameters in experiments:
            board = self._boards[example]
            frame, gt_corners, actual_pitch, gt_homography = render_projected_board(
                board["board"],
                rows=board["rows"],
                cols=board["cols"],
                cell_size_px=board["cell_size"],
                frame_size_wh=self.frame_size_wh,
                **parameters,
            )
            started = time.perf_counter()
            report = solve_image(frame, self.words_path)
            elapsed_ms = (time.perf_counter() - started) * 1000
            record = self._evaluate_solver(
                example, mode, parameters, actual_pitch, gt_corners,
                gt_homography, report, elapsed_ms,
            )
            rows.append(record)
            grouped.setdefault(example, []).append(record)
            self._save_representative(mode, example, record, frame)

        summaries = {
            example: self._summarize_solver_rows(mode, example, data)
            for example, data in grouped.items()
        }
        return rows, {
            "examples": summaries,
            "rotation_angles_deg": list(rotation_angles) if mode == "rotation" else None,
            "distance_cell_pitches_px": list(pitches) if mode == "distance" else None,
            "tilt_angles_deg": list(tilt_angles) if mode == "tilt" else None,
            "tilt_axes": ["horizontal", "vertical"] if mode == "tilt" else None,
            "physical_tilt_model": (
                "pinhole projection; centered planar board; "
                f"focal_length_px={FOCAL_LENGTH_PX:g}"
            ) if mode == "tilt" else None,
        }

    def _evaluate_solver(
        self,
        example: str,
        mode: str,
        parameters: dict[str, Any],
        source_pitch: float,
        gt_corners: np.ndarray,
        gt_homography: np.ndarray,
        report: dict[str, Any],
        elapsed_ms: float,
    ) -> dict[str, Any]:
        board = self._boards[example]
        grid = report.get("grid")
        recognized = grid.get("recognized_matrix") if grid else None
        accuracy = None
        unknown_rate = None
        if recognized is not None:
            truth = board["truth"]
            total = sum(len(row) for row in truth)
            predicted = ["".join(row) for row in recognized]
            if len(predicted) == len(truth) and all(
                len(a) == len(b) for a, b in zip(predicted, truth)
            ):
                correct = sum(
                    actual == expected
                    for pred_row, truth_row in zip(predicted, truth)
                    for actual, expected in zip(pred_row, truth_row)
                )
                accuracy = correct / total if total else None
                unknown_rate = sum(row.count("?") for row in predicted) / total

        solver_words = {item["word"]: item for item in report.get("words", [])}
        truth_words = {item.word: item for item in board["truth_words"]}
        exact_found = sorted(
            word for word, item in solver_words.items()
            if item["status"] == "FOUND" and item["method"] == "EXACT"
        )
        uncertain_found = sorted(
            word for word, item in solver_words.items()
            if item["status"] == "FOUND_WITH_UNCERTAINTY"
        )
        found = set(exact_found) | set(uncertain_found)
        expected_found = {word for word, item in truth_words.items() if item.found}
        missing = sorted(expected_found - found)
        false_found = sorted(found - expected_found)
        expected_total = len(expected_found)
        word_completeness = (
            len(found & expected_found) / expected_total if expected_total else 1.0
        )
        transforms = report.get("transforms")
        corner_errors = _corner_errors(
            gt_corners,
            transforms.get("refined_corners_image_xy") if transforms else None,
        )
        corner_error = (
            float(np.mean(corner_errors)) if corner_errors is not None else None
        )
        dimensions_correct = bool(
            grid
            and grid["rows"] == board["rows"]
            and grid["cols"] == board["cols"]
        )
        orientation = report.get("orientation") or {}
        resolved = bool(orientation.get("resolved"))
        accepted = (
            accuracy is not None
            and accuracy >= ACCEPTANCE_LETTER_ACCURACY
            and dimensions_correct
            and resolved
        )
        exact_timing = report.get("timings_ms", {}).get("exact_search")
        tolerant_timing = report.get("timings_ms", {}).get("tolerant_search")
        return {
            "example": example,
            "mode": mode,
            "status": report.get("status"),
            "grid_detected": grid is not None,
            "parameters": json.dumps(parameters, sort_keys=True),
            "ground_truth_homography": json.dumps(gt_homography.tolist()),
            "ground_truth_corners_xy": json.dumps(gt_corners.tolist()),
            "requested_pitch_px": parameters.get("projected_pitch_px"),
            "actual_source_cell_pitch_px": source_pitch,
            "rotation_deg": parameters.get("rotation_deg"),
            "tilt_axis": parameters.get("tilt_axis"),
            "tilt_deg": parameters.get("tilt_deg"),
            "detected_rows": grid.get("rows") if grid else None,
            "detected_cols": grid.get("cols") if grid else None,
            "dimensions_correct": dimensions_correct,
            "orientation_resolved": resolved,
            "orientation_correction_deg": orientation.get("selected_cw"),
            "letter_accuracy": accuracy,
            "unknown_cell_rate": unknown_rate,
            "exact_found_words": json.dumps(exact_found),
            "uncertain_found_words": json.dumps(uncertain_found),
            "missing_words": json.dumps(missing),
            "false_found_words": json.dumps(false_found),
            "word_completeness": word_completeness,
            "expected_word_count": expected_total,
            "found_word_count": len(found & expected_found),
            "corner_mean_error_px": corner_error,
            "corner_max_error_px": (
                float(np.max(corner_errors)) if corner_errors is not None else None
            ),
            "accepted": accepted,
            "solver_total_ms": elapsed_ms,
            "exact_search_ms": exact_timing,
            "tolerant_search_ms": tolerant_timing,
            "stage_timings_ms": json.dumps(report.get("timings_ms", {}), sort_keys=True),
            "recognized_matrix": json.dumps(recognized),
        }

    def _summarize_solver_rows(
        self,
        mode: str,
        example: str,
        rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        accepted = [row for row in rows if row["accepted"]]
        summary: dict[str, Any] = {
            "runs": len(rows),
            "accepted_runs": len(accepted),
            "acceptance_criterion": (
                "letter_accuracy >= 0.95, exact grid dimensions, resolved orientation"
            ),
        }
        if mode == "distance":
            passing_pitches = [
                row["actual_source_cell_pitch_px"] for row in accepted
            ]
            summary["minimum_readable_cell_pitch_px"] = (
                min(passing_pitches) if passing_pitches else None
            )
            summary["word_search_completeness_by_pitch"] = [
                {
                    "actual_source_cell_pitch_px": row["actual_source_cell_pitch_px"],
                    "word_completeness": row["word_completeness"],
                    "exact_found_words": json.loads(row["exact_found_words"]),
                    "uncertain_found_words": json.loads(row["uncertain_found_words"]),
                    "missing_words": json.loads(row["missing_words"]),
                }
                for row in rows
            ]
        elif mode == "tilt":
            maxima = {}
            isolated_maxima = {}
            for axis in ("horizontal", "vertical"):
                axis_rows = sorted(
                    (row for row in rows if row["tilt_axis"] == axis),
                    key=lambda row: row["tilt_deg"],
                )
                passed = [row["tilt_deg"] for row in axis_rows if row["accepted"]]
                isolated_maxima[axis] = max(passed) if passed else None
                contiguous = []
                for row in axis_rows:
                    if not row["accepted"]:
                        break
                    contiguous.append(row["tilt_deg"])
                maxima[axis] = max(contiguous) if contiguous else None
            summary["maximum_supported_tilt_deg_by_axis"] = maxima
            summary["highest_isolated_passing_tilt_deg_by_axis"] = isolated_maxima
            summary["word_search_completeness_by_axis_angle"] = [
                {
                    "axis": row["tilt_axis"],
                    "tilt_deg": row["tilt_deg"],
                    "word_completeness": row["word_completeness"],
                    "exact_found_words": json.loads(row["exact_found_words"]),
                    "uncertain_found_words": json.loads(row["uncertain_found_words"]),
                    "missing_words": json.loads(row["missing_words"]),
                }
                for row in rows
            ]
        elif mode == "rotation":
            summary["rotation_acceptance_by_angle"] = [
                {
                    "rotation_deg": row["rotation_deg"],
                    "accepted": row["accepted"],
                    "letter_accuracy": row["letter_accuracy"],
                    "corner_mean_error_px": row["corner_mean_error_px"],
                    "word_completeness": row["word_completeness"],
                }
                for row in rows
            ]
        summary["median_solver_ms"] = (
            statistics.median(row["solver_total_ms"] for row in rows) if rows else None
        )
        return summary

    def _run_tracking(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        sequence_definitions = {
            "gradual_rotation": [
                {"rotation_deg": angle, "projected_pitch_px": 32.0}
                for angle in (0, 5, 10, 15, 20, 25, 30)
            ],
            "increasing_decreasing_scale": [
                {"rotation_deg": 0.0, "projected_pitch_px": pitch}
                for pitch in (24, 28, 32, 36, 40, 36, 32, 28, 24)
            ],
            "gradual_horizontal_tilt": [
                {"tilt_axis": "horizontal", "tilt_deg": angle,
                 "projected_pitch_px": 40.0}
                for angle in (0, 5, 10, 15, 20, 25, 20, 15, 10, 5, 0)
            ],
            "gradual_vertical_tilt": [
                {"tilt_axis": "vertical", "tilt_deg": angle,
                 "projected_pitch_px": 40.0}
                for angle in (0, 5, 10, 15, 20, 25, 20, 15, 10, 5, 0)
            ],
        }
        output = []
        summary = {}
        for example, board in self._boards.items():
            example_sequences = {}
            for sequence_name, steps in sequence_definitions.items():
                frames = []
                gt_corners = []
                pitches = []
                for parameters in steps:
                    frame, corners, pitch, _ = render_projected_board(
                        board["board"],
                        rows=board["rows"],
                        cols=board["cols"],
                        cell_size_px=board["cell_size"],
                        frame_size_wh=self.frame_size_wh,
                        **parameters,
                    )
                    frames.append(frame)
                    gt_corners.append(corners)
                    pitches.append(pitch)
                rows, metrics = self._track_sequence(
                    example, sequence_name, frames, gt_corners, pitches, board,
                )
                output.extend(rows)
                example_sequences[sequence_name] = metrics
            summary[example] = example_sequences
        return output, {"sequences": summary}

    def _track_sequence(
        self,
        example: str,
        sequence_name: str,
        frames: list[np.ndarray],
        ground_truth_corners: list[np.ndarray],
        pitches: list[float],
        board: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        first = frames[0]
        detection_started = time.perf_counter()
        prep = process_frame(first)
        detected = detect_grid(prep.downscaled, first.shape)
        detection_ms = (time.perf_counter() - detection_started) * 1000
        if detected is None:
            record = {
                "example": example,
                "mode": "tracking",
                "sequence": sequence_name,
                "frame_index": 0,
                "tracking_valid": False,
                "failure_reason": "initial_detection_failed",
                "ground_truth_corner_error_px": None,
                "processing_ms": detection_ms,
                "actual_source_cell_pitch_px": pitches[0],
            }
            self._save_representative("tracking", example, record, first)
            return [record], {
                "updates": 0, "success_rate": 0.0,
                "initial_detection_success": False,
                "initial_detection_ms": detection_ms,
                "maximum_corner_error_px": None,
                "median_corner_error_px": None,
                "maximum_accumulated_drift_px": None,
                "tracking_failures": 0,
            }
        try:
            detection_started = time.perf_counter()
            provisional = warp_grid(first, detected)
            grid_width = board["cols"] * board["cell_size"]
            grid_height = board["rows"] * board["cell_size"]
            target = np.float32(
                [[0, 0], [grid_width - 1, 0],
                 [grid_width - 1, grid_height - 1], [0, grid_height - 1]]
            )
            frame_to_board = cv2.getPerspectiveTransform(
                provisional.refined_corners.astype(np.float32), target,
            )
            detection_ms = (time.perf_counter() - detection_started) * 1000 + detection_ms
            gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
            tracker = PlanarGridTracker()
            init_started = time.perf_counter()
            init_result = tracker.initialize(
                gray, provisional.refined_corners, frame_to_board,
            )
            initialize_ms = (time.perf_counter() - init_started) * 1000
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            init_result = None
            initialize_ms = 0.0
            init_error = f"{type(exc).__name__}: {exc}"
        else:
            init_error = None

        first_error = (
            _corner_error(ground_truth_corners[0], init_result.board_corners_xy)
            if init_result is not None and init_result.valid else None
        )
        first_corner_errors = (
            _corner_errors(ground_truth_corners[0], init_result.board_corners_xy)
            if init_result is not None and init_result.valid else None
        )
        records = [{
            "example": example,
            "mode": "tracking",
            "sequence": sequence_name,
            "frame_index": 0,
            "tracking_valid": bool(init_result and init_result.valid),
            "failure_reason": (
                init_error
                or (init_result.failure_reason.name if init_result and init_result.failure_reason else None)
            ),
            "ground_truth_corner_error_px": first_error,
            "ground_truth_corner_max_error_px": (
                float(np.max(first_corner_errors))
                if first_corner_errors is not None else None
            ),
            "actual_source_cell_pitch_px": pitches[0],
            "ground_truth_corners_xy": json.dumps(ground_truth_corners[0].tolist()),
            "processing_ms": initialize_ms,
            "detection_initialization_ms": detection_ms,
            "tracked_point_count": init_result.tracked_point_count if init_result else 0,
            "inlier_count": init_result.inlier_count if init_result else 0,
            "median_reprojection_error_px": init_result.median_reprojection_error_px if init_result else None,
            "p90_reprojection_error_px": init_result.p90_reprojection_error_px if init_result else None,
        }]
        successful_errors = [first_error] if first_error is not None else []
        failures = 0 if init_result and init_result.valid else 1
        reference_error = first_error

        for index in range(1, len(frames)):
            started = time.perf_counter()
            if not tracker.tracking_valid:
                result = None
                valid = False
                reason = "tracker_inactive_after_failure"
            else:
                gray = cv2.cvtColor(frames[index], cv2.COLOR_BGR2GRAY)
                result = tracker.update(gray)
                valid = result.valid
                reason = result.failure_reason.name if result.failure_reason else None
            elapsed = (time.perf_counter() - started) * 1000
            error = (
                _corner_error(ground_truth_corners[index], result.board_corners_xy)
                if result is not None and result.valid else None
            )
            corner_errors = (
                _corner_errors(ground_truth_corners[index], result.board_corners_xy)
                if result is not None and result.valid else None
            )
            if valid:
                successful_errors.append(error)
            else:
                failures += 1
            records.append({
                "example": example,
                "mode": "tracking",
                "sequence": sequence_name,
                "frame_index": index,
                "tracking_valid": valid,
                "failure_reason": reason,
                "ground_truth_corner_error_px": error,
                "ground_truth_corner_max_error_px": (
                    float(np.max(corner_errors)) if corner_errors is not None else None
                ),
                "accumulated_corner_drift_px": (
                    abs(error - reference_error)
                    if error is not None and reference_error is not None else None
                ),
                "actual_source_cell_pitch_px": pitches[index],
                "ground_truth_corners_xy": json.dumps(ground_truth_corners[index].tolist()),
                "processing_ms": elapsed,
                "detection_initialization_ms": None,
                "tracked_point_count": result.tracked_point_count if result else 0,
                "inlier_count": result.inlier_count if result else 0,
                "median_reprojection_error_px": result.median_reprojection_error_px if result else None,
                "p90_reprojection_error_px": result.p90_reprojection_error_px if result else None,
            })

        updates = max(0, len(frames) - 1)
        successful_updates = sum(
            row["tracking_valid"] for row in records[1:]
        )
        errors = [value for value in successful_errors if value is not None]
        metrics = {
            "updates": updates,
            "successful_updates": successful_updates,
            "success_rate": successful_updates / updates if updates else 0.0,
            "initial_detection_success": True,
            "initial_detection_ms": detection_ms,
            "tracker_initialization_ms": initialize_ms,
            "maximum_corner_error_px": max(errors) if errors else None,
            "median_corner_error_px": statistics.median(errors) if errors else None,
            "maximum_individual_corner_error_px": max(
                (
                    float(row["ground_truth_corner_max_error_px"])
                    for row in records
                    if row.get("ground_truth_corner_max_error_px") is not None
                ),
                default=None,
            ),
            "maximum_accumulated_drift_px": max(
                (row["accumulated_corner_drift_px"] for row in records
                 if row.get("accumulated_corner_drift_px") is not None),
                default=None,
            ),
            "tracking_failures": failures,
            "median_update_processing_ms": statistics.median(
                row["processing_ms"] for row in records[1:]
            ) if updates else None,
        }
        success_record = next((row for row in records if row["tracking_valid"]), records[0])
        fail_record = next((row for row in records if not row["tracking_valid"]), None)
        success_index = records.index(success_record)
        self._save_representative(
            "tracking", f"{example}_{sequence_name}_success",
            success_record, frames[success_index],
        )
        if fail_record is not None:
            self._save_representative(
                "tracking", f"{example}_{sequence_name}_failure",
                fail_record, frames[fail_record["frame_index"]],
            )
        return records, metrics

    def _save_representative(
        self,
        mode: str,
        example: str,
        record: dict[str, Any],
        frame: np.ndarray,
    ) -> None:
        folder = self.output_dir / "images"
        folder.mkdir(parents=True, exist_ok=True)
        outcome = "success" if record.get("accepted", record.get("tracking_valid", False)) else "failure"
        path = folder / f"{mode}_{example}_{outcome}.png"
        if not cv2.imwrite(str(path), frame):
            raise IOError(f"Cannot save benchmark image: {path}")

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
    parser.add_argument(
        "--mode",
        choices=("rotation", "distance", "tilt", "tracking", "all"),
        default="all",
    )
    parser.add_argument("--examples", nargs="+", type=Path, default=DEFAULT_EXAMPLES)
    parser.add_argument("--words", type=Path, default=DEFAULT_WORDS)
    parser.add_argument("--truth-dir", type=Path, default=DEFAULT_TRUTH_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    benchmark = GeometryBenchmark(
        examples=tuple(args.examples),
        words_path=args.words,
        truth_dir=args.truth_dir,
        output_dir=args.out,
    )
    summary = benchmark.run(args.mode)
    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"Saved experiments to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
