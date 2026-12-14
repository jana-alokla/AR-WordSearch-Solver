"""Solve a still-image word search and project the results to input pixels."""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Literal, TypedDict

import cv2
import numpy as np

from .cell_map import CellMap, build_cell_map
from .grid_detection import detect_grid
from .grid_size import rectify_square_cells
from .orientation import detect_orientation
from .perspective import warp_grid
from .preprocessing import process_frame
from .tolerant_search import SearchResult, Substitution, complete_search
from .word_search import Match, load_words


class GridOutput(TypedDict):
    rows: int
    cols: int
    cell_size_px: int
    recognized_matrix: list[list[str]] | None


class OrientationEvidence(TypedDict):
    angle_cw: int
    exact_words: int
    mean_confidence: float
    elapsed_ms: float


class OrientationOutput(TypedDict):
    selected_cw: int | None
    resolved: bool
    reason: str
    tied_angles_cw: list[int]
    trials: list[OrientationEvidence]


class TransformOutput(TypedDict):
    cell_index_base: Literal[0]
    cell_coordinate_order: Literal["row,col"]
    pixel_coordinate_order: Literal["x,y"]
    warped_size_wh: list[int]
    original_to_warped: list[list[float]]
    warped_to_original: list[list[float]]
    refined_corners_image_xy: list[list[float]]


class SubstitutionOutput(TypedDict):
    cell: list[int]
    recognized: str
    selected: str
    candidate_rank: int
    top1_score: float
    candidate_score: float
    score_gap: float


class MatchOutput(TypedDict):
    start: list[int]
    direction: list[int]
    cells: list[list[int]]
    warped_points: list[list[float]]
    image_points: list[list[float]]
    substitutions: list[SubstitutionOutput]


class WordOutput(TypedDict):
    word: str
    status: Literal[
        "FOUND", "FOUND_WITH_UNCERTAINTY", "NOT_FOUND", "AMBIGUOUS", "ORIENTATION_UNRESOLVED"
    ]
    method: Literal["EXACT", "TOLERANT"] | None
    matches: list[MatchOutput]
    rejected_paths: int


class SolverError(TypedDict):
    code: str
    stage: str
    message: str


class SolverResult(TypedDict):
    schema_version: int
    status: Literal["success", "orientation_ambiguous", "error"]
    source: str
    image_size_wh: list[int] | None
    grid: GridOutput | None
    orientation: OrientationOutput | None
    transforms: TransformOutput | None
    words: list[WordOutput]
    timings_ms: dict[str, float | None]
    summary: dict[str, int]
    error: SolverError | None


_STAGES = (
    "image_loading", "word_loading", "preprocessing", "grid_detection",
    "perspective", "grid_size", "cell_mapping", "orientation",
    "letter_recognition", "exact_search", "tolerant_search", "result_generation", "total",
)


class _SolveFailure(Exception):
    def __init__(self, code: str, stage: str, message: str) -> None:
        super().__init__(message)
        self.details: SolverError = {"code": code, "stage": stage, "message": message}


@contextmanager
def _measure(timings: dict[str, float | None], stage: str) -> Iterator[None]:
    start = perf_counter()
    try:
        yield
    except (OSError, ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        code = {"image_loading": "invalid_image", "word_loading": "invalid_words"}.get(
            stage, "processing_failed"
        )
        raise _SolveFailure(code, stage, str(exc)) from exc
    finally:
        if timings[stage] is None:
            timings[stage] = (perf_counter() - start) * 1000


def _load_frame(source: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(source, np.ndarray):
        frame = source
    else:
        # Decode bytes for Unicode paths and keep the encoded pixel axes for AR.
        encoded = Path(source).read_bytes()
        flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        frame = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), flags) if encoded else None
    if (frame is None or frame.ndim != 3 or frame.shape[2] != 3
            or frame.dtype != np.uint8 or not frame.size):
        raise ValueError("Expected a readable still image or a nonempty uint8 BGR frame")
    return frame


def _match_output(
    match: Match, cmap: CellMap, substitutions: tuple[Substitution, ...] = (),
) -> MatchOutput:
    path = [cmap.cells[cell] for cell in match.cells]
    return {
        "start": list(match.start),
        "direction": list(match.direction),
        "cells": [list(cell) for cell in match.cells],
        "warped_points": [list(cell.center_grid) for cell in path],
        "image_points": [list(cell.center_frame) for cell in path],
        "substitutions": [{
            "cell": list(sub.cell),
            "recognized": sub.observed,
            "selected": sub.replacement,
            "candidate_rank": sub.rank,
            "top1_score": sub.top1_score,
            "candidate_score": sub.candidate_score,
            "score_gap": sub.score_gap,
        } for sub in substitutions],
    }


def _word_output(result: SearchResult, cmap: CellMap) -> WordOutput:
    item: WordOutput = {
        "word": result.word, "status": "NOT_FOUND", "method": None,
        "matches": [], "rejected_paths": result.rejected_paths,
    }
    if result.status == "exact":
        item["status"] = "FOUND"
        item["method"] = "EXACT"
        item["matches"] = [_match_output(match, cmap) for match in result.exact_matches]
    elif result.status == "uncertain":
        item["status"] = "FOUND_WITH_UNCERTAINTY"
        item["method"] = "TOLERANT"
        item["matches"] = [
            _match_output(path.match, cmap, path.substitutions) for path in result.tolerant_matches
        ]
    elif result.status == "ambiguous":
        item["status"] = "AMBIGUOUS"
        item["method"] = "TOLERANT"
    return item


def _solve(source: str | Path | np.ndarray, words_path: str | Path, result: SolverResult) -> None:
    timings = result["timings_ms"]
    with _measure(timings, "image_loading"):
        frame = _load_frame(source)
        height, width = frame.shape[:2]
        result["image_size_wh"] = [width, height]
    with _measure(timings, "word_loading"):
        words = load_words(words_path)
        if not words:
            raise ValueError("Word list is empty")
    with _measure(timings, "preprocessing"):
        prep = process_frame(frame)
    with _measure(timings, "grid_detection"):
        corners = detect_grid(prep.downscaled, frame.shape)
    if corners is None:
        raise _SolveFailure("grid_not_found", "grid_detection", "No grid met the detection threshold")
    with _measure(timings, "perspective"):
        provisional = warp_grid(frame, corners)
    with _measure(timings, "grid_size"):
        grid = rectify_square_cells(frame, provisional)
    if grid is None:
        raise _SolveFailure("grid_size_uncertain", "grid_size", "Could not infer reliable grid dimensions")
    with _measure(timings, "cell_mapping"):
        base = build_cell_map(grid)
    with _measure(timings, "orientation"):
        orientation = detect_orientation(base, words, timings_ms=timings)

    search_results: tuple[SearchResult, ...] = ()
    if orientation.resolved:
        selected = orientation.selected
        if all(word.found for word in selected.words):
            search_results = tuple(
                SearchResult(word.word, "exact", exact_matches=word.matches) for word in selected.words
            )
        else:
            with _measure(timings, "tolerant_search"):
                search_results = complete_search(selected.readings, selected.words)

    with _measure(timings, "result_generation"):
        result["orientation"] = {
            "selected_cw": orientation.selected.angle if orientation.resolved else None,
            "resolved": orientation.resolved,
            "reason": orientation.reason,
            "tied_angles_cw": list(orientation.tied_angles),
            "trials": [{
                "angle_cw": trial.angle, "exact_words": trial.found_count,
                "mean_confidence": trial.mean_confidence, "elapsed_ms": trial.elapsed_ms,
            } for trial in orientation.trials],
        }
        cmap = orientation.selected.cell_map if orientation.resolved else base
        result["grid"] = {
            "rows": cmap.rows, "cols": cmap.cols, "cell_size_px": cmap.cell_size,
            "recognized_matrix": [list(row) for row in orientation.selected.matrix]
            if orientation.resolved else None,
        }
        if not orientation.resolved:
            result["status"] = "orientation_ambiguous"
            result["summary"]["unresolved"] = len(words)
            result["words"] = [{
                "word": word, "status": "ORIENTATION_UNRESOLVED", "method": None,
                "matches": [], "rejected_paths": 0,
            } for word in words]
            return

        warp_height, warp_width = cmap.warped_grid.shape[:2]
        result["transforms"] = {
            "cell_index_base": 0, "cell_coordinate_order": "row,col", "pixel_coordinate_order": "x,y",
            "warped_size_wh": [warp_width, warp_height],
            "original_to_warped": cmap.homography.tolist(),
            "warped_to_original": cmap.inverse_homography.tolist(),
            "refined_corners_image_xy": provisional.refined_corners.tolist(),
        }
        result["words"] = [_word_output(word, cmap) for word in search_results]
        summary_key = {"exact": "exact", "uncertain": "tolerant",
                       "not_found": "not_found", "ambiguous": "ambiguous"}
        for word in search_results:
            result["summary"][summary_key[word.status]] += 1


def _write_result(directory: Path, result: SolverResult, source: str | Path | np.ndarray,
                  words_path: str | Path) -> None:
    destination = directory / "solver_result.json"
    inputs = [Path(words_path)]
    if not isinstance(source, np.ndarray):
        inputs.append(Path(source))
    if destination.resolve() in (path.resolve() for path in inputs):
        raise ValueError("The output JSON path must be different from the inputs")
    directory.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as file:
            temporary = Path(file.name)
            json.dump(result, file, indent=2, allow_nan=False, ensure_ascii=False)
            file.write("\n")
        temporary.replace(destination)
    except (OSError, ValueError):
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def solve_image(
    source: str | Path | np.ndarray, words_path: str | Path, out_dir: str | Path | None = None,
) -> SolverResult:
    """Solve a still image or uint8 BGR frame without changing the input.

    Return JSON-compatible data and, if requested, write solver_result.json.
    Cell coordinates are zero-based row/column. Path points are pixel-center
    x/y coordinates in input or corrected-warp space, in word order.
    Expected input, detection and output failures are returned as data.
    """
    start = perf_counter()
    result: SolverResult = {
        "schema_version": 1, "status": "success",
        "source": "<array>" if isinstance(source, np.ndarray) else str(source),
        "image_size_wh": None, "grid": None, "orientation": None, "transforms": None,
        "words": [], "timings_ms": dict.fromkeys(_STAGES),
        "summary": {"exact": 0, "tolerant": 0, "not_found": 0, "ambiguous": 0, "unresolved": 0},
        "error": None,
    }
    try:
        _solve(source, words_path, result)
    except _SolveFailure as exc:
        result["status"] = "error"
        result["error"] = exc.details
    result["timings_ms"]["total"] = (perf_counter() - start) * 1000
    if out_dir is not None:
        try:
            _write_result(Path(out_dir), result, source, words_path)
        except (OSError, ValueError) as exc:
            prior_error = result["error"]
            message = str(exc)
            if prior_error:
                message = f"{message}. Solve error [{prior_error['code']}] {prior_error['message']}"
            result["status"] = "error"
            result["error"] = {"code": "output_write_failed", "stage": "output", "message": message}
    return result


def main(argv: list[str] | None = None) -> int:
    """Run the still-image CLI and return its exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Still-image path")
    parser.add_argument("--words", type=Path, required=True, help="UTF-8 word list")
    parser.add_argument("--out", type=Path, required=True, help="Directory for solver_result.json")
    args = parser.parse_args(argv)
    result = solve_image(args.source, args.words, args.out)
    print(f"{result['status'].upper()} | {result['source']}")
    if result["orientation"] is not None:
        orientation = result["orientation"]
        correction = orientation["selected_cw"]
        angle = f"CW {correction} deg" if correction is not None else "unresolved"
        print(f"Orientation {angle} | {orientation['reason']}")
    for word in result["words"]:
        print(f"{word['word']} | {word['status']}")
    print(" | ".join(
        f"{stage} {ms:.2f} ms" if ms is not None else f"{stage} skipped"
        for stage, ms in result["timings_ms"].items()
    ))
    error = result["error"]
    if error is not None:
        print(f"{error['code']} [{error['stage']}] {error['message']}", file=sys.stderr)
    if error is None or error["stage"] != "output":
        print(f"Saved {args.out / 'solver_result.json'}")
    return {"success": 0, "error": 1, "orientation_ambiguous": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
