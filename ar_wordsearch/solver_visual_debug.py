"""Draw still-image diagnostics from the unified solver's result."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

from .orientation import ANGLES, rotate_image
from .perspective import transform_points
from .solver import SolverResult, _load_frame, solve_image


# OpenCV uses BGR.
BOUNDARY = (200, 125, 10)
CENTER = (180, 125, 15)
EXACT = (55, 155, 0)
TOLERANT = (0, 115, 245)
SUBSTITUTION = (155, 20, 200)
INK = (38, 38, 38)
PAPER = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def cell_centers_image(result: SolverResult) -> np.ndarray:
    """Return the centers of the corrected grid in input-image x/y pixels."""
    grid, transforms = result["grid"], result["transforms"]
    if grid is None or transforms is None:
        raise ValueError("Cell centers require a resolved grid")
    rows, cols, size = grid["rows"], grid["cols"], grid["cell_size_px"]
    row, col = np.indices((rows, cols))
    offset = (size - 1) / 2
    warped = np.column_stack((col.ravel() * size + offset, row.ravel() * size + offset))
    centers = transform_points(warped, np.asarray(transforms["warped_to_original"]))
    return centers.reshape(rows, cols, 2)


def _label(image: np.ndarray, name: str, center: np.ndarray, color: tuple[int, int, int],
           occupied: list[tuple[int, int, int, int]]) -> None:
    scale = .57
    (width, height), baseline = cv2.getTextSize(name, FONT, scale, 2)
    for dx, dy in ((8, -12), (-width - 8, -12), (8, height + 12), (-width - 8, height + 12)):
        x = int(np.clip(center[0] + dx, 3, max(3, image.shape[1] - width - 4)))
        y = int(np.clip(center[1] + dy, height + 3, max(height + 3, image.shape[0] - baseline - 4)))
        box = (x - 3, y - height - 3, x + width + 3, y + baseline + 3)
        left, top, right, bottom = box
        if all(right < x0 or x1 < left or bottom < y0 or y1 < top for x0, y0, x1, y1 in occupied):
            break
    occupied.append(box)
    cv2.putText(image, name, (x, y), FONT, scale, PAPER, 5, cv2.LINE_AA)
    cv2.putText(image, name, (x, y), FONT, scale, color, 2, cv2.LINE_AA)


def _add_legend(image: np.ndarray, result: SolverResult, input_rotation: int) -> np.ndarray:
    orientation = result["orientation"]
    correction = None if orientation is None else orientation["selected_cw"]
    angle = "UNRESOLVED" if correction is None else f"{correction} deg CW"
    lines = [
        (f"Input: {input_rotation} deg CW  |  Selected correction: {angle}", INK),
        ("Grid boundary / cell centers", BOUNDARY),
        ("Green: exact", EXACT),
        ("Orange: tolerant", TOLERANT),
        ("Magenta diamond: substituted cell", SUBSTITUTION),
    ]
    for word in result["words"]:
        if word["status"] == "FOUND":
            continue
        status = word["status"].replace("_", " ")
        descriptions = [
            f"{sub['recognized']} -> {sub['selected']} (rank {sub['candidate_rank']})"
            for match in word["matches"] for sub in match["substitutions"]
        ]
        detail = f"  |  {', '.join(descriptions)}" if descriptions else ""
        color = TOLERANT if word["status"] == "FOUND_WITH_UNCERTAINTY" else INK
        lines.append((f"{word['word']}: {status}{detail}", color))

    # Keep the source image at (0, 0) and place the legend below its raster.
    scale, line_height, padding = .65, 29, 16
    width = max(image.shape[1], max(cv2.getTextSize(line, FONT, scale, 2)[0][0]
                                   for line, _ in lines) + 2 * padding)
    canvas = np.full((image.shape[0] + len(lines) * line_height + padding, width, 3), 250, np.uint8)
    canvas[:image.shape[0], :image.shape[1]] = image
    for index, (line, color) in enumerate(lines, start=1):
        cv2.putText(canvas, line, (padding, image.shape[0] + index * line_height),
                    FONT, scale, color, 2, cv2.LINE_AA)
    return canvas


def render_diagnostic(frame: np.ndarray, result: SolverResult, input_rotation: int = 0) -> np.ndarray:
    """Annotate the solver's input raster and append a status legend."""
    image = frame.copy()
    transforms = result["transforms"]
    if transforms is None:
        return _add_legend(image, result, input_rotation)
    if result["image_size_wh"] != [frame.shape[1], frame.shape[0]]:
        raise ValueError("Frame dimensions do not match the solver result")

    boundary = np.rint(transforms["refined_corners_image_xy"]).astype(np.int32)
    cv2.polylines(image, [boundary], True, BOUNDARY, 2, cv2.LINE_AA)
    centers = np.rint(cell_centers_image(result)).astype(np.int32)
    labels = []
    markers = []
    for status, color in (("FOUND", EXACT), ("FOUND_WITH_UNCERTAINTY", TOLERANT)):
        strokes = image.copy()
        for word in result["words"]:
            if word["status"] != status:
                continue
            for match in word["matches"]:
                points = np.rint(match["image_points"]).astype(np.int32)
                cv2.polylines(strokes, [points], False, color, 4, cv2.LINE_AA)
                cv2.circle(strokes, points[0], 5, color, -1, cv2.LINE_AA)
                labels.append((word["word"], points[0], color))
                for (row, col), point in zip(match["cells"], points):
                    centers[row, col] = point
                for sub in match["substitutions"]:
                    markers.append(points[match["cells"].index(sub["cell"])])
        image = cv2.addWeighted(strokes, .65, image, .35, 0)

    for center in centers.reshape(-1, 2):
        cv2.circle(image, center, 2, CENTER, -1, cv2.LINE_AA)
    for point in markers:
        cv2.drawMarker(image, point, SUBSTITUTION, cv2.MARKER_DIAMOND, 24, 3, cv2.LINE_AA)
    occupied = []
    for name, point, color in labels:
        _label(image, name, point, color, occupied)
    return _add_legend(image, result, input_rotation)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--words", type=Path, default=Path("words.txt"))
    parser.add_argument("--out", type=Path, required=True, help="Directory for the PNG and solver JSON")
    parser.add_argument("--rotate-input", type=int, choices=ANGLES, default=0,
                        help="Rotate the full input clockwise before solving")
    args = parser.parse_args(argv)
    overlay_path = args.out / "overlay.png"

    try:
        inputs = {path.resolve() for path in (args.source, args.words)}
        if any(path.resolve() in inputs for path in (overlay_path, args.out / "solver_result.json")):
            raise ValueError("Diagnostic output paths must be different from the inputs")
        frame = _load_frame(args.source)
        if args.rotate_input:
            frame = rotate_image(frame, args.rotate_input)
        result = solve_image(frame, args.words, args.out)
        if result["error"] is not None:
            raise ValueError(f"{result['error']['stage']}: {result['error']['message']}")
        overlay = render_diagnostic(frame, result, args.rotate_input)
        ok, encoded = cv2.imencode(".png", overlay)
        if not ok:
            raise OSError("Could not encode the diagnostic PNG")
        overlay_path.write_bytes(encoded.tobytes())
    except (OSError, ValueError, cv2.error) as error:
        print(error, file=sys.stderr)
        return 1

    print(f"{result['status'].upper()} | {args.source} | input {args.rotate_input} deg CW | {overlay_path}")
    return 0 if result["status"] == "success" else 2


if __name__ == "__main__":
    raise SystemExit(main())
