"""T5.5: append a read-only view of the current solver and display settings."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .live_solver import LiveFrameResult
from .occlusion import OcclusionResult
from .projection import _validate_image
from .state_machine import SolverState


@dataclass(frozen=True)
class HudConfig:
    """Report the caller's selected modes. Hints are opt-in for the T5.6 loop."""

    smoothing: bool = False
    protection: bool = False
    show_hints: bool = False
    readiness: str | None = None


_WIDTH, _MARGIN = 368, 20
_RIGHT = _WIDTH - _MARGIN
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_PANEL, _RULE = (32, 27, 24), (70, 61, 55)
_WHITE, _GRAY = (248, 245, 240), (184, 174, 166)
_GREEN, _AMBER, _RED = (163, 222, 97), (89, 198, 255), (143, 138, 241)
_BLUE, _VIOLET = (255, 202, 128), (255, 167, 201)
_WORDS = {
    "exact": ("Exact", _GREEN),
    "uncertain": ("Uncertain", _AMBER),
    "not_found": ("Not found", _RED),
    "ambiguous": ("Ambiguous", _VIOLET),
    "pending": ("Pending", _GRAY),
}
_STATES = {
    SolverState.SEARCH: ("Fit the whole grid in view", _BLUE),
    SolverState.LOCK: ("Hold still to confirm the grid", _AMBER),
    SolverState.READ: ("Reading letters - hold still", _BLUE),
    SolverState.TRACK: ("Following the board", _GREEN),
    SolverState.LOST: ("Bring the grid back into view", _RED),
}
_NO_MASK = {
    "no_reference": "No reference",
    "invalid_result": "Board unavailable",
    "insufficient_view": "Too little visible",
    "excessive_change": "Too much change",
}


def _trusted(raw: LiveFrameResult) -> bool:
    cache = raw.cache_result
    context = cache.context_identity if cache else None
    return (raw.state is SolverState.TRACK and raw.tracking_valid
            and raw.results_trusted and raw.orientation_resolved
            and not raw.replacement_suspected and not raw.replacement_confirmed
            and (cache is None or cache.cache_valid)
            and (context is None or context.puzzle_generation == raw.puzzle_generation))


def _mask_label(finding: OcclusionResult | None, shape: tuple[int, int],
                reference: bool | None, trusted: bool):
    if finding is None:
        return "Unavailable", _GRAY
    if finding.status in _NO_MASK:
        return "None - " + _NO_MASK[finding.status], _AMBER
    mask = finding.mask
    if (trusted and reference is not False and isinstance(mask, np.ndarray)
            and mask.dtype == np.uint8 and mask.shape == shape):
        if finding.status == "clear":
            return "Clear", _GREEN
        if finding.status == "foreground":
            return "Foreground detected", _BLUE
    return "Unavailable", _GRAY


def _text(panel, text, x, y, color=_WHITE, scale=.48, *, right=False, limit=None, weight=1):
    """Fit variable labels in pixels. Bound work even for very long words."""
    def width(value):
        return cv2.getTextSize(value, _FONT, scale, weight)[0][0]

    if limit is not None and (len(text) > 64 or width(text) > limit):
        end = min(64, len(text))
        while end and width(text[:end] + "...") > limit:
            end -= 1
        text = text[:end] + "..."
    if right:
        x -= width(text)
    cv2.putText(panel, text, (x, y), _FONT, scale, color, weight, cv2.LINE_AA)


_REFERENCE_HINTS = {
    "insufficient_motion_history": "B - hold still to build history",
    "unstable_motion": "B - steady the board",
    "blurry": "B - check focus and lighting",
    "incomplete_visibility": "B - fit all four corners in view",
    "invalid_geometry": "B - face the board to the camera",
    "unresolved_orientation": "B - hold still for orientation",
    "untrusted_results": "B - wait for trusted results",
}


def _draw_status(panel, raw, trusted, fps, config, reference, mask):
    message, color = _STATES[raw.state]
    if raw.replacement_suspected:
        message, color = "Checking for a new puzzle", _AMBER
    elif raw.replacement_confirmed and raw.state is SolverState.READ:
        message = "Reading a new puzzle"
    elif config.readiness in _REFERENCE_HINTS:
        message, color = _REFERENCE_HINTS[config.readiness], _AMBER
    elif raw.state is SolverState.TRACK and not trusted:
        message, color = "Waiting for trusted results", _AMBER
    elif raw.state is SolverState.READ and raw.status == "quality_rejected":
        message = "Hold still and check focus"
    elif trusted and reference is False and (config.protection or config.readiness == "ready"):
        message, color = "Uncover board and press B for AR", _AMBER
    elif trusted and config.readiness == "ready":
        message = "Uncover board - B to recapture"
    cv2.circle(panel, (26, 32), 6, color, -1, cv2.LINE_AA)
    _text(panel, raw.state.name, 45, 41, color, .86, weight=2)
    rate = f"{fps:.1f}" if fps is not None and math.isfinite(fps) and fps >= 0 else "--"
    _text(panel, rate + " FPS", _RIGHT, 39, _WHITE, .54, right=True, limit=145)
    _text(panel, message, _MARGIN, 70, _GRAY, .52, limit=_RIGHT - _MARGIN)

    rows, cols = raw.canonical_rows, raw.canonical_cols
    grid = f"{rows} x {cols}" if raw.tracking_valid and rows and cols else "--"
    ref = "--" if reference is None else ("Ready" if reference else "None")
    fields = (
        ("Tracking", "Valid" if raw.tracking_valid else "Invalid",
         _GREEN if raw.tracking_valid else _GRAY),
        ("Grid", grid, _WHITE),
        ("Results", "Trusted" if trusted else "Pending", _GREEN if trusted else _GRAY),
        ("Smoothing", "ON" if config.smoothing else "OFF", _WHITE),
        ("Occlusion", "ON" if config.protection else "OFF", _WHITE),
        ("Reference", ref, _WHITE),
    )
    for i, (name, value, tint) in enumerate(fields):
        x, y = _MARGIN + (i % 2) * 178, 107 + (i // 2) * 29
        _text(panel, name, x, y, _GRAY)
        _text(panel, value, x + 150, y, tint, right=True, limit=70)
    _text(panel, "Mask", _MARGIN, 194, _GRAY)
    _text(panel, mask[0], _RIGHT, 194, mask[1], right=True)
    cv2.line(panel, (_MARGIN, 215), (_RIGHT, 215), _RULE)


def _draw_words(panel, words, results, bottom):
    # Join by word, never by row position or by the presence of a drawable path.
    by_word = {item.word: item.status for item in results if item.status in _WORDS}
    statuses = [by_word.get(word, "pending") for word in words]
    _text(panel, f"Words ({len(words)})", _MARGIN, 249, _WHITE, .62, weight=2, limit=139)
    if not words:
        _text(panel, "No words requested", _MARGIN, 285, _GRAY)
        return
    pending = statuses.count("pending")
    exact, uncertain = statuses.count("exact"), statuses.count("uncertain")
    if pending:
        summary = f"{pending} pending"
    elif len(words) > 99:
        summary = f"{exact + uncertain} found"
    else:
        summary = f"{exact} exact / {uncertain} uncertain"
    _text(panel, summary, _RIGHT, 249, _GRAY, .45, right=True, limit=182)

    first = 284
    space = bottom - 20 - first
    step = max(26, min(33, space // max(1, len(words) - 1)))
    capacity = 1 + space // step
    visible = capacity - 1 if len(words) > capacity else len(words)
    for i in range(visible):
        y = first + i * step
        label, color = _WORDS[statuses[i]]
        cv2.circle(panel, (24, y - 6), 4, color, -1, cv2.LINE_AA)
        tint = _GRAY if statuses[i] == "pending" else _WHITE
        _text(panel, words[i], 41, y, tint, .54, limit=197)
        _text(panel, label, _RIGHT, y, color, right=True)
    if visible < len(words):
        _text(panel, f"+ {len(words) - visible} more words", _MARGIN, first + visible * step, _GRAY)


def _draw_hints(panel, top):
    cv2.line(panel, (_MARGIN, top), (_RIGHT, top), _RULE)
    for i, (key, action) in enumerate((
        ("B", "Set reference"), ("S", "Smoothing"),
        ("O", "Protection"), ("M", "Mask view"),
        ("R", "Reset"), ("Q / Esc", "Exit"),
        ("Space", "Pause"), ("D", "Debug"),
    )):
        x, y = _MARGIN + (i % 2) * 178, top + 32 + (i // 2) * 29
        _text(panel, key, x, y, _BLUE, .46)
        _text(panel, action, x + (24 if len(key) == 1 else 67), y, _GRAY, .46)


def render_hud(
    ar_frame: np.ndarray, raw: LiveFrameResult, words: Sequence[str], *,
    fps: float | None = None, config: HudConfig = HudConfig(),
    reference_available: bool | None = None, occlusion: OcclusionResult | None = None,
) -> np.ndarray:
    """Append a 368 px panel to an independent, native-scale uint8 BGR copy.

    Supply the current raw result, normalized requested words (solver.words),
    optional complete-loop FPS and the same frame's T5.4 detector information.
    Frames shorter than 480 px are vertically centered on a dark background.
    No input, image, mask or puzzle state is retained between calls.
    """
    _validate_image(ar_frame, 3, "ar_frame")
    height, width = ar_frame.shape[:2]
    pad = max(0, 480 - height)
    display = cv2.copyMakeBorder(ar_frame, pad // 2, pad - pad // 2, 0, _WIDTH,
                                 cv2.BORDER_CONSTANT, value=_PANEL)
    panel = display[:, width:]
    trusted = _trusted(raw)
    mask = _mask_label(occlusion, (height, width), reference_available, trusted)
    _draw_status(panel, raw, trusted, fps, config, reference_available, mask)
    bottom = len(panel) - (144 if config.show_hints else 0)
    _draw_words(panel, words, raw.search_results if trusted else (), bottom)
    if config.show_hints:
        _draw_hints(panel, bottom)
    return display
