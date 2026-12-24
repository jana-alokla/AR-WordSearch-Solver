# T5.5 — AR status and word panel

[render_hud](../ar_wordsearch/hud.py) takes the final composited BGR view and
the current raw [LiveFrameResult](T5_HANDOFF.md). It returns an independent
`uint8` BGR display. The current cell mask comes from the same
solver result. The HUD has no camera, window, keyboard or puzzle history.

## Calling the HUD

```python
from ar_wordsearch.hud import HudConfig, render_hud

config = HudConfig(smoothing=smooth, protection=protect, show_hints=True)
display = render_hud(
    view, raw, solver.words, fps=loop_fps, config=config,
)
```

- Supply the normalized sequence from `load_words` or the solver constructed
  with it. An empty sequence is valid for display. Pass the original solver
  result even when projection used a smoothed copy.
- The frozen configuration flags default to false. Smoothing and
  protection report the caller's settings. They do not process the image.
  Apply any mirroring to the finished viewport before adding the HUD.
- The optional `fps` is the measured complete-loop rate. Missing, negative
  or nonfinite rates display as `-- FPS`. Use the same result for drawing
  and reporting the cell mask.

## Layout and interpretation

A single OpenCV border copy places the original pixels at the left and
reserves 368 px at the right. Only the panel slice receives text and marks.
For input width W and height H, output shape is
`(max(H, 480), W + 368, 3)`. The image starts at x = 0 and
y = `max(0, 480 - H) // 2`. Small inputs get vertical padding.
The application may need to fit the completed window to smaller screens.

The header uses `SolverState.name` and short guidance for SEARCH, LOCK, READ,
TRACK and LOST. Fixed messages avoid rendering arbitrary diagnostic strings.
The tracking flag is independent of result trust. Grid size uses canonical
rows then columns when tracking is valid and both are available.

**Occlusion** reports the protection switch. **Covered** counts the
cells excluded by the current mask, including when display protection
is off. **Mask** shows Clear, Foreground detected or Unavailable. Missing
or invalid results cannot report a clear board.

**Words** stay in request order. Each call joins only current search results
by word. Trust requires TRACK, valid tracking, resolved orientation,
`results_trusted` and no suspected or confirmed replacement. If supplied,
the cache must be valid and its context generation must match. A temporary
quality rejection alone leaves trusted results visible.

| Search status | Label | Color |
|---|---|---|
| `exact` | Exact | Stroke color with green status |
| `uncertain` | Uncertain | Stroke color with amber status |
| `not_found` | Not found | Muted red |
| `ambiguous` | Ambiguous | Violet |
| Untrusted, absent or unknown | Pending | Gray |

Counts cover all requests, including hidden rows. The total is paired with
the pending count while results are incomplete. Otherwise the panel shows
exact and uncertain counts, combined as found for lists above 99 words.
Rows use 26–33 px spacing. Long words receive an ellipsis and overflow
reserves a row for the number of hidden words. There is no scrolling.
Hints reserve the last 144 px when enabled.

## Application keys

The [integrated application](../README.md#2-run-the-integrated-application)
enables these hints and handles the keys.

| Key | Action |
|---|---|
| S | Toggle display smoothing |
| O | Toggle occlusion protection |
| M | Toggle mask diagnostics |
| D | Toggle geometry diagnostics |
| P | Save a snapshot |
| R | Reset |
| Space | Pause or resume |
| Q / Esc | Exit |

## Visual preview

From the repository root, paste the complete block into PowerShell.
It uses the [synthetic test fixture](../tests/test_hud.py) with real T4
result types, T5.1 strokes, T5.2 projection and T5.4 clear-board masking.
The letters, statuses and **24.0 FPS are sample data**. The preview shows
a 1208 × 720 image. Press any key in the window to close it. The displayed
T5.6 actions are inactive. No camera or saved images are involved.

```powershell
@'
import cv2
import numpy as np

from ar_wordsearch.hud import HudConfig, render_hud
from dataclasses import replace
from ar_wordsearch.occlusion import detect_occluded_cells
from ar_wordsearch.overlay import CanonicalOverlayRenderer
from ar_wordsearch.projection import project_and_composite
from tests.test_hud import WORDS, sample_result

raw = sample_result(width=840)
frame = np.full((720, raw.image_width, 3), (66, 60, 53), np.uint8)
left = (raw.image_width - 720) // 2
cv2.rectangle(frame, (left - 24, 36), (left + 743, 683), (240, 246, 249), -1)
cv2.rectangle(frame, (left, 60), (left + 719, 659), (81, 72, 60), 2)
letters = np.random.default_rng(55).choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), (10, 12))
for path in raw.canonical_paths:
    for cell, letter in zip(path.cells, path.word):
        letters[cell] = letter
for (r, c), letter in np.ndenumerate(letters):
    (w, h), _ = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, .94, 2)
    origin = (left + 60*c + 30 - w//2, 60*r + 90 + h//2)
    cv2.putText(frame, letter, origin, cv2.FONT_HERSHEY_SIMPLEX, .94,
                (54, 46, 37), 2, cv2.LINE_AA)

board = frame[60:660, left:left + 720]
raw = replace(raw, occluded_cells=detect_occluded_cells(board, 10, 12))
layer = CanonicalOverlayRenderer().render(raw)
view = project_and_composite(frame, layer, raw)
config = HudConfig(smoothing=False, protection=True, show_hints=True)
display = render_hud(view, raw, WORDS, fps=24.0, config=config)

try:
    cv2.imshow("T5.5 preview - sample data and FPS - planned keys only", display)
    cv2.waitKey(0)
finally:
    cv2.destroyAllWindows()
'@ | .\.venv_cv\Scripts\python.exe -B -
```

## Verification

Run `python -B -m unittest tests.test_hud tests.test_application -v` for
panel layout, mask state, keyboard handling and protected startup.
