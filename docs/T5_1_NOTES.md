# T5.1 — Canonical word overlays

T5.1 converts a trusted [T4 frame result](T5_HANDOFF.md) into one transparent
layer in orientation-corrected board pixels. It consumes the supplied paths
without recognizing letters, searching for words or modifying solver state.

## Public API

Create one renderer per solver stream. Pass every frame result in order,
including invalid frames, and use only the current return value.

```python
from ar_wordsearch.overlay import CanonicalOverlayRenderer, OverlayConfig

renderer = CanonicalOverlayRenderer()
config = OverlayConfig(opacity=0.38, relative_thickness=0.55)
for frame in frames:
    result = solver.process_frame(frame)
    overlay = renderer.render(result, config)
    if overlay is None:
        continue  # Hide any previous overlay.
    # T5.2 can use this layer with the same result's board_to_frame_homography.
```

`render(result)` uses the defaults shown above. The immutable configuration
accepts opacity in [0, 1] and relative thickness in (0, 1]. Invalid values
raise `ValueError`. Passing a different configuration type on a drawable
frame raises `TypeError`. The returned NumPy array is shared and read-only.
Call `overlay.copy()` if a writable image is needed.

## Geometry and drawing

For square cells of side `s`, the array shape is `(rows*s, cols*s, 4)`.
Zero-based `(row, col)` maps to pixel center
`(col*s + (s-1)/2, row*s + (s-1)/2)`. OpenCV receives doubled coordinates
with `shift=1` to preserve half pixels for even sizes. No rotation or
homography is applied.

- Exact paths use a single anti-aliased, round-ended stroke between the
  supplied endpoints after checking every intermediate cell. Uncertain
  paths use a filled dot per cell. A single letter gets one dot.
- The nominal diameter is `max(1, round(s * relative_thickness))` pixels.
  CRC32 of the uppercase word selects HSV hue and brightness at fixed
  saturation. Colors are repeatable across processes and independent of
  word order. Similar colors are possible.
- Each path uses a local 8-bit alpha mask. The output is **premultiplied
  uint8 BGRA** with transparent black outside the strokes. For mask byte
  `A`, let `a = A/255`. The source tuple is `S = (a*B, a*G, a*R, A)`.
  Each path updates all four destination channels in solver order using
  `S + (1-a)*D`, with 8-bit rounding. Crossings become more opaque and the
  later stroke contributes more color. Dense overlaps can reduce contrast.

## Current frame visibility

With the [current visibility masks](T5_4_NOTES.md), each protected render starts
from a transparent layer. The renderer clips lines, diagonal crossings and
uncertain dots against the foreground pixels before blending any color.
Cell-only inputs fall back to hiding the entire affected cell. Pass
`protect=False` for the diagnostic unmasked layer.

## Validity and cache

The renderer clears its single entry and returns `None` on tracking or trust
loss, unresolved or invalid orientation, suspected or confirmed replacement,
invalid generation or revision, absent geometry, or empty or invalid paths.
A temporary recognition-quality rejection alone preserves a trusted overlay.

Rows, columns and cell size must be positive integers. Supplied board width
and height must agree with the products. A 4096 px per-axis allocation guard
covers T2's maximum of 16 cells at 256 px. A malformed path suppresses the
entire snapshot. Each exact or uncertain word must have one in-bounds cell
per letter, a matching start and one of the eight unit directions, or
`(0, 0)` for a single letter. When search results are supplied, their word
statuses must agree with the drawable paths. Missing and ambiguous words
have no strokes.

Only requests without a visibility mask reuse a layer. The key includes `puzzle_generation`, `result_revision`, canonical geometry,
orientation, paths and configuration. Validation precedes each lookup.
Changes trigger a rebuild, including after invalidation. Camera motion,
frame ID and quality metrics do not enter the key.

## Historical verification before visibility masking

Windows, Python 3.12.10, OpenCV 4.14.0 and NumPy 2.5.5 in `.venv_cv`.

- `python -B -m unittest tests.test_overlay -v` passed all 18 synthetic tests.
- `python -B -m unittest discover -s tests -v` ran 299 tests with 298 passes,
  one failure and zero errors. The sole failure reproduced the supplied
  pre-T5 baseline in `test_tracking.TestPlanarGridTracker.test_arbitrary_in_plane_rotation_and_scaling`.
  Maximum corner error was 5.22795 px against the existing limit of 3.5 px.
- A headless smoke check fed each repository example repeatedly to
  `LiveSolver` with a zero sharpness threshold. Both yielded eight trusted
  paths, reused the layer on the next frame and hid it after reset.

### Isolated renderer timing

Synthetic boards used 64 px cells and the default configuration. Eight paths
covered all directions, with seven exact words and one uncertain word
(`EDGE`), each four to six letters long. Inputs were prepared before timing
with `perf_counter_ns`. After 20 warm-up samples per case, the table reports
medians of 101 samples. Rebuilds changed the revision on each call. Cache
hits used the unchanged result and averaged 100 calls per sample.

| Grid | Raster (px) | Rebuild (ms) | Cache hit (µs) |
|---|---|---:|---:|
| 10 × 10 | 640 × 640 | 3.940 | 13.345 |
| 12 × 12 | 768 × 768 | 3.937 | 13.041 |
| 16 × 16 | 1024 × 1024 | 3.778 | 13.902 |

These measurements exclude capture, solving, projection and display.
They establish neither real-camera readability nor integrated application FPS.

## T5.2 handoff

Skip projection when the layer or current `board_to_frame_homography` is
absent. Otherwise warp all four channels together each frame, using linear
interpolation and a transparent zero border. Composite onto BGR in floating
point as `warped_bgr + (1 - warped_alpha/255) * frame_bgr`. The stored color
already includes alpha. For the current display pipeline see [T5.4](T5_4_NOTES.md).
