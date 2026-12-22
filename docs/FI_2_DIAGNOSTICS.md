# FI.2 diagnostics

Run from the repository root in PowerShell.

```powershell
.\.venv_cv\Scripts\python.exe -B -m ar_wordsearch --source 0 --words words.txt --width 1280 --height 720 --debug --profile
```

Check the console for the actual first frame dimensions and the requested camera dimensions. Debug shows the current frame dimensions, including any later change. Keep smoothing and protection enabled for the integrated test.

## Capture and loss

The normal HUD uses its existing status line for capture guidance. Hold the full board steady until prompted to press B. Check the paper is uncovered before pressing B. The application cannot verify this for you. B evaluates the original frame paired with the displayed result. It never schedules a future capture.

Each B request prints one result with its frame ID. D toggles the debug strip. Read the current B readiness separately from the last B outcome and last reference loss. These last events persist until superseded. A previous capture or loss says nothing about whether a reference is currently available. Check the Reference field.

| Diagnostic | Interpretation and action |
| --- | --- |
| `ready` | All enrollment checks pass. Uncover the board and press B. |
| `insufficient_motion_history` | Wait for stable observations, including after a material reanchor. |
| `unstable_motion` | Hold the board and camera still. |
| `blurry` | Check focus and lighting. |
| `incomplete_visibility` | Bring every projected corner inside the image. Even fractional overhang fails. |
| `invalid_geometry` | Improve board framing and perspective. |
| `tracking_loss`, `unresolved_orientation`, `untrusted_results` | Allow tracking, orientation and trusted results to recover. |
| `replacement_suspected`, `confirmed_replacement` | Wait for verification or rereading. |

`BoardOcclusionDetector.reference_readiness(frame, raw)` is a read-only probe. The probe, update and boolean `capture_reference` use the same inspection. The HUD reuses the current update's result. When several checks fail, B reports the primary blocker. Debug lists all current quality rejection reasons. A dash pair indicates unavailable information.

Current quality and cached trust are independent. Blur, motion or incomplete visibility alone can reject B while preserving an existing reference. Invalid geometry or trust still clears the reference immediately. Manual reset, orientation change, generation change and incompatible geometry are recorded separately. Empty resets never overwrite a previous loss. Missing masks still suppress all protected paths.

## Generation events

`raw.metrics["last_generation_transition"]` and `solver.metrics_snapshot()` expose the latest transition. Dimensions are detector (rows, columns) before semantic rotation. Debug shows the triggering frame, generation numbers, shapes and trigger.

| Trigger | Meaning |
| --- | --- |
| `manual_reset` | R after the indicated frame. New dimensions are unknown. Before any frame the ID is -1. |
| `scheduled_dimension_change` | A scheduled detection disagreed with the active grid. |
| `reacquired_dimension_change` | A newly acquired candidate differed from the last known grid. |
| `confirmed_replacement` | The content detector confirmed a replacement while retaining geometry. |

Debug retains the last material reanchor displacement in camera pixels and its frame ID until another material correction or reset. A material correction is one that reset quality history under the existing solver rule.

## Timing

The main FPS number is the median of up to 120 reciprocals of successive loop-start intervals. Each interval includes capture, solver, visualization, display resizing and GUI work when enabled. The first interval is unavailable until the second start. Space discards the interval spanning the pause while retaining earlier samples. R clears the FPS window. Debug also shows the latest instantaneous rate.

`--profile` prints one exit summary. It retains up to 120 calls per stage in memory, including optional GUI work when present. The outer stages cover capture, solver, overlay, pose, projection, occlusion, protection and view transforms, HUD, resizing and GUI. The nested `solver.*` values use the solver's existing positive stage timings. They overlap the outer solver time. Do not sum medians. Periodic stages can cover a longer time span than the FPS window. Stage windows span manual resets. No camera images or logs are written.

## Manual checks

1. Capture a clear, trusted reference. Move the board slightly and press B during motion. Compare the console response, Quality, Last B and Reference. Retry once stable.
2. Move the board out of view until tracking fails. Inspect Last reference loss. Bring it back and verify protected drawing waits for a new B capture.
3. Press R with a reference present. Check the manual reset event and generation increase. Reacquire and slowly rotate a rectangular board through a quarter turn. Record the displayed trigger if generation changes. A dimension event does not establish a content replacement.
4. Pause and resume with Space. Quit with Q to read stage medians. Report the actual resolution, capture conditions and enabled modes alongside measurements.

## Geometry regression fixtures

```powershell
.\.venv_cv\Scripts\python.exe -B -m unittest tests.test_diagnostics -v
```

The original FI.2 fixtures reproduced false foreground at 3 degrees and a generation change on the same rectangular puzzle. [FI.3](FI_3_GEOMETRY.md) now checks for a clear mask and stable generation on those sequences. An independent material correction still exercises quality-history rejection. Candidate ranking can differ across OpenCV builds.
