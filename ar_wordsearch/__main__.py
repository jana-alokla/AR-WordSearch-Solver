"""Run the streaming solver and its AR display."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from .diagnostics import LoopRate, StageProfile
from .hud import HudConfig, render_hud
from .live_solver import LiveFrameResult, LiveSolver, LiveSolverConfig
from .live_solver_debug import fit_display
from .occlusion import BoardOcclusionDetector, apply_occlusion
from .occlusion_capture import FrameTrace, describe
from .overlay import CanonicalOverlayRenderer
from .pose_smoothing import DisplayPoseSmoother
from .projection import project_and_composite
from .sources import VideoSource
from .word_search import load_words


class Display:
    """One visualization session per solver stream."""

    def __init__(self, *, mirror=False, debug=False, diagnostic_capture=False):
        self.mirror = mirror
        self.debug = debug
        self.smoothing = True
        self.protection = True
        self.show_mask = False
        self.smoother = DisplayPoseSmoother()
        self.detector = BoardOcclusionDetector(diagnostics=diagnostic_capture)
        self.trace = None
        self.renderer = CanonicalOverlayRenderer()
        self.profile: StageProfile | None = None
        self.instant_fps = None
        self.material_reanchor = None

    def reset(self):
        self.trace = None
        self.renderer = CanonicalOverlayRenderer()
        self.smoother.reset()
        self.detector.reset()
        self.material_reanchor = None

    def render(self, frame: np.ndarray, raw: LiveFrameResult, words, fps) -> np.ndarray:
        # Even rejected frames must reach the components to invalidate old state.
        profile = self.profile
        overlay = self.renderer.render(raw)
        if profile:
            profile.mark("overlay")
        pose = self.smoother.update(raw) if self.smoothing else raw
        if profile:
            profile.mark("pose")
        ar = project_and_composite(frame, overlay, pose)
        if profile:
            profile.mark("projection")
        trace = self.trace = FrameTrace() if self.detector.diagnostics else None
        if trace is None:
            finding = self.detector.update(frame, raw)
        else:
            start = time.perf_counter()
            finding = self.detector.update(frame, raw, trace=trace)
            trace.data["occlusion_ms"] = (time.perf_counter() - start) * 1000
        if profile:
            profile.mark("occlusion")
        if self.protection:
            ar = apply_occlusion(frame, ar, finding.mask)
        if trace is not None and "reference" in trace.images:
            trace.images.update(camera=frame, composite=ar.copy() if self.show_mask else ar)
            if finding.mask is not None:
                trace.masks["camera_mask"] = finding.mask
            trace.data.update(describe(raw, pose, self.detector.config))
            trace.data.update(status_occlusion=finding.status, readiness=self.detector.readiness,
                              smoothing=self.smoothing, protection=self.protection,
                              instant_fps=self.instant_fps, median_fps=fps)
        if self.show_mask and finding.mask is not None:
            ar[finding.mask != 0] = (255, 0, 255)
        if self.mirror:
            ar = cv2.flip(ar, 1)
        if profile:
            profile.mark("protection_and_view")

        output = render_hud(
            ar, raw, words, fps=fps, occlusion=finding,
            reference_available=self.detector.reference_available,
            config=HudConfig(smoothing=self.smoothing, protection=self.protection, show_hints=True,
                             readiness=self.detector.readiness),
        )
        if raw.metrics.get("last_reanchor_quality_reset"):
            self.material_reanchor = (raw.metrics["last_reanchor_frame_id"],
                                      raw.metrics["last_reanchor_max_corner_displacement_px"])
        if trace is not None:
            trace.data["last_material_reanchor_frame_px"] = self.material_reanchor
        if self.debug:
            output = self._debug_panel(output, raw)
        if profile:
            profile.mark("hud")
        return output

    def _debug_panel(self, output, raw):
        instant = f"{self.instant_fps:.1f}" if self.instant_fps is not None else "--"
        quality = raw.quality_result
        reasons = ", ".join(r.name for r in quality.rejection_reasons) if quality else "--"
        event = raw.metrics.get("last_generation_transition")
        transition = "--"
        if event:
            transition = (f"{event['previous']} -> {event['current']} {event['trigger']} "
                          f"at frame {event['frame_id']} {event['old_shape']} -> {event['new_shape']}")
        anchor = "--"
        if self.material_reanchor:
            frame_id, distance = self.material_reanchor
            anchor = f"{distance:.2f} px at frame {frame_id}"
        lines = [
            f"Frame {raw.frame_id} | {raw.image_width}x{raw.image_height} | {raw.status} | "
            f"Puzzle {raw.puzzle_generation} | Revision {raw.result_revision} | "
            f"Mask view {'ON' if self.show_mask else 'OFF'} | Instant {instant} FPS",
            f"Quality {reasons or 'eligible'} | Last material reanchor {anchor}",
            f"B {self.detector.readiness} | Last B {self.detector.last_capture or '--'} | "
            f"Last reference loss {self.detector.last_invalidation or '--'}",
            f"Last generation change {transition}",
        ]
        height, width = output.shape[:2]
        output = cv2.copyMakeBorder(output, 0, 24 * len(lines), 0, 0, cv2.BORDER_CONSTANT)
        for i, line in enumerate(lines):
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = min(.50, (width - 22) / cv2.getTextSize(line, font, 1, 1)[0][0])
            cv2.putText(output, line, (10, height + 18 + i * 24), font,
                        scale, (255, 255, 255), 1, cv2.LINE_AA)
        return output

    def control(self, key: str, frame: np.ndarray, raw: LiveFrameResult):
        if key == "b":
            success = self.detector.capture_reference(frame, raw)
            result = "captured" if success else f"rejected ({self.detector.last_capture})"
            print(f"Frame {raw.frame_id} reference {result}")
        elif key == "c" and self.detector.diagnostics:
            if (self.trace is None or self.trace.data.get("frame_id") != raw.frame_id
                    or self.trace.images.get("camera") is not frame):
                print("No comparison on this frame. Capture a clear reference with B first.")
                return
            try:
                print(f"Saved diagnostic bundle {self.trace.save()}")
            except (OSError, ValueError, TypeError, cv2.error) as error:
                print(f"Diagnostic capture failed ({error})")
        elif key == "s":
            self.smoothing = not self.smoothing
            self.smoother.reset()
        elif key == "o":
            self.protection = not self.protection
        elif key == "m":
            self.show_mask = not self.show_mask
        elif key == "d":
            self.debug = not self.debug


def run(args: argparse.Namespace) -> None:
    config = LiveSolverConfig(sharpness_threshold=args.blur_threshold)
    solver = LiveSolver(load_words(args.words), config=config)
    display = Display(mirror=args.mirror, debug=args.debug, diagnostic_capture=args.diagnostic_capture)
    rate = LoopRate()
    profile = StageProfile() if args.profile else None
    display.profile = profile
    resolution = None
    count = 0
    with VideoSource(args.source, args.width, args.height, args.image_hold_sec) as source:
        try:
            while not args.max_frames or count < args.max_frames:
                start = time.perf_counter()
                fps = rate.start(start)
                if profile:
                    profile.start(start)
                ok, frame = source.read()
                if not ok or frame is None:
                    break
                if profile:
                    profile.mark("capture")
                if resolution is None:
                    resolution = frame.shape[:2]
                    requested = f" (requested {args.width}x{args.height})" if source.mode == "camera" else ""
                    print(f"{source.mode} input {frame.shape[1]}x{frame.shape[0]}{requested}")
                display.instant_fps = rate.instant
                raw = solver.process_frame(frame)
                if profile:
                    profile.mark("solver")
                output = display.render(frame, raw, solver.words, fps)
                if profile:
                    profile.solver_stages(raw.stage_timings_ms)
                count += 1
                if args.no_gui:
                    continue

                if args.display_width > 0:
                    output = fit_display(output, max_width=args.display_width)
                if profile:
                    profile.mark("resize")
                cv2.imshow("AR Word Search", output)
                key = chr(cv2.waitKey(1) & 255).lower()
                if profile:
                    profile.mark("gui")
                if key == " ":
                    rate.interrupt()
                    key = chr(cv2.waitKey(0) & 255).lower()
                if key in ("q", "\x1b"):
                    break
                if key == "r":
                    solver.reset()
                    display.reset()
                    rate = LoopRate()
                else:
                    display.control(key, frame, raw)
        finally:
            if not args.no_gui:
                cv2.destroyAllWindows()
            if profile and profile.samples:
                print(profile.summary())
                if rate.fps is not None:
                    print(f"Rolling median loop FPS {rate.fps:.2f} ({len(rate.samples)} intervals)")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live AR word-search solver")
    parser.add_argument("--source", default="0", help="camera index, video, image or image folder")
    parser.add_argument("--words", type=Path, default=Path("words.txt"))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--mirror", action="store_true", help="flip the finished camera view")
    parser.add_argument("--debug", action="store_true", help="show solver diagnostics")
    parser.add_argument("--diagnostic-capture", action="store_true",
                        help="enable C to save a local occlusion comparison including camera pixels")
    parser.add_argument("--profile", action="store_true", help="print stage medians on exit")
    parser.add_argument("--blur-threshold", type=float, default=100, help="board sharpness threshold")
    parser.add_argument("--image-hold-sec", type=float, default=2.0)
    parser.add_argument("--display-width", type=int, default=1280, help="0 = native display size")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0, help="0 = unlimited")
    args = parser.parse_args(argv)
    if min(args.width, args.height) <= 0 or args.max_frames < 0:
        parser.error("capture dimensions must be positive and --max-frames must be nonnegative")
    return args


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
