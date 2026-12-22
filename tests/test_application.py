"""Headless application tests using the T5 synthetic board and real display modules."""
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from ar_wordsearch import __main__ as app
from ar_wordsearch.temporal import TemporalQualityGate
from tests.test_occlusion import scene
from tests.test_pose_smoothing import observation, SCENE


class TestApplication(unittest.TestCase):
    def setUp(self):
        self.raw = observation(1)
        self.frame = scene(self.raw)[0]
        self.view = app.Display()

    def draw(self, raw, frame=None):
        return self.view.render(self.frame if frame is None else frame, raw, ("CATS",), 25)

    def test_cli(self):
        args = app.parse_args([])
        self.assertEqual((args.source, args.words, args.width, args.height),
                         ("0", Path("words.txt"), 1280, 720))
        self.assertFalse(args.debug or args.mirror)
        args = app.parse_args("--source clip.mp4 --words list.txt --width 640 --height 480 --mirror --debug".split())
        self.assertEqual((args.source, args.words, args.width, args.height),
                         ("clip.mp4", Path("list.txt"), 640, 480))
        self.assertTrue(args.mirror and args.debug)

    def test_reference_prompt_and_quality_rejection(self):
        with patch.object(cv2, "putText", wraps=cv2.putText) as labels:
            np.testing.assert_array_equal(self.draw(self.raw)[:, :1280], self.frame)
            self.assertTrue(any("press B" in call.args[1] for call in labels.call_args_list))
        self.view.control("b", self.frame, self.raw)
        cached = self.view.renderer.render(self.raw)
        quality = TemporalQualityGate().evaluate(
            SCENE, np.zeros((480, 576), np.uint8), tracking_valid=True, rows=10, cols=12)
        rejected = observation(2, quality_result=quality, status="quality_rejected")
        self.assertFalse(quality.recognition_eligible)
        self.assertTrue(np.any(self.draw(rejected)[:, :1280] != self.frame))
        self.assertIs(self.view.renderer.render(rejected), cached)
        self.assertTrue(self.view.detector.reference_available)

    def test_invalid_or_untrusted_never_draws_even_without_protection(self):
        self.view.control("o", self.frame, self.raw)
        self.assertTrue(np.any(self.draw(self.raw)[:, :1280] != self.frame))
        for i, flag in enumerate(("tracking_valid", "results_trusted"), 2):
            np.testing.assert_array_equal(self.draw(observation(i, **{flag: False}))[:, :1280], self.frame)

    def test_generation_change_and_reset(self):
        self.view.control("b", self.frame, self.raw)
        self.draw(self.raw)
        cached = self.view.renderer.render(self.raw)
        new = observation(2, puzzle_generation=2)
        np.testing.assert_array_equal(self.draw(new)[:, :1280], self.frame)
        self.assertFalse(self.view.detector.reference_available)
        self.assertIsNot(self.view.renderer.render(new), cached)
        self.view.control("b", self.frame, new)
        self.assertTrue(self.view.detector.reference_available)
        renderer = self.view.renderer
        with patch.object(self.view.smoother, "reset", wraps=self.view.smoother.reset) as reset:
            self.view.reset()
            reset.assert_called_once()
        self.assertIsNot(renderer, self.view.renderer)
        self.assertFalse(self.view.detector.reference_available)

    def test_raw_detection_and_display_only_pose(self):
        pose = observation(1, SCENE + 5)
        with patch.object(self.view.smoother, "update", return_value=pose), \
                patch.object(app, "project_and_composite", wraps=app.project_and_composite) as project, \
                patch.object(self.view.detector, "update", wraps=self.view.detector.update) as detect, \
                patch.object(app, "render_hud", wraps=app.render_hud) as hud:
            self.draw(self.raw)
        self.assertIs(project.call_args.args[2], pose)
        detect.assert_called_once_with(self.frame, self.raw)
        self.assertIs(hud.call_args.args[1], self.raw)
        self.assertEqual(hud.call_args.kwargs["fps"], 25)

    def test_mirror_protected_view_and_mask_before_hud(self):
        self.view.control("b", self.frame, self.raw)
        frame = scene(self.raw, "stroke")[0]
        mask = self.view.detector.update(frame, self.raw).mask != 0
        self.assertTrue(mask.any())
        normal = self.draw(self.raw, frame)
        np.testing.assert_array_equal(normal[:, :1280][mask], frame[mask])
        self.assertTrue(np.any(normal[:, :1280] != frame))
        self.view.mirror = True
        mirrored = self.draw(observation(2), frame)
        np.testing.assert_array_equal(mirrored[:, :1280], normal[:, :1280][:, ::-1])
        np.testing.assert_array_equal(mirrored[:, 1280:], normal[:, 1280:])
        self.view.control("m", frame, self.raw)
        marked = self.draw(observation(3), frame)
        self.assertTrue(np.all(marked[:, :1280][mask[:, ::-1]] == (255, 0, 255)))

    def test_loop_cleanup_and_controls(self):
        for end in ("quit", "eof", "error"):
            with self.subTest(end=end), patch.object(app, "VideoSource") as source, \
                    patch.object(app, "LiveSolver") as solver, patch.object(app, "Display") as display, \
                    patch.object(cv2, "imshow"), patch.object(cv2, "waitKey", side_effect=[82, 81]), \
                    patch.object(cv2, "destroyAllWindows") as close:
                stream = source.return_value.__enter__.return_value
                stream.read.side_effect = [(True, self.frame), (end != "eof", self.frame)]
                display.return_value.render.return_value = self.frame
                if end == "error":
                    solver.return_value.process_frame.side_effect = RuntimeError("test")
                    with self.assertRaises(RuntimeError):
                        app.main([])
                else:
                    app.main([])
                    solver.return_value.reset.assert_called_once()
                    display.return_value.reset.assert_called_once()
                self.assertIs(solver.return_value.process_frame.call_args.args[0], self.frame)
                source.return_value.__exit__.assert_called_once()
                close.assert_called_once()
