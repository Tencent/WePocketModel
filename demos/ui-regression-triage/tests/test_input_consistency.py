"""A comparison must not mix preflight pixels with newer screenshots."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import InputError, RegressionEngine
from wepm_backend import MockBackend, preflight_images


class InputConsistencyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.before, self.after = Path(tmp.name) / "before", Path(tmp.name) / "after"
        self.page = Image.new("RGB", (32, 32), "black")
        self.page.paste("white", (0, 0, 16, 32))
        self.changed = self.page.copy()
        self.changed.paste("red", (0, 0, 8, 32))
        for folder in (self.before, self.after):
            folder.mkdir()
            self.page.save(folder / "page.png")
        self.candidate = self.after / "page.png"

    def test_refresh_after_preflight_fails_then_retry_sees_new_pixels(self):
        def refresh(stage, detail):
            if stage == "embed":
                self.changed.save(self.candidate)

        for backend in (None, MockBackend()):
            with self.subTest(backend=backend):
                self.page.save(self.candidate)
                engine = RegressionEngine(backend)
                self.addCleanup(engine.close)
                with self.assertRaisesRegex(InputError, r"changed.*page\.png.*rerun"):
                    engine.run(self.before, self.after, progress=refresh)
                self.assertIsNone(engine.last_result)
                if backend:
                    self.assertEqual(backend.calls, [])
                pair, = engine.run(self.before, self.after, generate=False)["pairs"]
                self.assertAlmostEqual(pair["pixel_diff"], 1 / 6)
                if backend is None:
                    self.assertEqual(pair["release"], "HOLD")
                with Image.open(pair["roi_boxes"][0]["after_crop"]) as crop:
                    self.assertEqual(crop.getpixel((0, 0)), (255, 0, 0))

    def test_change_during_preflight_stops_before_embedding(self):
        def refresh(paths, **kwargs):
            checked = preflight_images(paths, **kwargs)
            if self.candidate in paths:
                self.changed.save(self.candidate)
            return checked

        backend = MockBackend()
        engine = RegressionEngine(backend)
        self.addCleanup(engine.close)
        with patch("engine.preflight_images", side_effect=refresh), self.assertRaises(InputError):
            engine.run(self.before, self.after)
        self.assertEqual(backend.calls, [])

    def test_disappearance_during_backend_read_is_an_input_error(self):
        class RemovingBackend(MockBackend):
            def embed(self, content, *, dims):
                Path(content[0]["path"]).unlink()
                return super().embed(content, dims=dims)

        engine = RegressionEngine(RemovingBackend())
        self.addCleanup(engine.close)
        with self.assertRaisesRegex(InputError, r"page\.png.*rerun"):
            engine.run(self.before, self.after)
        self.assertIsNone(engine.last_result)

    def test_replacement_during_embedding_with_same_size_and_mtime(self):
        target = self.after / "screen.bmp"
        self.candidate.unlink()
        self.page.save(target)
        replacement = self.after.parent / "replacement.bmp"
        self.changed.save(replacement)
        stamp = target.stat()
        self.assertEqual(replacement.stat().st_size, stamp.st_size)
        os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

        class RefreshingBackend(MockBackend):
            def embed(self, content, *, dims):
                result = super().embed(content, dims=dims)
                if Path(content[0]["path"]) == target.resolve():
                    replacement.replace(target)
                return result

        engine = RegressionEngine(RefreshingBackend())
        self.addCleanup(engine.close)
        with self.assertRaisesRegex(InputError, "screen.bmp"):
            engine.run(self.before, self.after)
        self.assertEqual(engine.backend.calls, ["embed", "embed"])

    def test_uncached_next_pair_is_checked_before_cropping(self):
        for folder in (self.before, self.after):
            self.page.save(folder / "second.png")
        stages = []

        def refresh(stage, detail):
            stages.append(stage)
            if stage == "decide" and detail["completed"] == 1:
                self.changed.save(self.after / "second.png")

        engine = RegressionEngine()
        self.addCleanup(engine.close)
        with patch("engine.DECODE_CACHE_PIXELS", 0), self.assertRaisesRegex(InputError, "second.png"):
            engine.run(self.before, self.after, progress=refresh)
        self.assertEqual(stages, ["embed", "decide"])
        self.assertIsNone(engine._roi_root)

    def test_late_change_to_unmatched_input_preserves_previous_crops(self):
        engine = RegressionEngine(MockBackend())
        self.addCleanup(engine.close)
        previous = engine.run(self.before, self.after, generate=False)
        pair, = previous["pairs"]
        crop = Path(pair["roi_boxes"][0]["after_crop"])
        original = crop.read_bytes()
        self.changed.save(self.candidate)
        extra = self.after / "extra.png"
        Image.new("RGB", (32, 32), "white").save(extra)
        pending = []

        def remove(stage, detail):
            if stage == "complete":
                pending.append(engine._roi_root)
                extra.unlink()

        with self.assertRaisesRegex(InputError, "extra.png"):
            engine.run(self.before, self.after, progress=remove)
        self.assertIs(engine.last_result, previous)
        self.assertIs(engine.generate_report(pair["id"]), pair)
        images = [Path(item["path"]) for item in engine.backend.last_generate_content if item["type"] == "image"]
        self.assertEqual(images[-1], crop)
        self.assertEqual(crop.read_bytes(), original)
        self.assertFalse(pending[0].exists())
