"""Offline checks for the assignment objective and its screenshot inputs."""
from __future__ import annotations

import io
import itertools
import math
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image, ImageChops, ImageStat, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import RegressionEngine
from matching import optimal_pairs
from wepm_backend import ImagePreflightError, MockBackend, ResidentWePMBackend, preflight_images


class AssignmentTests(unittest.TestCase):
    def test_invalid_scores_are_rejected_before_selection(self):
        for bad in (math.nan, math.inf, -math.inf, 1e308, -.01):
            # Row maxima, colliding maxima and the transposed path.
            for matrix in ([[.8, bad]], [[bad, .8]], [[.9, .8], [bad, .7]], [[.9], [bad]]):
                with self.subTest(scores=matrix), self.assertRaisesRegex(ValueError, "finite"):
                    optimal_pairs(matrix)
        for ragged in ([[], [.9]], [[.8], [.9, math.inf]]):
            with self.assertRaisesRegex(ValueError, "rectangular"):
                optimal_pairs(ragged)

    def test_conflicts_and_unmatched_screens(self):
        # Taking the single best edge would strand the second row.
        self.assertEqual(optimal_pairs([[.998, .854], [.852, .455]]), [(0, 1), (1, 0)])
        # Both assignments have two edges, but the greedy one scores less.
        self.assertEqual(optimal_pairs([[.99, .96], [.93, .71]]), [(0, 1), (1, 0)])
        # Even a higher total cannot displace a larger feasible matching.
        scores = [[.70, 1., 0., 0., 0.], [0., .70, 1., 0., 0.],
                  [0., 0., .70, 1., 0.], [0., 0., 0., .70, 0.]]
        self.assertEqual(optimal_pairs(scores), [(i, i) for i in range(4)])
        self.assertEqual(optimal_pairs([[.69, .2], [.65, .69]]), [])
        self.assertEqual(optimal_pairs([]), [])
        self.assertEqual(optimal_pairs([[]]), [])

    def test_threshold_and_smallest_score_difference(self):
        below = math.nextafter(.70, 0.)
        above = math.nextafter(.70, 1.)
        self.assertEqual(optimal_pairs([[below], [.70]]), [(1, 0)])
        self.assertEqual(optimal_pairs([[.70, .70], [above, .70]]), [(0, 1), (1, 0)])
        self.assertEqual(optimal_pairs([[.9, .9], [.9, .9]]), [(0, 0), (1, 1)])
        self.assertEqual(optimal_pairs([[.70, .70], [above, .70]], prefer=lambda i, j: i == j), [(0, 1), (1, 0)])
        self.assertEqual(optimal_pairs([[.7, .9], [.2, .7]], prefer=lambda i, j: i != j), [(0, 0), (1, 1)])

    def test_all_small_rectangles_against_enumeration(self):
        # Directly enumerate partial matchings, including leaving rows unmatched.
        for height, width in ((2, 3), (3, 2)):
            choices = []
            for columns in itertools.product(range(-1, width), repeat=height):
                edges = [(i, j) for i, j in enumerate(columns) if j >= 0]
                if len({j for _, j in edges}) == len(edges):
                    choices.append(edges)
            for values in itertools.product((.69, .70, .95), repeat=height * width):
                scores = [values[i:i + width] for i in range(0, len(values), width)]
                valid = [edges for edges in choices if all(scores[i][j] >= .7 for i, j in edges)]

                def objective(edges):
                    return len(edges), sum(Fraction(scores[i][j]) for i, j in edges)

                result = optimal_pairs(scores)
                self.assertIn(result, valid)
                self.assertEqual(objective(result), max(map(objective, valid)), scores)

                def prefer(i, j):
                    return (i, j) in {(0, 1), (1, 0), (2, 0)}

                def ranked(edges):
                    return (*objective(edges), sum(prefer(i, j) for i, j in edges))

                tied = optimal_pairs(scores, prefer=prefer)
                self.assertIn(tied, valid)
                self.assertEqual(ranked(tied), max(map(ranked, valid)), scores)


class ScreenshotMatchingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.before, self.after = Path(tmp.name) / "before", Path(tmp.name) / "after"
        self.before.mkdir()
        self.after.mkdir()

    def test_global_match_reaches_roi_stage_with_both_backends(self):
        # Two perpendicular intensity gradients give controlled cosine scores.
        for folder, name, angle in ((self.before, "a", 0), (self.before, "b", 50),
                                    (self.after, "x", 5), (self.after, "y", -45)):
            theta = math.radians(angle)
            image = Image.new("L", (16, 16))
            image.putdata([round(128 + 70 * ((1 if x < 8 else -1) * math.cos(theta)
                                             + (1 if y < 8 else -1) * math.sin(theta)))
                           for y in range(16) for x in range(16)])
            image.save(folder / f"{name}.png")

        for backend in (None, MockBackend()):
            engine = RegressionEngine(backend)
            self.addCleanup(engine.close)
            result = engine.run(self.before, self.after, generate=False)
            names = [(p["match"]["baseline_name"], p["match"]["candidate_name"])
                     for p in result["pairs"]]
            self.assertEqual(names, [("a.png", "y.png"), ("b.png", "x.png")])
            self.assertTrue(all(p["roi_boxes"] for p in result["pairs"]))
            if backend:
                self.assertEqual(backend.calls.count("embed"), 4)

    def test_flat_screens_use_decoded_rgb_not_filename_or_png_text(self):
        screen = Image.new("RGB", (96, 72), "white")
        screen.save(self.before / "blank.png")
        Image.new("RGB", screen.size, "black").save(self.after / "blank.png")
        Image.new("RGB", (72, 96), "white").save(self.after / "rotated.png")
        note = PngImagePlugin.PngInfo()
        note.add_text("comment", "different capture tool")
        for metadata in (None, note):
            screen.save(self.after / "renamed.png", pnginfo=metadata)
            for backend in (None, MockBackend()):
                with self.subTest(metadata=bool(metadata), mock=bool(backend)):
                    engine = RegressionEngine(backend)
                    self.addCleanup(engine.close)
                    result = engine.run(self.before, self.after, generate=False)
                    self.assertEqual([p["match"]["candidate_name"] for p in result["pairs"]], ["renamed.png"])
                    match = result["pairs"][0]["match"]
                    self.assertEqual(match["method"], "mrl_cosine_256_1024" if backend else "visual_fallback")
                    self.assertEqual(match["score_source"], "exact_rgb")
                    self.assertEqual((match["similarity_256"], match["similarity_1024"]), (1., 1.))
                    self.assertEqual({p["name"] for p in result["unmatched_candidate"]}, {"blank.png", "rotated.png"})

    def test_only_one_zero_dimension_keeps_the_other_cosine(self):
        class Partial(MockBackend):
            def embed(self, content, *, dims):
                return {"embeddings": {256: [0.] * 256, 1024: [1.] + [0.] * 1023}}

        Image.new("RGB", (96, 72), "black").save(self.before / "a.png")
        Image.new("RGB", (96, 72), "white").save(self.after / "b.png")
        engine = RegressionEngine(Partial())
        self.addCleanup(engine.close)
        match = engine.run(self.before, self.after, generate=False)["pairs"][0]["match"]
        self.assertEqual((match["similarity_256"], match["similarity_1024"]), (.5, 1.))
        self.assertNotIn("score_source", match)
        self.assertNotIn("batch_pruned_edges", match)

    def test_filename_bonus_and_raw_dimension_scores(self):
        class Backend:
            def embed(self, content, *, dims):
                first = Path(content[0]["path"]).parent.name == "before"
                dots = [1., 1.] if first else [.30, .42]
                return {"embeddings": {d: [v, math.sqrt(1 - v*v)] + [0.] * (d - 2)
                                       for d, v in zip(dims, dots)}, "seconds": .25}

        for path in (self.before / "a.png", self.after / "A.png", self.after / "new.png"):
            Image.new("RGB", (16, 16)).save(path)
        pairs, _, added = RegressionEngine(Backend())._match(
            [self.before / "a.png"], [self.after / "A.png", self.after / "new.png"])
        self.assertEqual(added, [self.after / "new.png"])
        self.assertAlmostEqual(pairs[0]["similarity_256"], .65)
        self.assertAlmostEqual(pairs[0]["similarity_1024"], .71)
        self.assertAlmostEqual(pairs[0]["similarity"], .71)
        self.assertEqual(pairs[0]["embed_s"], .5)

    def test_reuse_is_local_to_run_and_preflight_precedes_inference(self):
        left, right = self.before / "a.png", self.after / "a.png"
        Image.new("RGB", (16, 16), "white").save(left)
        Image.new("RGB", (16, 16), "white").save(right)
        engine = RegressionEngine()
        self.addCleanup(engine.close)
        with patch("engine._image", side_effect=AssertionError("unexpected second decode")):
            self.assertEqual(len(engine.run(self.before, self.after)["pairs"]), 1)
            Image.new("RGB", (16, 16), "black").save(right)
            self.assertEqual(engine.run(self.before, self.after)["pairs"], [])
        right.write_bytes(b"corrupt")
        backend = MockBackend()
        with self.assertRaises(ImagePreflightError):
            RegressionEngine(backend).run(self.before, self.after)
        self.assertEqual(backend.calls, [])

    def test_preflight_propagates_callback_failure_and_closes_image(self):
        path = self.before / "page.png"
        Image.new("RGB", (16, 16), "red").save(path)
        seen = []
        failure = RuntimeError("feature extraction failed")

        def observe(resolved, image):
            self.assertEqual(resolved, path.resolve())
            self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
            seen.append(image)
            raise failure

        with self.assertRaises(RuntimeError) as raised:
            preflight_images([path], on_decoded=observe)
        self.assertIs(raised.exception, failure)
        with self.assertRaises(ValueError):
            seen[0].getpixel((0, 0))

    def test_small_side_skips_unused_landmarks(self):
        image = Image.new("RGB", (32, 32), "white")
        image.paste("black", (0, 0, 16, 16))
        for folder, count in ((self.before, 2), (self.after, 3)):
            for i in range(count):
                image.save(folder / f"{i}.png")
        with patch("engine.landmarks", side_effect=AssertionError("unused landmarks")):
            for backend in (None, MockBackend()):
                engine = RegressionEngine(backend)
                self.addCleanup(engine.close)
                for a, b in ((self.before, self.after), (self.after, self.before)):
                    result = engine.run(a, b, generate=False)
                    self.assertEqual(len(result["pairs"]), 2)

    def test_uncached_images_and_constant_thumbnails_with_hidden_detail(self):
        before = Image.new("RGB", (128, 128), "white")
        before.save(self.before / "before.png")
        before.putpixel((10, 10), (254, 255, 255))
        before.save(self.after / "different.png")
        Image.new("RGB", (128, 128), "white").save(self.after / "same.png")
        for backend in (None, MockBackend()):
            engine = RegressionEngine(backend)
            self.addCleanup(engine.close)
            with patch("engine.DECODE_CACHE_PIXELS", 0):
                result = engine.run(self.before, self.after, generate=False)
            self.assertEqual([p["match"]["candidate_name"] for p in result["pairs"]], ["same.png"])
            self.assertEqual([p["name"] for p in result["unmatched_candidate"]], ["different.png"])

    def test_embedding_time_counts_unmatched_and_shared_paths_once(self):
        class TimedBackend(MockBackend):
            def embed(self, *args, **kwargs):
                return {**super().embed(*args, **kwargs), "seconds": .25}

        image = Image.new("RGB", (16, 16), "black")
        image.putpixel((0, 0), (255, 255, 255))
        image.save(self.before / "one.png")
        image.save(self.after / "two.png")
        image.save(self.after / "three.png")
        engine = RegressionEngine(TimedBackend())
        self.addCleanup(engine.close)
        result = engine.run(self.before, self.after, generate=False)
        self.assertEqual(result["summary"]["embed_s"], .75)
        self.assertEqual(result["pairs"][0]["timings"]["embed_s"], .5)
        result = engine.run(self.before, self.before, generate=False)
        self.assertEqual(result["summary"]["embed_s"], .25)
        self.assertEqual(result["pairs"][0]["timings"]["embed_s"], .25)

    def test_one_difference_for_resized_screens_and_uneven_tiles(self):
        left = Image.new("RGB", (103, 82), "black")
        left.paste("white", (12, 0, 84, 52))
        right = left.resize((91, 67))
        right.paste("red", (61, 43, 76, 62))
        left.save(self.before / "page.png")
        right.save(self.after / "page.png")
        engine = RegressionEngine()
        self.addCleanup(engine.close)
        with patch.object(ImageChops, "difference", wraps=ImageChops.difference) as diff:
            pair, = engine.run(self.before, self.after, generate=False)["pairs"]
            self.assertEqual(diff.call_count, 1)

        reference = ImageChops.difference(left, right.resize(left.size, Image.Resampling.BILINEAR))

        def drift(image):
            return sum(ImageStat.Stat(image).mean) / (3 * 255)

        self.assertEqual(pair["pixel_diff"], drift(reference))
        for i, region in enumerate(pair["regions"]):
            row, col = divmod(i, 3)
            box = (103 * col // 3, 82 * row // 3, 103 * (col + 1) // 3, 82 * (row + 1) // 3)
            self.assertEqual(region["drift"], drift(reference.crop(box)))
        for roi in pair["roi_boxes"]:
            self.assertEqual(roi["drift"], drift(reference.crop(roi["bbox"])))

    def test_cli_preflights_each_side_once_and_rejects_invalid_input(self):
        from app import main

        path = self.after / "page.png"
        image = Image.new("RGB", (32, 32), "white")
        image.save(self.before / "page.png")
        image.save(path)
        output = self.before.parent / "report"
        argv = ["--baseline", str(self.before), "--candidate", str(self.after), "--output", str(output)]
        with patch("engine.preflight_images", wraps=preflight_images) as checks, redirect_stdout(io.StringIO()):
            self.assertEqual(main(argv), 0)
            self.assertEqual(checks.call_count, 2)
            self.assertTrue((output / "result.json").is_file())
        path.write_bytes(b"not an image")
        with redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(main(argv + ["--model", "unused"]), 2)
            self.assertEqual(main(argv + ["--check-inputs"]), 2)
        self.assertEqual(errors.getvalue().count("input error"), 2)

    def test_cli_rejects_bad_output_or_threshold_before_inference(self):
        from app import main

        for folder in (self.before, self.after):
            Image.new("RGB", (32, 32), "white").save(folder / "page.png")
        output = self.before.parent / "report"
        conflict = self.before.parent / "plain-file"
        conflict.write_text("keep")
        argv = ["--baseline", str(self.before), "--candidate", str(self.after), "--model", "unused"]
        backend = MockBackend()
        with patch("wepm_backend.ResidentWePMBackend", return_value=backend), redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(main(argv + ["--output", str(conflict)]), 2)
            self.assertEqual(main(argv + ["--output", str(output), "--markdown", str(output)]), 2)
            self.assertEqual(main(argv + ["--output", str(output), "--markdown", str(output / "result.json")]), 2)
            self.assertEqual(main(argv + ["--output", str(output), "--json", str(output / "roi_crops")]), 2)
            self.assertEqual(main(argv + ["--output", str(output), "--gate-threshold", "nan"]), 2)
        self.assertEqual(errors.getvalue().count("output error"), 4)
        self.assertIn("gate_threshold", errors.getvalue())
        self.assertEqual(conflict.read_text(), "keep")
        self.assertEqual(backend.calls, [])

    def test_missing_checkpoint_reports_backend_error(self):
        from app import main

        for folder in (self.before, self.after):
            Image.new("RGB", (32, 32), "white").save(folder / "page.png")
        output = self.before.parent / "output"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            status = main(["--baseline", str(self.before), "--candidate", str(self.after),
                           "--output", str(output), "--model", str(self.before.parent / "missing")])
        self.assertEqual(status, 1)
        self.assertIn("backend error", errors.getvalue())
        self.assertFalse((output / "result.json").exists())

    def test_close_releases_crops_and_runtime_when_disposal_raises(self):
        class BrokenClose(MockBackend):
            def close(self):
                raise RuntimeError("runtime disposal failed")

        image = Image.new("RGB", (32, 32), "white")
        image.paste("black", (0, 0, 16, 16))
        for folder in (self.before, self.after):
            image.save(folder / "page.png")
        backend = ResidentWePMBackend(self.before, backend="transformers")
        backend._runtime = BrokenClose()
        engine = RegressionEngine(backend)
        self.addCleanup(engine.close)
        pair, = engine.run(self.before, self.after, generate=False)["pairs"]
        crop = Path(pair["roi_boxes"][0]["before_crop"])
        self.assertTrue(crop.exists())
        with self.assertRaisesRegex(RuntimeError, "runtime disposal failed"):
            engine.close()
        self.assertFalse(crop.parent.exists())
        self.assertFalse(backend.runtime_info["loaded"])
