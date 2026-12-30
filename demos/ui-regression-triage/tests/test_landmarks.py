"""Local evidence should disambiguate pages without creating new low-score edges."""
import random
import re
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import RegressionEngine
from landmarks import Landmarks, _reconcile, filter_candidates, landmarks
from page_identity import cell_distances, consensus, identity, separated
from screen_features import _context_votes, _fragments, _texture_votes, recover
from matching import optimal_pairs


def page(key, shift=0):
    image = Image.new("RGB", (240, 144), "white")
    draw = ImageDraw.Draw(image)
    # The sidebar and page frame are identical on all screens.
    for index in range(12):
        draw.rectangle((12, index * 4, 25 + index, index * 4 + 3), fill="navy")
    # Simulate a distinguishable icon moving with the content area.
    for index in range(8):
        x = 110 + shift
        y = 64 + 4 * index
        draw.rectangle((x, y, x + index + 4, y + 3), fill=(key, key, key))
    return image


class LandmarkTests(unittest.TestCase):
    def test_renamed_frames_survive_incomplete_strip_consensus(self):
        # The last two pages have the same panels. Only a tiny mark differs.
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "before", Path(tmp) / "after"
            a.mkdir()
            b.mkdir()
            for i, shade in enumerate((20, 50, 80, 110, 110)):
                image = Image.new("RGB", (256, 256), "white")
                for x in (32, 144):
                    image.paste((shade,) * 3, (x, 32, x + 64, 80))
                image.paste((60 if i == 4 else 20,) * 3, (104, 180, 120, 196))
                image.save(a / f"{i}.png")
                image.save(b / f"new{4 - i}.png", compress_level=0)
            for budget in (0, 16 * 1024 * 1024):
                engine = RegressionEngine()
                self.addCleanup(engine.close)
                with self.subTest(budget=budget), patch("engine.DECODE_CACHE_PIXELS", budget):
                    result = engine.run(a, b, generate=False)
                    names = [p["match"]["candidate_name"] for p in result["pairs"]]
                    self.assertEqual(names, [f"new{4 - i}.png" for i in range(5)])
                    self.assertFalse(result["unmatched_baseline"] or result["unmatched_candidate"])

    def test_duplicate_multiplicity_and_pixel_identity_are_independent_of_scores(self):
        def panel(shade):
            image = Image.new("RGB", (256, 256), "white")
            for x in (32, 144):
                for y in (32, 144):
                    image.paste((shade,) * 3, (x, y, x + 64, y + 64))
            return landmarks(image)

        left = [panel(k) for k in (10, 40, 70, 100, 100)]
        right = left + [panel(100)]
        scores = [[.96] * 6 for _ in left]
        scores[3][3:] = [.69, .70, .999999982]
        scores[4][3:] = [.999999992, .70, .70]
        mask = filter_candidates(scores, left, right)
        self.assertEqual([row[3:] for row in mask[3:]], [row[3:] for row in scores[3:]])
        self.assertEqual(optimal_pairs(mask), [(0, 0), (1, 1), (2, 2), (3, 5), (4, 3)])
        red = landmarks(Image.new("RGB", (64, 64), (255, 0, 0)))
        gray = landmarks(Image.new("L", (64, 64), 76))
        self.assertEqual(red.luma, gray.luma)
        self.assertFalse(red.same_pixels(gray))
        self.assertFalse(gray.same_pixels(landmarks(Image.new("L", (32, 128), 76))))
        self.assertTrue(gray.same_pixels(landmarks(Image.new("RGB", (64, 64), (76,) * 3))))

    def test_disconnected_dark_pages_keep_their_candidates(self):
        for source, target in (
            ((200, 210), (205, 215)),
            ((200, 210), (200, 230)),
            ((155, 180, 185, 215), (175, 181, 190, 220)),
            ((130, 135, 165, 175, 220), (145, 155, 180, 195, 225)),
        ):
            with self.subTest(source=source, target=target):
                self.check_disconnected_group(source, target)

    def check_disconnected_group(self, source, target):
        with TemporaryDirectory() as tmp:
            folders = [Path(tmp) / name for name in ("a", "b")]
            for side, folder in enumerate(folders):
                folder.mkdir()
                for i, key in enumerate((10, 20, 30) + (source, target)[side]):
                    image = page(key) if i < 3 else ImageOps.invert(page(key))
                    image.save(folder / f"{folder.name}{i}.png")
            left, right = (sorted(f.iterdir()) for f in folders)
            engine = RegressionEngine()
            self.addCleanup(engine.close)
            alone, _, _ = engine._match(left[3:], right[3:])
            self.assertEqual(len(alone), len(source))
            with patch("engine.filter_candidates", wraps=filter_candidates) as seen:
                together, removed, added = engine._match(left, right)
            self.assertEqual(together[3:], alone)
            self.assertFalse(removed or added)
            scores, a, b = seen.call_args.args
            mask = filter_candidates(scores, a, b, model_evidence=False)
            separate = filter_candidates([r[3:] for r in scores[3:]], a[3:], b[3:], model_evidence=False)
            self.assertEqual([r[3:] for r in mask[3:]], separate)

    def test_equal_gray_scores_break_ties_by_exact_rgb(self):
        colors = [(255, 0, 0), (0, 130, 0), (0, 80, 255), (76, 76, 76), (195, 30, 0)]
        for n in (2, 5):
            with self.subTest(n=n), TemporaryDirectory() as tmp:
                a, b = Path(tmp) / "a", Path(tmp) / "b"
                a.mkdir()
                b.mkdir()
                for i, color in enumerate(colors[:n]):
                    image = page(30)
                    image.paste(color, (30, 10, 230, 135))
                    image.save(a / f"x{i}.png")
                    image.save(b / f"y{n - i}.png")
                engine = RegressionEngine()
                self.addCleanup(engine.close)
                result = engine.run(a, b, generate=False)
                self.assertEqual([p["pixel_diff"] for p in result["pairs"]], [0.] * n)

    def test_identity_uses_an_independent_part_of_either_axis(self):
        # A small badge and a second field identify pages. A larger panel
        # migrates together and even dominates the whole-screen embedding.
        scores = [[.999 if j == (i - 1) % 6 else .85 for j in range(6)] for i in range(6)]
        for axis in (0, 1):
            for position in (0, 4, 7):
                def screen(page_id, widget_id, change):
                    pixels = bytearray()
                    for y in range(64):
                        for x in range(64):
                            a, b = (x, y) if axis else (y, x)
                            if a // 8 == position:
                                value = 10 + page_id * 30 + change if b // 8 in (1, 5) else 200
                            else:
                                value = 60 + widget_id * 10 + change
                            pixels.append(value)
                    return Landmarks({}, bytes(8192), bytes(pixels))

                left = [screen(i, i, 0) for i in range(6)]
                right = [screen(i if i < 5 else 6, (i + 1) % 6, 1) for i in range(6)]
                links, repeated = identity(scores, cell_distances(left, right))
                expected = {(i, i) for i in range(5)}
                self.assertEqual(links, expected)
                self.assertTrue(expected <= repeated)
                mask = [[s if j == (i - 1) % 6 else 0. for j, s in enumerate(row)]
                        for i, row in enumerate(scores)]
                _reconcile(scores, mask, (links, repeated), [.999] * 6, [.999] * 6,
                           {(i, (i - 1) % 6) for i in range(6)})
                self.assertEqual(set(optimal_pairs(mask)), expected)

    def test_one_badge_cannot_confirm_itself_and_equal_fields_abstain(self):
        scores = [[.9] * 5 for _ in range(5)]
        blank = [[0] * 5 for _ in scores]
        aligned = [[abs(i - j) for j in range(5)] for i in range(5)]
        rotated = [row[1:] + row[:1] for row in aligned]
        cells = [blank] * 64
        cells[2] = aligned
        self.assertIsNone(identity(scores, cells)[0])
        cells[4] = aligned
        self.assertEqual(identity(scores, cells)[0], {(i, i) for i in range(5)})
        cells[32] = cells[34] = rotated
        self.assertIsNone(identity(scores, cells)[0])

    def test_visual_fallback_does_not_vote_twice(self):
        with TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            a.mkdir()
            b.mkdir()
            for i in range(4):
                im = page(10 + i * 5)
                im.save(a / f"a{i}.png")
                im.save(b / f"b{i}.png")
            engine = RegressionEngine()
            self.addCleanup(engine.close)
            with patch("page_identity._model_votes", side_effect=AssertionError("no model")), \
                 patch("engine.filter_candidates", wraps=filter_candidates) as seen:
                pairs, left, right = engine._match(sorted(a.iterdir()), sorted(b.iterdir()))
            self.assertFalse(seen.call_args.kwargs["model_evidence"])
            self.assertEqual((len(pairs), left, right), (4, [], []))

    def test_field_confirmation_respects_competitors_and_eligibility(self):
        # A below-threshold rival still prevents an apparent visual victory.
        m = [[1, 1, 50], [8, 0, 5], [2, 9, 0]]
        scores = [[.9, .6, .8], [.7, .69, .8], [.8, .8, .7]]
        self.assertEqual(set(separated(m, scores)), {(2, 2)})
        self.assertFalse(separated([[0, 1], [0, 1]], [[.8, .8], [.7, .7]]))

    def test_identity_keeps_disconnected_duplicate_screens(self):
        scores = [[(.8 if i < 3 else 1.) if (i < 3) == (j < 3) else .1
                   for j in range(5)] for i in range(5)]
        links = {(0, 1), (1, 2), (2, 0)}
        screens = [Landmarks({}, b"")] * 5
        # Reconciliation is local to each component. Exercise it through the
        # public entry point so that the disconnected duplicate block is present.
        with patch("landmarks.local_support", return_value={(i, i) for i in range(3)}), \
             patch("landmarks._page_evidence", return_value=(None, (links, links))):
            mask = filter_candidates(scores, screens, screens)
        self.assertEqual(mask[3:], scores[3:])
        self.assertTrue(links <= set(optimal_pairs(mask)))
        self.assertEqual(len(optimal_pairs(mask)), 5)

    def test_isolated_repair_does_not_cascade_or_overrule_a_model_tie(self):
        links = {(i, i) for i in range(5)}
        scores = [[.9 if i == j else .8 for j in range(5)] for i in range(5)]
        scores[1][0] = .9  # Row 1 is tied.
        scores[0][0] = .99
        partial = [[s if (i, j) in {(1, 0), (2, 2), (3, 3), (4, 4)} else 0.
                    for j, s in enumerate(row)] for i, row in enumerate(scores)]
        _reconcile(scores, partial, (links, links), list(map(max, scores)),
                   list(map(max, zip(*scores))), {(1, 0), (2, 2), (3, 3), (4, 4)})
        self.assertEqual(set(optimal_pairs(partial)), links - {(1, 1)})

    def test_transplanted_panel_cannot_outvote_a_repeatable_page_region(self):
        # One strip identifies pages across the whole batch. A recycled
        # panel supplies the conflicting local permutation and model scores.
        for position in range(4):
            def screen(k, shift):
                bands = [bytes([128]) * 1024 for _ in range(4)]
                bands[position] = bytes([16 + 32 * k + shift]) * 1024
                return Landmarks({}, b"", b"".join(bands))

            a = [screen(k, 0) for k in range(5)]
            b = [screen(k, 1) for k in range(5)]
            moving = {(i, (i + 1) % 5) for i in range(5)}
            scores = [[.999 if (i, j) in moving else .91 for j in range(5)] for i in range(5)]
            peaks = [.999] * 5
            diagonal = {(i, i) for i in range(5)}
            self.assertEqual(consensus(scores, a, b, moving, peaks, peaks), diagonal)
            # A single disagreement should leave the ordinary matcher in charge.
            almost = diagonal - {(0, 0)}
            self.assertIsNone(consensus(scores, a, b, almost, peaks, peaks))

    def test_tied_strips_cannot_form_a_screen_identity(self):
        screens = [Landmarks({}, b"", b"X" * 4096)] * 4
        scores = [[1.] * 4 for _ in range(4)]
        self.assertIsNone(consensus(scores, screens, screens, set(), [1.] * 4, [1.] * 4))

    def test_widening_one_card_does_not_multiply_its_support(self):
        def screen(points):
            buf = bytearray(8192)
            for x, y in points:
                buf[y * 4 * 32 + x] = 9
            return Landmarks({}, bytes(buf))

        blank = screen([])
        for points, expected in [
            ([(x, 2) for x in range(20)], 1),
            ([(3, y) for y in range(20)], 1),
            ([(x, y) for x in range(15) for y in (2, 3)], 2),
            ([(i, 2 * i) for i in range(8)], 8),
        ]:
            batch = [screen(points), blank, blank]
            self.assertEqual(_texture_votes(batch, batch)[0][0], expected)

    def test_nearest_context_requires_unique_winners_in_both_directions(self):
        # The first region is tied between two alternatives. Duplicate
        # patterns on the other side must still be considered competitors.
        def screens(values):
            return [Landmarks({}, bytes([v]) * 8192) for v in values]

        a, b = screens([1, 15, 240]), screens([3, 5, 15, 241])
        expected = [[0, 0, 0, 0], [0, 0, 256, 0], [0, 0, 0, 256]]
        self.assertEqual(_context_votes(a, b), expected)
        self.assertEqual(_context_votes(b, a), list(map(list, zip(*expected))))
        self.assertEqual(_context_votes(a, b + [b[-1]])[2], [0] * 5)

    def test_recovery_only_adds_eligible_links_between_unused_endpoints(self):
        a = [Landmarks({}, bytes([v]) * 8192) for v in (15, 51, 240)]
        b = [Landmarks({}, bytes([v]) * 8192) for v in (15, 51, 241)]
        for score, occupied, restored in [(.82, 0., .82), (.69, 0., 0.), (.82, .8, 0.)]:
            original = [[.98, .91, .8], [.92, .99, .75], [.85, .81, score]]
            partial = [[.98, 0., occupied], [0., .99, 0.], [0., 0., 0.]]
            recover(original, a, b, partial)
            self.assertEqual(partial, [[.98, 0., occupied], [0., .99, 0.], [0., 0., restored]])

    def test_native_scan_matches_independent_per_line_reference(self):
        rng = random.Random(127)
        for width in [5, 53, 54, 55, 120, 333]:
            pixels = bytearray()
            while len(pixels) < width * 101:
                pixels.extend(bytes([rng.randrange(5)]) * rng.choice([1, 5, 6, 7, 10, width]))
            image = Image.frombytes("L", (width, 101), bytes(pixels[:width * 101]))
            expected = {}
            for y in range(0, 101, 4):
                line = image.crop((0, y, width, y + 1)).tobytes()
                for run in re.finditer(rb"(.)\1{5,}", line, re.DOTALL):
                    x = run.end()
                    if x + 48 <= width:
                        expected.setdefault(line[x:x + 48], (x, y))
            self.assertEqual(_fragments(image), expected)

    def test_resized_subsets_with_shared_chrome(self):
        def panel(key, scale):
            image = Image.new("L", (512, 512), 245)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 510, 30), fill=90)
            for n in range(16):
                x = 48 + (n % 4) * 108
                y = 58 + (n // 4) * 108
                draw.rectangle((x, y, x + 11 * key + n, y + 24 + 3 * key), fill=30)
            size = int(512 * scale)
            return landmarks(image.resize((size, size), Image.Resampling.LANCZOS))

        left = [panel(key, 1) for key in range(1, 6)]
        scores = [[.998 if i == j else .94 for j in range(5)] for i in range(5)]
        for scales in [(1, 1, .75, 1, 1), (.75, 1.25, .75, 1.25, .75)]:
            with self.subTest(scales=scales):
                right = [panel(key, scale) for key, scale in zip(range(5, 0, -1), scales)]
                filtered = filter_candidates(scores, left, right)
                self.assertEqual(optimal_pairs(filtered), [(i, 4 - i) for i in range(5)])
                swapped = filter_candidates(list(map(list, zip(*scores))), right, left)
                self.assertEqual(filtered, list(map(list, zip(*swapped))))

    def test_empty_patches_are_not_page_identity(self):
        # Empty areas may be rare in a batch of dense pages.
        screens = [Landmarks({}, bytes([v]) * 8192) for v in (0, 12, 12, 255)]
        self.assertEqual(_texture_votes(screens, screens), [[0] * 4 for _ in screens])

    def test_near_unit_model_score_cannot_steal_an_identified_page(self):
        a = [landmarks(page(key)) for key in (10, 20, 30)]
        b = [landmarks(page(key)) for key in (20, 10, 40)]
        scores = [[.997, .998, .99999], [.998, .991, .969], [.981, .973, .976]]
        self.assertEqual(optimal_pairs(filter_candidates(scores, a, b)), [(0, 1), (1, 0)])

    def test_shared_sidebar_and_shifted_icons(self):
        a = [landmarks(page(key)) for key in (10, 20, 30)]
        b = [landmarks(page(key, -17)) for key in (20, 10, 40)]
        scores = [[.99, .88, .95], [.81, .99, .95], [.70, .77, .99]]
        original = [row.copy() for row in scores]
        filtered = filter_candidates(scores, a, b)
        self.assertEqual(optimal_pairs(filtered), [(0, 1), (1, 0)])
        self.assertEqual(scores, original)
        self.assertEqual(filtered[0][1], .88)
        self.assertEqual(filtered[1][0], .81)

    def test_one_row_of_repeated_votes_is_not_a_landmark(self):
        scores = [[.99, .80, .80], [.80, .99, .80], [.80, .80, .99]]
        features = [Landmarks({bytes([i, j]): (j, 20) for j in range(10)}, b"") for i in range(3)]
        self.assertEqual(filter_candidates(scores, features, features[::-1]), scores)
        scattered = [Landmarks({k: (x * 5, x * 4) for k, (x, y) in f.native.items()}, b"") for f in features]
        self.assertEqual(filter_candidates(scores, scattered, features[::-1]), scores)

    def test_uncontested_and_duplicate_edges_survive(self):
        a = [landmarks(page(key)) for key in (10, 20, 30, 30)]
        scores = [[.93 if i == j else .8 for j in range(4)] for i in range(4)]
        # Identical vectors can yield a dot product one ULP short of 1.
        scores[2][2] = scores[3][3] = 0.9999999999999999
        self.assertEqual(optimal_pairs(filter_candidates(scores, a, a)), [(i, i) for i in range(4)])
        scores = [[.90 if i == j else .50 for j in range(4)] for i in range(4)]
        self.assertEqual(filter_candidates(scores, a, a), scores)

    def test_swapped_artwork_does_not_veto_near_identical_first_choices(self):
        a = [landmarks(page(key)) for key in (10, 20, 30)]
        # A rotating promotion can move to a different page even while the
        # whole-screen embedding and filename identify the original page.
        b = [a[1], a[0], a[2]]
        scores = [[.99996, .97, .84], [.97, 1., .84], [.90, .90, .98]]
        filtered = filter_candidates(scores, a, b)
        self.assertEqual(optimal_pairs(filtered), [(0, 0), (1, 1), (2, 2)])

    def test_relative_contrast_survives_small_brightness_changes(self):
        def icon(index, shade):
            image = Image.new("L", (120, 64), 235 + shade)
            draw = ImageDraw.Draw(image)
            for row in range(8):
                y = row * 4
                draw.rectangle((15, y, 21 + index * 10 + row, y + 3), fill=20 + shade)
            return landmarks(image)

        left = [icon(i, 0) for i in range(3)]
        right = [icon(i, 5) for i in reversed(range(3))]
        scores = [[.85, .85, .85] for _ in range(3)]
        self.assertEqual(optimal_pairs(filter_candidates(scores, left, right)), [(0, 2), (1, 1), (2, 0)])

    def test_insufficient_evidence_and_threshold(self):
        a = [landmarks(page(key)) for key in (10, 20, 30)]
        b = [landmarks(page(key)) for key in (10, 60, 70)]
        scores = [[.99, .80, .80], [.80, .99, .80], [.80, .80, .69]]
        self.assertEqual(filter_candidates(scores, a, b), scores)
        self.assertNotIn((2, 2), optimal_pairs(filter_candidates(scores, a, a)))
        for size, shade in [((160, 100), "white"), ((10, 10), "black")]:
            blank = landmarks(Image.new("RGB", size, shade))
            self.assertFalse(blank.native)
            self.assertFalse(any(blank.texture))

    def test_preflight_features_are_shared_with_backend_and_roi(self):
        class IdenticalEmbeddings:
            def embed(self, content, *, dims):
                return {"embeddings": {d: [1.] + [0.] * (d - 1) for d in dims}}

        with TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            a.mkdir()
            b.mkdir()
            for i, key in enumerate((10, 20, 30)):
                page(key).save(a / f"{i}.png")
                page(key, 13).save(b / f"new{2 - i}.png")
            engine = RegressionEngine(IdenticalEmbeddings())
            self.addCleanup(engine.close)
            with patch("engine._image", side_effect=AssertionError("extra decode")), \
                 patch.object(engine, "_decision", return_value={"answers": {"q": {"noul": 0.0}}}):
                result = engine.run(a, b, generate=False)
            matched = [p["match"]["candidate_name"] for p in result["pairs"]]
            self.assertEqual(matched, ["new2.png", "new1.png", "new0.png"])
            self.assertEqual(result["summary"]["visual_pruned_edges"], 6)
            for pair in result["pairs"]:
                self.assertEqual(pair["match"]["method"], "mrl_cosine_256_1024")
                self.assertEqual(pair["match"]["batch_pruned_edges"], 6)
                self.assertEqual(pair["match"]["similarity"], 1.0)

            # A fresh matrix with identical scores did not prune any candidates.
            def copy_scores(scores, *args, **kwargs):
                return [row.copy() for row in scores]

            with patch("engine.filter_candidates", copy_scores), \
                 patch.object(engine, "_decision", return_value={"answers": {"q": {"noul": 0.0}}}):
                repeated = engine.run(a, b, generate=False)
            self.assertEqual(repeated["summary"]["visual_pruned_edges"], 0)
            for pair in repeated["pairs"]:
                self.assertNotIn("batch_pruned_edges", pair["match"])
