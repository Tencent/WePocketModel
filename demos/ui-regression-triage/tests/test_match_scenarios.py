"""Cross-release matching with changing artwork and displaced layouts."""
import math
import random
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import RegressionEngine
from landmarks import filter_candidates, landmarks
from page_identity import _aligned_cells, aligned_identity
from matching import optimal_pairs


STATIONS = (
    ("After Hours", "#543979"), ("Riverside", "#138780"), ("Sunroom", "#fea936"),
    ("The Outpost", "#384c62"), ("Bluebird FM", "#48b7eb"), ("Orchard", "#79924d"),
    ("Lighthouse Radio", "#b24059"),
)
RECORDS = (
    ("Spring Run", "#205d99"), ("Wake Up", "#f5ae54"), ("Heartbeat", "#ba3758"),
    ("Out West", "#489559"), ("Soft Landing", "#8a56a3"), ("First Light", "#46c5c0"),
)


def _player(station, record, size):
    name, brand = station
    title, cover = record
    image = Image.new("RGB", (216, 320), "#f3f4f8")
    draw = ImageDraw.Draw(image)
    draw.ellipse((10, 8, 42, 40), fill=brand)
    draw.text((22, 18), name[0], fill="white")
    draw.text((51, 11), name, fill="#132340")
    draw.text((51, 25), "Live radio", fill="#647084")
    draw.rounded_rectangle((12, 52, 204, 244), 8, fill=cover)
    draw.ellipse((46, 86, 170, 210), fill="#252434")
    draw.ellipse((87, 127, 129, 169), fill=cover)
    draw.ellipse((105, 145, 111, 151), fill="white")
    draw.text((24, 63), title, fill="white")
    draw.text((12, 257), "Now playing", fill="#647084")
    draw.text((12, 276), title, fill="#132340")
    draw.ellipse((162, 258, 202, 298), fill="#132340")
    draw.polygon([(178, 270), (178, 286), (190, 278)], fill="white")
    return image.resize(size, Image.Resampling.LANCZOS)


def make_screens(tmpdir, *, resize=True):
    """Return input directories and the expected filename pairs separately."""
    baseline, candidate = (Path(tmpdir) / side for side in ("baseline", "candidate"))
    rng = random.Random(42)
    versions = []
    # One station leaves, one joins. Every record changes stations.
    for folder, stations, playlist in (
        (baseline, STATIONS[:6], (0, 1, 2, 3, 4, 5)),
        (candidate, STATIONS[:5] + STATIONS[6:], (4, 5, 3, 1, 2, 0)),
    ):
        folder.mkdir()
        names = {}
        for index, (station, track) in enumerate(zip(stations, playlist)):
            name = f"{rng.getrandbits(64):016x}.png"
            size = (432, 640)
            if resize and folder == candidate:
                size = (324, 480) if index % 2 else (540, 800)
            _player(station, RECORDS[track], size).save(folder / name)
            names[station] = name
        versions.append(names)
    left, right = versions
    return baseline, candidate, {(left[s], right[s]) for s in left.keys() & right.keys()}


class CoverBackend:
    """Simulate embeddings dominated by album art, using only pixels."""

    def embed(self, content, *, dims):
        with Image.open(content[0]["path"]) as image:
            rgb = image.getpixel((image.width // 8, image.height // 3))
        vector = [255, *rgb]
        norm = math.hypot(*vector)
        unit = [v / norm for v in vector]
        return {"embeddings": {d: unit + [0.] * (d - len(unit)) for d in dims}}

    def decide(self, request, *, images):
        return {"answers": {"q": {"noul": 0.0}}}


class StationMatchingTests(unittest.TestCase):
    def test_matches_station_despite_rotating_album_art(self):
        for resize in (False, True):
            with self.subTest(resize=resize), TemporaryDirectory() as root:
                before, after, truth = make_screens(root, resize=resize)
                self.assertEqual(len(truth), 5)
                runner = RegressionEngine(CoverBackend())
                self.addCleanup(runner.close)
                result = runner.run(before, after, generate=False)
                pairs = [(p["match"]["baseline_name"], p["match"]["candidate_name"])
                         for p in result["pairs"]]
                self.assertCountEqual(pairs, truth)
                for side, folder, index in (("baseline", before, 0), ("candidate", after, 1)):
                    unmatched = {p.name for p in folder.iterdir()} - {pair[index] for pair in truth}
                    self.assertCountEqual([p["name"] for p in result["unmatched_" + side]], unmatched)


class DisplacedLayoutTests(unittest.TestCase):
    order = (2, 4, 1, 0, 3)

    @staticmethod
    def playlist(page, change=0, offset=(0, 0)):
        image = Image.new("RGB", (256, 256), "white")
        draw = ImageDraw.Draw(image)
        shade = (30 + 35 * page + change,) * 3
        for y in range(32, 232, 40):
            draw.rounded_rectangle((16, y, 240, y + 31), 6, fill="#e5e8eb")
            draw.ellipse((24, y + 4, 46, y + 26), fill="#0b2042")
            draw.rectangle((64, y + 8, 128 + 14 * page, y + 21), fill=shade)
            draw.ellipse((211, y + 8, 225, y + 22), fill=shade)
        viewport = Image.new("RGB", image.size, "white")
        viewport.paste(image, offset)
        if offset == (0, 16):
            viewport.paste("#f1bb46", (0, 0, 256, 16))
        return landmarks(viewport)

    def setUp(self):
        self.left = [self.playlist(i) for i in range(5)]
        self.expected = {(page, j) for j, page in enumerate(self.order)}
        # The whole-screen ranking consistently prefers the next page.
        self.scores = [[.99 if i == (page + 1) % 5 else .91 for page in self.order]
                       for i in range(5)]

    def test_small_inset_and_notification_bar_recover_displaced_pages(self):
        for offset in ((4, 4), (0, 16)):
            # Three pages only change shade. The last two also move.
            right = [self.playlist(page, 1, offset if page >= 3 else (0, 0))
                     for page in self.order]
            transposed = [list(row) for row in zip(*self.scores)]
            with self.subTest(offset=offset):
                forward = filter_candidates(self.scores, self.left, right)
                reverse = filter_candidates(transposed, right, self.left)
                self.assertEqual(set(optimal_pairs(forward)), self.expected)
                self.assertEqual([list(row) for row in zip(*reverse)], forward)

    def test_duplicate_playlists_and_conflicting_anchors_do_not_create_links(self):
        right = [self.playlist(min(page, 3), 1, (0, 16)) for page in self.order]
        anchors = {(i, j) for i, j in self.expected if i < 3}
        links, _ = aligned_identity(self.scores, self.left, right, anchors)
        self.assertEqual(links, anchors)
        wrong = {((i + 1) % 5, j) for i, j in anchors}
        self.assertIsNone(aligned_identity(self.scores, self.left, right, wrong)[0])

    def test_aligned_page_still_needs_an_eligible_score(self):
        right = [self.playlist(page, 1, (0, 16)) for page in self.order]
        anchors = {(i, j) for i, j in self.expected if i < 3}
        column = self.order.index(4)
        self.scores[4][column] = .69
        links, _ = aligned_identity(self.scores, self.left, right, anchors)
        self.assertEqual(links, self.expected - {(4, column)})

    def test_diagonal_movement_keeps_both_grid_lines_at_the_corner(self):
        def grid(x, y):
            image = Image.new("L", (256, 256), 255)
            image.paste(0, (x, 0, x + 8, 256))
            image.paste(0, (0, y, 256, y + 8))
            return landmarks(image)

        # Each line continues offscreen. Both ends need to move with it.
        a, b = grid(12, 12), grid(16, 8)
        self.assertEqual(_aligned_cells([a], [b])[0][0][0], 0)

    def test_footer_cannot_wrap_into_a_new_header(self):
        before = Image.new("L", (256, 256), 255)
        before.paste(0, (0, 8, 256, 12))
        before.paste(0, (0, 240, 256, 256))
        after = Image.new("L", before.size, 255)
        after.paste(0, (0, 0, 256, 16))
        after.paste(0, (0, 24, 256, 28))
        after.paste(0, (0, 32, 256, 48))
        # A circular scroll by 16 px would match the first 32 px exactly.
        a, b = landmarks(before), landmarks(after)
        self.assertGreater(_aligned_cells([a], [b])[0][0][0], 0)
