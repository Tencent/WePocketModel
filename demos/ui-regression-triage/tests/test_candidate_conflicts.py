"""Conflicting screenshot evidence must not be resolved by scan order."""

import math
import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from landmarks import Landmarks, _reconcile, filter_candidates, landmarks
from page_identity import reflow
from screen_features import _texture_votes
from matching import optimal_pairs


def screen(fragment, *bands):
    native = {bytes([fragment, y]): (12, y) for y in range(8)}
    luma = b"".join(bytes([15 + 30 * k]) * 1024 for k in bands)
    return Landmarks(native, bytes(8192), luma.ljust(4096, b"\0"))


class ReflowTests(unittest.TestCase):
    def setUp(self):
        # Equal-sized foregrounds move to disjoint positions. Only the first
        # three pages are strict reciprocal choices in the original matrix.
        self.left = [Landmarks({}, bytes([3]) * 8192, bytes(4096))] * 5
        self.right = [Landmarks({}, bytes([12]) * 8192, bytes(4096))] * 5
        self.anchors = {(0, 0), (1, 1), (2, 2)}
        self.scores = [[.99 if (i, j) in self.anchors else .5 for j in range(5)]
                       for i in range(5)]
        self.scores[3] = [.9, .5, .5, .82, .5]
        self.scores[4] = [.5, .5, .5, .8, .78]

    def check_both_directions(self, expected, supported=None):
        def inverse(links):
            return None if links is None else {(j, i) for i, j in links}

        supported = set() if supported is None else supported
        self.assertEqual(reflow(self.scores, self.left, self.right, supported), expected)
        reverse = [list(col) for col in zip(*self.scores)]
        self.assertEqual(reflow(reverse, self.right, self.left, inverse(supported)), inverse(expected))

    def test_only_an_original_anchor_can_block_a_better_choice(self):
        # Page 3 can fall back to its second choice because 0 is taken.
        # This must not unlock another second choice for page 4.
        self.check_both_directions(self.anchors | {(3, 3)}, {(1, 1)})
        self.scores[3][1] = .88  # Two better options, both taken.
        self.check_both_directions(self.anchors)

    def test_tied_choices_cannot_supply_anchors_or_runner_ups(self):
        self.scores[3][4] = .82
        self.check_both_directions(self.anchors)
        self.scores[0][1] = .99  # Two reciprocal anchors no longer form a majority.
        self.check_both_directions(None)

    def test_both_anchors_and_runner_ups_must_meet_the_cutoff(self):
        self.scores[4][3:] = [.6, .5]
        self.scores[3][3] = .7
        self.check_both_directions(self.anchors | {(3, 3)})
        self.scores[3][3] = math.nextafter(.7, 0.)
        self.check_both_directions(self.anchors)
        self.scores[2][2] = math.nextafter(.7, 0.)
        self.check_both_directions(None)

    def test_conflicting_support_stable_layout_or_empty_foreground_abstains(self):
        self.check_both_directions(None, {(0, 1)})
        # Foreground 0011 and 0101 overlap by exactly half.
        self.right[2] = self.right[2]._replace(texture=bytes([5]) * 8192)
        self.check_both_directions(None)
        self.right[2] = self.right[0]
        self.left[4] = self.left[4]._replace(texture=bytes(8192))
        self.check_both_directions(None)

    def test_visual_fallback_cannot_trigger_reflow(self):
        # Isolated 1 and 2 cannot lend their votes to a different component.
        self.assertEqual(filter_candidates(self.scores, self.left, self.right), self.scores)
        # Connect the same anchors without changing any first or second choice.
        self.scores[0][1] = self.scores[0][2] = .70
        filtered = filter_candidates(self.scores, self.left, self.right, model_evidence=True)
        self.assertEqual(set(optimal_pairs(filtered)), self.anchors | {(3, 3)})
        fallback = filter_candidates(self.scores, self.left, self.right, model_evidence=False)
        self.assertEqual(fallback, self.scores)


class CandidateConflictTests(unittest.TestCase):
    def test_competing_for_one_column_is_not_full_coverage(self):
        def frame(shade, *panels):
            native = {bytes([panel, y]): (12, 4 * y) for panel in panels for y in range(8)}
            return Landmarks(native, bytes(8192), bytes([shade]) * 4096)

        left = [frame(10 + 30 * i, i) for i in range(6)]
        right = left[:4] + [frame(250, 4, 5), frame(160)]
        scores = [[.99 if i == j else .85 for j in range(6)] for i in range(6)]
        # Every row has a local vote, but both final rows point to column 4.
        # The strip can still recover the last page.
        filtered = filter_candidates(scores, left, right, model_evidence=False)
        self.assertEqual(optimal_pairs(filtered), [(i, i) for i in range(6)])

    def test_preview_does_not_replace_a_full_assignment_on_partial_evidence(self):
        local = {(i, i) for i in range(6)}
        proposed = {(0, 1), (1, 0), (2, 2), (3, 3), (4, 4)}
        # Context recovery filled the sixth gap after the initial local vote.
        supported = local - {(5, 5)}
        scores = [[.9] * 6 for _ in range(6)]
        for model in (False, True):
            result = [[.9 if i == j else 0. for j in range(6)] for i in range(6)]
            _reconcile(scores, result, (proposed, proposed), [.9] * 6, [.9] * 6, supported,
                       model_evidence=model)
            self.assertEqual(set(optimal_pairs(result)), proposed if model else local)

    def assert_alignment(self, scores, left, right):
        # Reverse one side so an unfiltered tie cannot pass by input order.
        right = right[::-1]
        scores = [row[::-1] for row in scores]
        expected = [(i, len(left) - 1 - i) for i in range(len(left))]
        transposed = [list(col) for col in zip(*scores)]
        for matrix, a, b in ((scores, left, right), (transposed, right, left)):
            filtered = filter_candidates(matrix, a, b, model_evidence=True)
            self.assertEqual(optimal_pairs(filtered), expected)

    def test_equal_conflicting_strips_do_not_depend_on_position(self):
        left = [screen(i, i, i) for i in range(4)]
        scores = [[.9] * 4 for _ in left]
        # One strip agrees with native fragments. An equally strong one rotates.
        for order in (1, -1):
            right = [screen(i, *(i, (i + 1) % 4)[::order]) for i in range(4)]
            with self.subTest(order=order):
                self.assert_alignment(scores, left, right)

    def test_tied_strips_with_no_confirmed_majority_abstain(self):
        # The two strips agree on 0, 1, 2. Only 0, 3, 4 pass the local margin.
        def frame(i, after):
            image = Image.new("L", (64, 64), 128)
            other = (0, 1, 2, 4, 3)[i] if after else i
            for x, y, k in ((0, 0, i), (24, 32, other)):
                image.paste((0, 10, 10, 20, 30)[k], (x, y, x + 8, y + 8))
                image.paste(10 * k + 4 * after, (x + 16, y, x + 24, y + 8))
            return Landmarks({}, bytes(8192), image.tobytes())

        left = [frame(i, False) for i in range(5)]
        right = [frame(i, True) for i in range(5)]
        scores = [[.9] * 5 for _ in left]
        self.assertEqual(filter_candidates(scores, left, right), scores)

    def test_independent_votes_and_coverage_require_distinct_endpoints(self):
        # Each shared L shape spans six rows and columns but allows only two hits.
        edges = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 4)]
        left, right = ([bytearray(8192) for _ in range(6)] for _ in range(2))
        stride = 4 * 32  # Four scanlines per tile, 32 packed bytes per scanline.
        for k, (i, j) in enumerate(edges):
            offset = k * 8 * stride
            for data in (left[i], right[j]):
                for step in range(6):
                    data[offset + step] = data[offset + step * stride] = 1
        a, b = ([Landmarks({}, bytes(buf)) for buf in side] for side in (left, right))
        votes = _texture_votes(a, b)
        self.assertEqual([votes[i][j] for i, j in edges], [2] * len(edges))
        # Four baselines and five candidates have votes, yet only two pairs fit.
        scores = [[.9] * 6 for _ in a]
        self.assertEqual(filter_candidates(scores, a, b), scores)

    def test_luma_can_establish_coverage_without_exact_fragments_or_texture(self):
        def panel(shade):
            image = Image.new("L", (256, 256), 240)
            for x in (32, 144):
                for y in (32, 144):
                    image.paste(shade, (x, y, x + 64, y + 64))
            return landmarks(image)

        left = [panel(10 + 30 * i) for i in range(5)]
        right = [panel(11 + 30 * i) for i in range(5)]
        scores = [[.99 if j == (i + 1) % 5 else .95 for j in range(5)] for i in range(5)]
        self.assert_alignment(scores, left, right)

    def test_consensus_preserves_disconnected_duplicate_block(self):
        left = [screen(i, i) for i in (0, 1, 2, 3, 3)]
        right = [screen(0, 2), screen(2, 1), screen(1, 0), *left[3:]]
        scores = [[.9] * 3 + [.6] * 2 for _ in range(3)]
        scores.extend([[.6] * 3 + [1.] * 2 for _ in range(2)])
        filtered = filter_candidates(scores, left, right)
        self.assertEqual(filtered[3:], scores[3:])
        self.assertEqual(optimal_pairs(filtered)[:3], [(0, 2), (1, 1), (2, 0)])

    def test_disconnected_pair_cannot_undo_a_corroborated_swap(self):
        swap = (1, 0, 2, 3, 4)
        left = [screen(i, i) for i in range(5)]
        right = [screen(k, i) for i, k in enumerate(swap)]
        scores = [[.99 if i == k else .85 for k in swap] for i in range(5)]
        self.assert_alignment(scores, left, right)

        # The sixth page keeps its native fragments through a large brightness
        # change. Its only eligible edge is isolated from the original five.
        left.append(screen(5)._replace(luma=bytes([255]) * 4096))
        right.append(screen(5))
        scores = [row + [.4] for row in scores] + [[.4] * 5 + [.99]]
        self.assert_alignment(scores, left, right)

    def test_two_fields_can_correct_a_panel_swap_covering_exactly_half(self):
        def frame(page, panel, change):
            image = Image.new("L", (64, 64), 60 + panel * 10 + change)
            image.paste(200, (0, 0, 64, 8))
            for x in (8, 40):
                image.paste(10 + page * 30 + change, (x, 0, x + 8, 8))
            return screen(panel)._replace(luma=image.tobytes())

        swap = (1, 0, 2, 3)
        left = [frame(i, i, 0) for i in range(4)]
        right = [frame(i, k, 1) for i, k in enumerate(swap)]
        scores = [[.999 if i == k else .85 for k in swap] for i in range(4)]
        self.assert_alignment(scores, left, right)

    def test_one_field_cannot_replace_an_added_endpoint_at_half_coverage(self):
        links = {(i, i) for i in range(4)}
        supported = {(0, 1), (1, 4), (2, 2), (3, 3)}
        scores = [[.99 if (i, j) in supported else .85 for j in range(5)] for i in range(4)]
        result = [[s if s == .99 else 0. for s in row] for row in scores]
        _reconcile(scores, result, (links, set()), list(map(max, scores)),
                   list(map(max, zip(*scores))), supported)
        self.assertEqual(set(optimal_pairs(result)), supported)
