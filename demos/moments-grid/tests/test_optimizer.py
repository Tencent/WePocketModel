"""Regression tests for fixed-grid optimality and constrained photo selection."""

from __future__ import annotations

import random
import sys
import unittest
from itertools import combinations, permutations
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cache_store import CacheStore, SessionData, StoredPhoto
from pipeline import (
    CATEGORY_ANCHORS,
    BurstGroupResult,
    _free_orders,
    arrange_slots_2opt,
    curate_session,
    select_and_arrange,
)
from wepm_backend import MockBackend


def album(groups):
    photos, bursts = {}, []
    for group in groups:
        bursts.append(BurstGroupResult(group, group[0], list(group), 0.0))
        for pid in group:
            photos[pid] = {
                "id": pid, "burstGroupId": group, "category": "food", "takenAt": None,
                "themeScore": 0.8, "qualityScore": 0.8, "sharpness": 0.9, "excludePenalty": 0.0,
            }
    return photos, bursts


def reference(photos, sim, fixed):
    """Enumerate in Python with integer costs and independently constructed edges."""
    size = len(photos)
    width = 2 if size == 4 else 3
    edges = [
        (a, b) for a, b in combinations(range(size), 2)
        if abs(a // width - b // width) + abs(a % width - b % width) == 1
    ]
    costs = {
        a: {
            b: round(10000 * sim.get(a, {}).get(b, 0))
            + 1500 * (photos[a]["category"] == photos[b]["category"])
            for b in photos
        }
        for a in photos
    }
    free = [i for i in range(size) if i not in fixed]
    timeline = sorted(
        set(photos) - set(fixed.values()),
        key=lambda p: (photos[p]["takenAt"] is None, photos[p]["takenAt"], p),
    )
    order = [fixed.get(i) for i in range(size)]
    best = None
    for perm in permutations(range(len(free))):
        for i, rank in zip(free, perm, strict=True):
            order[i] = timeline[rank]
        energy = sum(costs[order[a]][order[b]] for a, b in edges)
        key = energy, sum(abs(i - rank) for i, rank in enumerate(perm)), perm
        if best is None or key < best:
            best, result = key, order.copy()
    return result


class TestLayout(unittest.TestCase):
    def test_cached_orders_cover_every_permutation_in_tie_break_order(self):
        for n in range(2, 9):
            expected = sorted(
                permutations(range(n)),
                key=lambda order: sum(abs(i - rank) for i, rank in enumerate(order)),
            )
            self.assertEqual(list(map(tuple, _free_orders(n).T.tolist())), expected)

    def test_matches_exhaustive_reference_with_locks_and_center(self):
        rng = random.Random(230)
        for size, locks in [(1, {}), (3, {}), (4, {2: "b"}), (6, {}), (9, {}), (9, {0: "a", 4: "b"})]:
            with self.subTest(size=size, locks=locks):
                photos, _ = album("abcdefghi"[:size])
                for p in photos.values():
                    p["takenAt"] = rng.choice(["09:00", "10:00", None])
                    p["category"] = rng.choice(["food", "street", "portrait"])
                photos["a"]["qualityScore"] = 1.0
                sim = {p: {} for p in photos}
                for a, b in combinations(photos, 2):
                    sim[a][b] = sim[b][a] = rng.randint(-10000, 10000) / 10000
                slots = arrange_slots_2opt(list(reversed(photos)), locks, photos, sim)
                fixed = {4: "a", **locks} if size == 9 else locks
                self.assertEqual([s["photoId"] for s in slots], reference(photos, sim, fixed))
                self.assertEqual([s["slotIndex"] for s in slots if s["locked"]], sorted(locks))
                self.assertEqual([s["slotIndex"] for s in slots if s["isCenter"]], [4] if size == 9 else [])

    def test_six_grid_swap_local_minimum(self):
        # Orthogonal unit vectors. Pairwise improving swaps stop at 2.30 instead of 2.00.
        photos, _ = album("abcdef")
        vectors = dict(zip(photos, [1, 0, 0, 0, 2, 0], strict=True))
        for p in "abd":
            photos[p]["category"] = "street"
        sim = {a: {b: float(vectors[a] == vectors[b]) for b in photos} for a in photos}
        slots = arrange_slots_2opt(list(photos), {}, photos, sim)
        self.assertEqual([s["photoId"] for s in slots], list("bedcaf"))

    def test_equal_cost_prefers_time_then_id_and_missing_dates_last(self):
        photos, _ = album("abcdef")
        for pid, time in zip("bcd", ["11:00", "09:00", "09:00"], strict=True):
            photos[pid]["takenAt"] = time
        slots = arrange_slots_2opt(list("fedcba"), {1: "e"}, photos, {})
        self.assertEqual([s["photoId"] for s in slots], list("cedbaf"))


class TestSelection(unittest.TestCase):
    def select(self, photos, groups, target=3, quota=0, locks=(), sim=None):
        _, count, warnings, slots = select_and_arrange(
            photos_map=photos, burst_groups=groups, sim_matrix=sim or {},
            requested_target=target, portrait_quota=quota,
            locked_slots=[{"slotIndex": i, "photoId": p} for i, p in locks],
        )
        self.assertEqual(count, len(slots))
        ids = [s["photoId"] for s in slots]
        self.assertEqual(len(set(ids)), count)
        return ids, [w["code"] for w in warnings]

    def test_filtered_representative_and_nonrepresentative_lock(self):
        photos, groups = album(["ab", "c", "d"])
        photos["a"]["excludePenalty"] = 0.85
        photos["b"]["sharpness"] = 0.20
        ids, warnings = self.select(photos, groups)
        self.assertCountEqual(ids, "bcd")
        self.assertFalse(warnings)
        photos["b"]["sharpness"] = 0.19
        self.assertEqual(self.select(photos, groups)[1], ["INSUFFICIENT_SCENES"])
        for target in (3, None):
            ids, warnings = self.select(photos, groups, target, locks=[(2, "b")])
            self.assertEqual(ids, list("cdb"))
            self.assertFalse(warnings)

    def test_duplicate_cannot_bypass_a_verified_category_to_fill_quota(self):
        backend = MockBackend()
        cache = CacheStore()
        key = backend.fingerprint
        axes = np.eye(len(CATEGORY_ANCHORS) + 1, 1024, dtype=np.float32)
        anchors = dict(zip(CATEGORY_ANCHORS, axes[:-1], strict=True))
        for category, text in CATEGORY_ANCHORS.items():
            cache.set_text_embedding(key, text, anchors[category])
        cache.set_text_embedding(key, "theme", axes[-1])
        # Embeddings narrowly favor portrait, but the model verified landscape.
        image = 0.71 * anchors["portrait"] + 0.70 * anchors["landscape"]
        image /= np.linalg.norm(image)
        cache.set_image_cache(key, "same", {"embedding_1024": image.tolist(), "category_choice": "landscape"})
        cache.set_score_cache(key, "same", "theme", {"qualityScore": 0.5, "scoreProbs": [0, 0, 1, 0, 0]})
        photos = {
            pid: StoredPhoto(pid, pid, pid, pid, Path(), Path(), 1, 1, None, "same", 0.8, np.zeros((64, 64)))
            for pid in "ab"
        }
        session = SessionData("test", "", Path(), photos, ["b", "a"])
        req = {"theme": "theme", "targetCount": 1, "portraitQuota": 1}
        with patch("pipeline.regenerate_caption", return_value={"seconds": 0}):
            result = curate_session(backend, cache, session, req)
            self.assertEqual(result["photos"]["b"]["category"], "landscape")
            self.assertEqual(result["warnings"][0]["code"], "INSUFFICIENT_PORTRAITS")
            # A distinct shot in the same burst keeps its own category.
            photos["b"].sha256 = "similar"
            cache.set_image_cache(key, "similar", {"embedding_1024": image.tolist()})
            result = curate_session(backend, cache, session, req)
            self.assertEqual(result["slots"][0]["photoId"], "b")
            self.assertEqual(result["photos"]["b"]["categorySource"], "embedding")
            # An explicit correction applies to this ID alone.
            photos["b"].sha256 = "same"
            result = curate_session(backend, cache, session, {**req, "categoryOverrides": {"b": "portrait"}})
            self.assertEqual(result["slots"][0]["photoId"], "b")
            self.assertEqual(result["photos"]["a"]["category"], "landscape")
            self.assertEqual(result["photos"]["b"]["categorySource"], "manual")

    def test_out_of_window_alternates_ignore_input_order(self):
        # Fill the scoring window with 24 unrelated non-portraits. In each of the
        # remaining bursts the excluded representative has a usable portrait.
        head = [str(i) for i in range(24)]
        ids = head + list("abcd")
        session = SessionData("test", "", Path(), {}, ids)
        backend = MockBackend()
        cache = CacheStore()
        key = backend.fingerprint
        basis = np.eye(28, 1024, dtype=np.float32)
        cache.set_text_embedding(key, "theme", basis[0])
        cache.set_text_embedding(key, "avoid", basis[1])
        # Theme similarity, exclusion similarity, sharpness, shared burst axis.
        tail = {
            "a": (0.04, 0.30, 0.95, 26), "b": (0.06, 0.21, 0.35, 26),
            "c": (0.00, 0.30, 0.70, 27), "d": (0.056, 0.21, 0.53, 27),
        }
        for i, pid in enumerate(ids):
            t, e, sharp, axis = tail.get(pid, (0.4, 0.0, 0.8, i + 2))
            emb = t * basis[0] + e * basis[1] + (1 - t * t - e * e) ** 0.5 * basis[axis]
            cache.set_image_cache(key, pid, {"embedding_1024": emb.tolist()})
            if pid in head:
                cache.set_score_cache(key, pid, "theme", {"qualityScore": 0.5, "scoreProbs": [0, 0, 1, 0, 0]})
            session.photos[pid] = StoredPhoto(
                pid, pid, pid, pid, Path(), Path(), 1, 1, None, pid, sharp, np.zeros((64, 64)),
            )
            session.manual_categories[pid] = "portrait" if pid in "bd" else "food"

        with patch("pipeline.regenerate_caption", return_value={"seconds": 0}):
            for order in ("abcd", "bacd", "dcba"):
                request = {
                    "photoIds": head + list(order), "theme": "theme", "exclude": "avoid",
                    "targetCount": 1, "portraitQuota": 1,
                }
                result = curate_session(backend, cache, session, request)
                self.assertEqual(result["slots"][0]["photoId"], "b")
                self.assertEqual(result["photos"]["b"]["qualityScore"], 0.4753)

    def test_mixed_bursts_can_satisfy_either_quota_without_reusing_a_group(self):
        photos, groups = album(["ab", "cd", "ef"])
        for pid in "ace":
            photos[pid]["category"] = "portrait"
        for quota in range(4):
            ids, warnings = self.select(photos, groups, quota=quota)
            self.assertFalse(warnings)
            self.assertEqual(sum(pid in "ace" for pid in ids), quota)
            self.assertEqual(len({photos[p]["burstGroupId"] for p in ids}), 3)
        ids, warnings = self.select(photos, groups, quota=3, locks=[(0, "b")])
        self.assertEqual(ids[0], "b")
        self.assertCountEqual(ids, "bce")
        self.assertEqual(warnings, ["INSUFFICIENT_PORTRAITS"])

    def test_shortage_and_explicit_locks(self):
        photos, groups = album(["ab", "c", "d"])
        for p in photos.values():
            p["category"] = "portrait"
        ids, warnings = self.select(photos, groups)
        self.assertEqual(warnings, ["INSUFFICIENT_NON_PORTRAITS"])
        ids, warnings = self.select(photos, groups, target=4, locks=[(1, "a"), (2, "b"), (0, "b")])
        self.assertEqual(ids[1:3], ["a", "b"])
        self.assertEqual(warnings, ["LOCKED_EXCEEDS_QUOTA"])
        for p in photos.values():
            p["excludePenalty"] = 1.0
        ids, warnings = self.select(photos, groups, target=9, locks=[(8, "c")])
        self.assertEqual(ids, ["a"])
        self.assertIn("INSUFFICIENT_SCENES", warnings)

    def test_replacement_rescores_the_whole_set_and_respects_locks(self):
        photos, groups = album("abcd")
        photos["a"]["qualityScore"] = 0.9
        sim = {"a": {"b": 0.7, "c": 0.7}, "b": {"a": 0.7}, "c": {"a": 0.7}}
        ids, _ = self.select(photos, groups, sim=sim)
        self.assertCountEqual(ids, "bcd")
        self.assertEqual(photos["a"]["redundancyPenalty"], 0.7)
        self.assertTrue(all(photos[p]["finalScore"] == 0.8 for p in ids))
        locked, _ = self.select(photos, groups, sim=sim, locks=[(0, "a")])
        self.assertEqual(locked[0], "a")

    def test_replacement_accounts_for_both_directions_and_retained_neighbors(self):
        photos, groups = album("abcdef")
        for pid, quality in zip("def", [0.77, 0.74, 0.71], strict=True):
            photos[pid]["qualityScore"] = quality
        # C wins greedily. D still heavily penalizes A. E and F both leave
        # A's maximum at the similarity to locked B, so E wins on quality.
        sim = {"a": {"b": 0.6, "c": 0.95, "d": 0.85, "e": 0.6}}
        ids, _ = self.select(photos, groups, locks=[(0, "a"), (1, "b")], sim=sim)
        self.assertEqual(ids, list("abe"))
        self.assertEqual(photos["a"]["redundancyPenalty"], 0.6)
        self.assertEqual(photos["b"]["redundancyPenalty"], 0.0)
        self.assertEqual(photos["e"]["redundancyPenalty"], 0.0)

    def test_reject_higher_total_that_would_worsen_best_layout(self):
        photos, groups = album("abcd")
        photos["a"]["qualityScore"] = 0.9
        photos["d"].update(themeScore=0.6, qualityScore=0.6)
        # A and B can be separated. D would have to sit beside a similar photo.
        sim = {a: {"d": 0.1} for a in "abc"}
        sim["d"] = dict.fromkeys("abc", 0.1)
        sim["a"]["b"] = sim["b"]["a"] = 0.45
        ids, _ = self.select(photos, groups, sim=sim)
        self.assertCountEqual(ids, "abc")
        self.assertEqual(ids[1], "c")

    def test_higher_raw_total_must_not_reduce_displayed_scores(self):
        photos, groups = album("abcd")
        for pid, theme in zip(photos, [0.7, 0.7, 0.601, 0.6009], strict=True):
            photos[pid].update(themeScore=theme, qualityScore=0.7)
        sim = {"a": {"c": 0.6, "d": 0.5999}, "c": {"a": 0.6}, "d": {"a": 0.5999}}
        ids, _ = self.select(photos, groups, locks=[(0, "a"), (1, "b")], sim=sim)
        self.assertEqual(ids, list("abc"))

    def test_infeasible_quota_does_not_promote_unrelated_burst_members(self):
        photos, groups = album(["a", "b", "c", "de"])
        photos["d"]["excludePenalty"] = 1.0
        photos["e"].update(themeScore=0.81, qualityScore=0.81, category="street")
        sim = {a: {b: 0.1 for b in photos if (a in "de") != (b in "de")} for a in photos}
        ids, warnings = self.select(photos, groups, quota=1, sim=sim)
        self.assertCountEqual(ids, "abc")
        self.assertEqual(warnings, ["INSUFFICIENT_PORTRAITS"])


if __name__ == "__main__":
    unittest.main()
