"""Unit tests for burst clustering, normalization, constrained selection, 2-opt layout, slot candidates, and captions."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from cache_store import CacheStore, SessionData, StoredPhoto
from pipeline import (
    BurstCandidate,
    BurstGroupResult,
    arrange_slots_2opt,
    build_caption_prompt,
    cluster_bursts,
    compute_exclude_penalties,
    get_slot_candidates,
    minmax_normalize,
    select_and_arrange,
)


def _unit_vec(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0 else arr


class TestPipelineAlgorithms(unittest.TestCase):
    def test_burst_clustering_time_missing_and_anti_chain_drift(self) -> None:
        base_gray = np.full((64, 64), 0.5, dtype=np.float32)
        near_gray = np.full((64, 64), 0.54, dtype=np.float32)

        # Anchor at angle 0; B at ~18 deg (cos ~0.95 >= 0.90); C at ~36 deg (cos with B ~0.95, cos with A ~0.81 < 0.90)
        # Anti-chain-drift must NOT merge C into A's cluster!
        v_a = _unit_vec([1.0, 0.0, 0.0, 0.0])
        v_b = _unit_vec([0.95, 0.3122, 0.0, 0.0])
        v_c = _unit_vec([0.81, 0.5864, 0.0, 0.0])
        # Same visual as A but 10 minutes later (>120s) -> separate group
        v_later = _unit_vec([0.99, 0.141, 0.0, 0.0])
        # Missing timestamp: requires cos >= 0.93 and mad <= 0.12
        v_notime_close = _unit_vec([0.96, 0.28, 0.0, 0.0])
        v_notime_border = _unit_vec([0.91, 0.4146, 0.0, 0.0])  # < 0.93 -> must not merge without time

        items = [
            BurstCandidate("p1", "1.jpg", "2026-10-03T09:00:00", 0.85, 0.7, v_a, base_gray),
            BurstCandidate("p2", "2.jpg", "2026-10-03T09:00:15", 0.92, 0.8, v_b, near_gray),
            BurstCandidate("p3", "3.jpg", "2026-10-03T09:00:30", 0.90, 0.75, v_c, near_gray),
            BurstCandidate("p4", "4.jpg", "2026-10-03T09:10:00", 0.88, 0.72, v_later, base_gray),
            BurstCandidate("p5", "5.jpg", None, 0.80, 0.60, v_notime_close, near_gray),
            BurstCandidate("p6", "6.jpg", None, 0.80, 0.60, v_notime_border, near_gray),
        ]
        groups = cluster_bursts(items)
        by_member = {m: g for g in groups for m in g.member_ids}

        # p1 and p2 merge; p2 wins as representative (higher sharpness + theme)
        self.assertEqual(by_member["p1"].group_id, by_member["p2"].group_id)
        self.assertEqual(by_member["p1"].representative_id, "p2")
        # Anti-chain-drift: p3 must be in a different group from p1
        self.assertNotEqual(by_member["p3"].group_id, by_member["p1"].group_id)
        # Time diff > 120s: p4 must be separate from p1
        self.assertNotEqual(by_member["p4"].group_id, by_member["p1"].group_id)
        # Missing time: p5 (cos=0.96 >= 0.93) merges with p1 or p4, p6 (cos=0.91 < 0.93) stays separate from p1
        self.assertNotEqual(by_member["p6"].group_id, by_member["p1"].group_id)

    def test_normalization_and_exclude_penalties(self) -> None:
        narrow = [0.18, 0.22, 0.27, 0.32]
        normed = minmax_normalize(narrow)
        self.assertAlmostEqual(normed[0], 0.0, places=5)
        self.assertAlmostEqual(normed[-1], 1.0, places=5)
        self.assertGreater(normed[2], normed[1])

        # Constant sequence must not divide by zero
        self.assertEqual(minmax_normalize([0.25, 0.25, 0.25]), [0.5, 0.5, 0.5])

        # Exclude penalties zero out <= median weak signals while keeping strong matches near 1.0
        raw_excl = [0.10, 0.12, 0.14, 0.16, 0.35, 0.42]
        penalties = compute_exclude_penalties(raw_excl)
        self.assertEqual(penalties[0], 0.0)
        self.assertEqual(penalties[1], 0.0)
        self.assertEqual(penalties[2], 0.0)
        self.assertGreater(penalties[-1], 0.85)
        self.assertEqual(compute_exclude_penalties([0.2, 0.2, 0.2]), [0.0, 0.0, 0.0])
        # Non-matching batch (all below min_raw_sim) should not falsely trigger hard exclusion
        self.assertEqual(compute_exclude_penalties([0.02, 0.04, 0.05, 0.08, 0.11, 0.13]), [0.0] * 6)

    def _build_synthetic_photos(self, count: int = 24):
        photos_map = {}
        burst_groups = []
        # Create 16 unique groups (0..15) + 8 burst duplicates
        group_seq = list(range(min(count, 16))) + [0, 0, 0, 3, 3, 3, 4, 4][: max(0, count - 16)]
        cat_by_group = [
            "landscape", "portrait", "landscape", "portrait", "street", "food",
            "landscape", "street", "landscape", "food", "portrait", "street",
            "landscape", "food", "other", "street",
        ]
        vecs = {}
        group_members: dict[int, list[str]] = {}
        for idx, g in enumerate(group_seq, start=1):
            pid = f"p_{idx:02d}"
            group_members.setdefault(g, []).append(pid)
            v = np.zeros(16, dtype=np.float32)
            v[g % 16] = 1.0
            vecs[pid] = v
            bad = g == 14
            sunset = g in (8, 12)
            photos_map[pid] = {
                "id": pid,
                "filename": f"{pid}.jpg",
                "thumbUrl": f"/thumb/{pid}.jpg",
                "fullUrl": f"/full/{pid}.jpg",
                "width": 800,
                "height": 600,
                "takenAt": f"2026-10-03T{9 + (g % 10):02d}:00:{idx:02d}",
                "burstGroupId": f"g_{g + 1:02d}",
                "burstSize": 1,
                "sharpness": 0.08 if bad else 0.90,
                "category": cat_by_group[g % 16],
                "categorySource": "embedding",
                "themeScore": 0.85 - (g % 5) * 0.08,
                "excludePenalty": 0.95 if sunset else 0.0,
                "qualityScore": 0.10 if bad else 0.82 - (g % 4) * 0.05,
                "scoreProbs": [0.8, 0.15, 0.05, 0.0, 0.0] if bad else [0.02, 0.05, 0.13, 0.45, 0.35],
                "redundancyPenalty": 0.0,
                "finalScore": 0.0,
            }
        for g, mids in group_members.items():
            for mid in mids:
                photos_map[mid]["burstSize"] = len(mids)
            burst_groups.append(
                BurstGroupResult(
                    group_id=f"g_{g + 1:02d}",
                    representative_id=mids[0],
                    member_ids=mids,
                    max_similarity=0.97 if len(mids) > 1 else 0.0,
                )
            )
        sim_matrix = {
            pi: {pj: round(float(np.dot(vecs[pi], vecs[pj])), 4) for pj in vecs}
            for pi in vecs
        }
        return photos_map, burst_groups, sim_matrix

    def test_constrained_selection_and_warnings(self) -> None:
        photos_map, burst_groups, sim_matrix = self._build_synthetic_photos(24)

        # Case 1: 24 photos -> 9 slots, 2 portraits, no duplicate burst groups, no blurry/excluded
        target, rec, warnings, slots = select_and_arrange(
            photos_map=photos_map,
            burst_groups=burst_groups,
            sim_matrix=sim_matrix,
            requested_target=9,
            portrait_quota=2,
            locked_slots=[],
        )
        self.assertEqual(target, 9)
        self.assertEqual(rec, 9)
        self.assertEqual(len(slots), 9)
        self.assertEqual(warnings, [])
        chosen_ids = [s["photoId"] for s in slots]
        chosen_groups = [photos_map[pid]["burstGroupId"] for pid in chosen_ids]
        self.assertEqual(len(set(chosen_groups)), 9)
        portrait_count = sum(1 for pid in chosen_ids if photos_map[pid]["category"] == "portrait")
        self.assertEqual(portrait_count, 2)
        for pid in chosen_ids:
            self.assertGreaterEqual(photos_map[pid]["sharpness"], 0.20)
            self.assertLess(photos_map[pid]["excludePenalty"], 0.85)
        self.assertTrue(slots[4]["isCenter"])

        # Case 2: Only 6 independent scenes -> INSUFFICIENT_SCENES + recommend 6
        small_photos, small_groups, small_sim = self._build_synthetic_photos(6)
        target, rec, warnings, slots = select_and_arrange(
            photos_map=small_photos,
            burst_groups=small_groups,
            sim_matrix=small_sim,
            requested_target=9,
            portrait_quota=2,
            locked_slots=[],
        )
        self.assertEqual(rec, 6)
        self.assertEqual(len(slots), 6)
        codes = [w["code"] for w in warnings]
        self.assertIn("INSUFFICIENT_SCENES", codes)

        # Case 3: Locking 3 portraits when quota=2 -> LOCKED_EXCEEDS_QUOTA
        locked = [
            {"slotIndex": 0, "photoId": "p_02"},
            {"slotIndex": 1, "photoId": "p_04"},
            {"slotIndex": 4, "photoId": "p_11"},
        ]
        _, _, warnings, slots = select_and_arrange(
            photos_map=photos_map,
            burst_groups=burst_groups,
            sim_matrix=sim_matrix,
            requested_target=9,
            portrait_quota=2,
            locked_slots=locked,
        )
        self.assertIn("LOCKED_EXCEEDS_QUOTA", [w["code"] for w in warnings])
        self.assertEqual(slots[0]["photoId"], "p_02")
        self.assertTrue(slots[0]["locked"])
        self.assertEqual(slots[4]["photoId"], "p_11")
        self.assertTrue(slots[4]["locked"])

    def test_2opt_layout_reduces_adjacent_similarity_and_preserves_locked(self) -> None:
        # Construct 4 photos: A1 & A2 highly similar landscapes, B1 & B2 highly similar streets.
        # In chronological order [A1, A2, B1, B2] on 2x2 grid, top row (A1-A2) and bottom row (B1-B2)
        # are adjacent high-similarity pairs. 2-opt should swap to place them diagonally!
        ids = ["a1", "a2", "b1", "b2"]
        photos_map = {
            "a1": {"id": "a1", "category": "landscape", "takenAt": "2026-10-03T09:00:00", "themeScore": 0.9, "qualityScore": 0.9, "sharpness": 0.9},
            "a2": {"id": "a2", "category": "landscape", "takenAt": "2026-10-03T09:01:00", "themeScore": 0.8, "qualityScore": 0.8, "sharpness": 0.9},
            "b1": {"id": "b1", "category": "street", "takenAt": "2026-10-03T09:02:00", "themeScore": 0.8, "qualityScore": 0.8, "sharpness": 0.9},
            "b2": {"id": "b2", "category": "street", "takenAt": "2026-10-03T09:03:00", "themeScore": 0.8, "qualityScore": 0.8, "sharpness": 0.9},
        }
        sim_matrix = {
            "a1": {"a1": 1.0, "a2": 0.85, "b1": 0.1, "b2": 0.1},
            "a2": {"a1": 0.85, "a2": 1.0, "b1": 0.1, "b2": 0.1},
            "b1": {"a1": 0.1, "a2": 0.1, "b1": 1.0, "b2": 0.85},
            "b2": {"a1": 0.1, "a2": 0.1, "b1": 0.85, "b2": 1.0},
        }
        slots = arrange_slots_2opt(ids, {0: "a1"}, photos_map, sim_matrix)
        self.assertEqual(slots[0]["photoId"], "a1")
        self.assertTrue(slots[0]["locked"])
        # Diagonal opposite of slot 0 in 2x2 is slot 3 -> a2 should move to slot 3!
        self.assertEqual(slots[3]["photoId"], "a2")

    def test_slot_candidates_and_manual_category_override(self) -> None:
        photos_map, burst_groups, sim_matrix = self._build_synthetic_photos(24)
        _, _, _, slots = select_and_arrange(
            photos_map=photos_map,
            burst_groups=burst_groups,
            sim_matrix=sim_matrix,
            requested_target=9,
            portrait_quota=2,
            locked_slots=[],
        )
        with tempfile.TemporaryDirectory() as tmp:
            session = SessionData(
                session_id="test",
                album_name="test",
                temp_dir=Path(tmp),
                photos={},
                photo_order=[],
                last_curate={
                    "photos": photos_map,
                    "similarityMatrix": sim_matrix,
                    "burstGroups": [],
                    "theme": "海边周末",
                },
            )
            # Pick a non-street slot and ask for street replacements
            target_idx = next(i for i, s in enumerate(slots) if photos_map[s["photoId"]]["category"] != "street")
            other_groups = {
                photos_map[s["photoId"]]["burstGroupId"]
                for i, s in enumerate(slots)
                if i != target_idx
            }
            res = get_slot_candidates(
                session,
                {
                    "sessionId": "test",
                    "slotIndex": target_idx,
                    "currentSlots": slots,
                    "filterCategory": "street",
                },
            )
            self.assertLessEqual(len(res["candidates"]), 3)
            for cand in res["candidates"]:
                self.assertEqual(cand["category"], "street")
                self.assertNotIn(cand["burstGroupId"], other_groups)

            # Manual category override should immediately reflect in candidates filtering
            unused_id = next(
                pid for pid in photos_map
                if photos_map[pid]["burstGroupId"] not in other_groups
                and pid != slots[target_idx]["photoId"]
                and photos_map[pid]["sharpness"] >= 0.2
                and photos_map[pid]["excludePenalty"] < 0.85
            )
            res2 = get_slot_candidates(
                session,
                {
                    "sessionId": "test",
                    "slotIndex": target_idx,
                    "currentSlots": slots,
                    "filterCategory": "food",
                    "categoryOverrides": {unused_id: "food"},
                },
            )
            self.assertEqual(photos_map[unused_id]["category"], "food")
            self.assertEqual(photos_map[unused_id]["categorySource"], "manual")
            self.assertTrue(any(c["id"] == unused_id for c in res2["candidates"]))

    def test_caption_prompt_anti_repeat_and_perspective_hint(self) -> None:
        prompt = build_caption_prompt(
            theme="海边周末",
            style="travel",
            location="青岛 · 小麦岛",
            avoid_text="一路走，一路拍。",
            attempt=1,
        )
        self.assertIn("不要重复或照搬", prompt)
        self.assertIn("一路走，一路拍。", prompt)
        self.assertIn("视角提示", prompt)
        self.assertIn("青岛 · 小麦岛", prompt)
        self.assertIn("严禁编造", prompt)


if __name__ == "__main__":
    unittest.main()
