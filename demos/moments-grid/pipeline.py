"""Core curation pipeline: burst clustering, two-stage funnel, constrained selection, exact layout, captions."""

from __future__ import annotations

import math
import re
import statistics
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from typing import Any, Callable, Sequence

import numpy as np

from cache_store import CacheStore, SessionData, StoredPhoto
from media import BLUR_THRESHOLD, build_contact_sheet
from wepm_backend import JobCancelled, WePMBackend

AMBIGUOUS_MARGIN = 0.03
BURST_TIME_WINDOW_SECONDS = 120.0
BURST_COS_WITH_TIME = 0.90
BURST_MAD_WITH_TIME = 0.14
BURST_COS_NO_TIME = 0.93
BURST_MAD_NO_TIME = 0.12
EXCLUDE_HARD_THRESHOLD = 0.85
VALID_GRID_SIZES: tuple[int, ...] = (9, 6, 4, 3, 1)
CANDIDATE_SCORE_WINDOW = 24

CATEGORY_ANCHORS: dict[str, str] = {
    "portrait": "以人物为主体的人像照片、合照或自拍",
    "landscape": "自然风景、海边、山景、天空或日出日落风景照",
    "street": "城市街景、建筑、街道、咖啡馆外景或人文街头",
    "food": "美食、餐桌菜品、饮品或甜品特写",
    "other": "杂物、票据、截图、模糊画面或无关日常物品",
}

CATEGORY_CHOICE_CRITERIA: dict[str, str] = {
    "portrait": "以人物为主体的人像照片、合照或自拍",
    "landscape": "以自然风景、海景、山景、天空或日落为主的风景照",
    "street": "以城市街景、建筑、道路、咖啡馆外景或人文街头为主的照片",
    "food": "以美食、餐桌菜品、饮品或甜品特写为主的照片",
    "other": "杂物、票据、截图、严重模糊画面或不属于以上类别的照片",
}

SCORE_CRITERIA: list[str] = [
    "明显无关、严重模糊或明显废片",
    "关联较弱、主体受遮挡或构图杂乱",
    "主题相关且画面基本清楚",
    "主体清晰、构图完整且适合分享",
    "非常贴合主题、画面出彩且极具朋友圈表现力",
]

STYLE_INSTRUCTIONS: dict[str, tuple[str, str]] = {
    "casual": ("松弛日常", "语气自然松弛、像和朋友聊天，带一点生活气息，不端着。"),
    "minimal": ("极简金句", "极其简短克制，1 句短金句，留白感强，不超过 20 字。"),
    "travel": ("旅行记录", "温暖的旅行随笔口吻，串联整组照片的旅途节奏与画面氛围。"),
    "witty": ("幽默俏皮", "轻松俏皮、带一点小幽默或反差感，自然不尴尬。"),
}

PERSPECTIVE_HINTS: tuple[str, ...] = (
    "侧重光影与画面氛围",
    "侧重轻松愉悦的心情",
    "侧重细节与瞬间质感",
    "侧重节奏与留白感",
)

ProgressCallback = Callable[[dict[str, Any]], None]


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelled("job cancelled")


def _parse_iso_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def split_exclude_terms(exclude: str | None) -> list[str]:
    if not exclude:
        return []
    return [term.strip() for term in re.split(r"[，、,\s]+", exclude) if term.strip()]


def minmax_normalize(values: Sequence[float], *, default: float = 0.5) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if span <= 1e-6:
        return [default for _ in values]
    return [float((v - lo) / span) for v in values]


def compute_exclude_penalties(
    raw_max_sims: Sequence[float],
    *,
    min_raw_sim: float = 0.20,
    min_outlier_gap: float = 0.04,
) -> list[float]:
    """Batch min-max normalize exclude similarities, suppressing weak/non-matching signals."""
    if not raw_max_sims:
        return []
    lo = min(raw_max_sims)
    hi = max(raw_max_sims)
    if hi - lo <= 1e-6 or hi < min_raw_sim:
        return [0.0 for _ in raw_max_sims]
    raw_median = statistics.median(raw_max_sims)
    if (hi - raw_median) < min_outlier_gap:
        return [0.0 for _ in raw_max_sims]
    normed = [(v - lo) / (hi - lo) for v in raw_max_sims]
    med_norm = statistics.median(normed)
    return [
        0.0 if (raw < min_raw_sim or n_val <= med_norm) else float(n_val)
        for raw, n_val in zip(raw_max_sims, normed, strict=True)
    ]


@dataclass
class BurstCandidate:
    id: str
    filename: str
    taken_at: str | None
    sharpness: float
    theme_score: float
    embedding: np.ndarray
    gray64: np.ndarray


@dataclass
class BurstGroupResult:
    group_id: str
    representative_id: str
    member_ids: list[str]
    max_similarity: float


def cluster_bursts(items: Sequence[BurstCandidate]) -> list[BurstGroupResult]:
    """Group near-duplicate bursts by comparing against each cluster's fixed anchor (no chain drift)."""
    ordered = sorted(
        items,
        key=lambda x: (x.taken_at is None, x.taken_at or "", x.filename, x.id),
    )
    parsed_times = {x.id: _parse_iso_time(x.taken_at) for x in ordered}

    # Each cluster tracks its fixed anchor candidate (first clear photo, never drifting).
    clusters: list[dict[str, Any]] = []
    for cand in ordered:
        t_cur = parsed_times[cand.id]
        best_cluster = None
        best_sim = -1.0

        for cluster in clusters:
            anchor: BurstCandidate = cluster["anchor"]
            t_anc = parsed_times[anchor.id]
            cos_sim = float(np.dot(cand.embedding, anchor.embedding))
            mad = float(np.mean(np.abs(cand.gray64 - anchor.gray64)))

            if t_cur is not None and t_anc is not None:
                dt = abs((t_cur - t_anc).total_seconds())
                matched = (
                    dt <= BURST_TIME_WINDOW_SECONDS
                    and cos_sim >= BURST_COS_WITH_TIME
                    and mad <= BURST_MAD_WITH_TIME
                )
            else:
                matched = cos_sim >= BURST_COS_NO_TIME and mad <= BURST_MAD_NO_TIME

            if matched and cos_sim > best_sim:
                best_sim = cos_sim
                best_cluster = cluster

        if best_cluster is None:
            clusters.append({"anchor": cand, "members": [cand]})
        else:
            best_cluster["members"].append(cand)
            # Upgrade anchor once if the initial photo was blurry and a clear one arrives.
            if (
                best_cluster["anchor"].sharpness < BLUR_THRESHOLD
                and cand.sharpness >= BLUR_THRESHOLD
            ):
                best_cluster["anchor"] = cand

    results: list[BurstGroupResult] = []
    for idx, cluster in enumerate(clusters, start=1):
        members: list[BurstCandidate] = cluster["members"]
        # Deterministic tie-break by (composite desc, sharpness desc, id asc)
        rep = sorted(
            members,
            key=lambda m: (-(0.6 * m.sharpness + 0.4 * m.theme_score), -m.sharpness, m.id),
        )[0]

        max_sim = 0.0
        if len(members) > 1:
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    sim = float(np.dot(members[i].embedding, members[j].embedding))
                    if sim > max_sim:
                        max_sim = sim

        results.append(
            BurstGroupResult(
                group_id=f"g_{idx:02d}",
                representative_id=rep.id,
                member_ids=[m.id for m in members],
                max_similarity=round(max(0.0, min(1.0, max_sim)), 4),
            )
        )
    return results


def compute_final_score(
    theme_score: float,
    quality_score: float,
    redundancy: float,
    exclude_penalty: float,
) -> float:
    return (
        0.45 * theme_score
        + 0.55 * quality_score
        - 0.35 * redundancy
        - 0.25 * exclude_penalty
    )


def _grid_edges(count: int) -> list[tuple[int, int]]:
    if count <= 1:
        return []
    if count == 4:
        cols = 2
    elif count in (2, 3):
        cols = count
    else:
        cols = 3
    edges: list[tuple[int, int]] = []
    for idx in range(count):
        c = idx % cols
        if c + 1 < cols and idx + 1 < count:
            edges.append((idx, idx + 1))
        if idx + cols < count:
            edges.append((idx, idx + cols))
    return edges


@lru_cache(maxsize=8)
def _free_orders(size: int) -> np.ndarray:
    """One row per free slot. Columns prefer less displacement, then earlier photos."""
    # Prefix each possible first rank to the smaller permutations, shifting
    # ranks at or above it by one. This produces lexicographic order in blocks.
    orders = np.zeros((1, 1), dtype=np.int8)
    for n in range(2, size + 1):
        first = np.arange(n, dtype=np.int8)[:, None, None]
        block = np.empty((n, len(orders), n), dtype=np.int8)
        block[:, :, :1] = first
        block[:, :, 1:] = orders + (orders >= first)
        orders = block.reshape(-1, n)
    displacement = np.abs(orders - np.arange(size, dtype=np.int8)).sum(axis=1)
    return orders[displacement.argsort(kind="stable")].T.copy()


def _neighbor_cost(
    a: str,
    b: str,
    photos_map: dict[str, dict[str, Any]],
    sim_matrix: dict[str, dict[str, float]],
) -> float:
    same_category = photos_map[a]["category"] == photos_map[b]["category"]
    return sim_matrix.get(a, {}).get(b, 0.0) + (0.15 if same_category else 0.0)


def arrange_slots_2opt(
    chosen_ids: Sequence[str],
    locked_map: dict[int, str],
    photos_map: dict[str, dict[str, Any]],
    sim_matrix: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    """Minimize grid edge cost for a fixed selection. Keep the original public name."""
    count = len(chosen_ids)
    if count > max(VALID_GRID_SIZES):
        raise ValueError("最多支持 9 格")
    remaining = list(chosen_ids)
    fixed: dict[int, str] = {}
    for index, pid in locked_map.items():
        if 0 <= index < count and pid in remaining:
            fixed[index] = pid
            remaining.remove(pid)

    if count == 9 and 4 not in fixed:
        fixed[4] = min(
            remaining,
            key=lambda pid: (
                -(0.5 * photos_map[pid]["themeScore"] + 0.5 * photos_map[pid]["qualityScore"]),
                -photos_map[pid]["sharpness"],
                pid,
            ),
        )
        remaining.remove(fixed[4])

    remaining.sort(
        key=lambda pid: (
            photos_map[pid].get("takenAt") is None,
            photos_map[pid].get("takenAt") or "",
            pid,
        )
    )
    free = [i for i in range(count) if i not in fixed]
    if len(free) >= 2:
        # The center is fixed on 3x3, so at most 8! assignments, independent of album size.
        orders = _free_orders(len(free))
        ids = remaining + list(fixed.values())
        # Flat pair indices fit in int8 even on a 3x3 grid (9 * 9 - 1).
        costs = np.array([_neighbor_cost(a, b, photos_map, sim_matrix) for a in ids for b in ids])
        at: dict[int, int | np.ndarray] = dict(zip(free, orders, strict=True))
        at.update({slot: i for i, slot in enumerate(fixed, start=len(free))})
        energy = np.zeros(orders.shape[1])
        for u, v in _grid_edges(count):
            energy += costs[at[u] * count + at[v]]
        # The pipeline stores similarities to four decimals. Ignore only summation noise.
        best = np.round(energy, 12).argmin()
        remaining = [remaining[i] for i in orders[:, best]]

    final = dict(fixed)
    final.update(zip(free, remaining, strict=True))
    return [
        {
            "slotIndex": i,
            "photoId": final[i],
            "locked": locked_map.get(i) == final[i],
            "isCenter": (count == 9 and i == 4),
        }
        for i in range(count)
    ]


def _fit_grid(
    photos_map: dict[str, dict[str, Any]],
    locked_slots: Sequence[dict[str, Any]],
    target: int,
    groups: dict[str, list[str]],
) -> tuple[int, dict[int, str], dict[str, list[str]]]:
    """Try each size with only the locks that still fit. Explicit locks take precedence."""
    for count in VALID_GRID_SIZES:
        if count > target:
            continue
        locks: dict[int, str] = {}
        for entry in locked_slots or ():
            try:
                idx = int(entry.get("slotIndex", -1))
            except (TypeError, ValueError):
                continue
            pid = str(entry.get("photoId", ""))
            if not 0 <= idx < count or idx in locks:
                continue
            if pid in photos_map and pid not in locks.values():
                locks[idx] = pid
        used = {photos_map[pid]["burstGroupId"] for pid in locks.values()}
        available = {gid: members for gid, members in groups.items() if gid not in used}
        if count <= len(locks) + len(available):
            return count, locks, available
    return 1, {}, {}  # No eligible photo or in-range lock: use the single-photo fallback.


def _selection_pool(
    photos_map: dict[str, dict[str, Any]],
    available: dict[str, list[str]],
    representatives: dict[str, str],
    free: int,
    portraits: int,
) -> list[str]:
    """Keep one representative per unlocked group. Use alternates only to restore feasibility."""

    def portrait(pid: str) -> bool:
        return photos_map[pid]["category"] == "portrait"

    def rank(pid: str) -> tuple[float, float, str]:
        p = photos_map[pid]
        return -(0.6 * p["sharpness"] + 0.4 * p["themeScore"]), -p["sharpness"], pid

    # Clamp the request before expanding the pool. An impossible quota alone
    # must not promote unrelated burst members over valid representatives.
    kinds = [{portrait(p) for p in ids} for ids in available.values()]
    minimum = free - sum(False in options for options in kinds)
    maximum = sum(True in options for options in kinds)
    portraits = min(maximum, max(minimum, portraits))
    needs = {True: portraits, False: free - portraits}
    pool = {
        gid: representatives[gid]
        for gid, ids in available.items()
        if representatives[gid] in ids
    }
    if all(sum(portrait(p) == kind for p in pool.values()) >= n for kind, n in needs.items()):
        return sorted(pool.values())

    # Recover groups whose representative was filtered out.
    for gid, ids in available.items():
        if gid not in pool:
            pool[gid] = min(ids, key=rank)

    # There are enough groups for all free slots, so only one kind can be short.
    # Each mixed group can independently supply exactly one missing photo.
    for kind, n in needs.items():
        missing = n - sum(portrait(p) == kind for p in pool.values())
        if missing <= 0:
            continue
        alternatives = []
        for gid, pid in pool.items():
            if portrait(pid) != kind:
                matches = [p for p in available[gid] if portrait(p) == kind]
                if matches:
                    alternatives.append(min(matches, key=rank))
        for pid in sorted(alternatives, key=rank)[:missing]:
            pool[photos_map[pid]["burstGroupId"]] = pid
    return sorted(pool.values())


def select_and_arrange(
    *,
    photos_map: dict[str, dict[str, Any]],
    burst_groups: Sequence[BurstGroupResult],
    sim_matrix: dict[str, dict[str, float]],
    requested_target: int | None,
    portrait_quota: int,
    locked_slots: Sequence[dict[str, Any]],
) -> tuple[int, int, list[dict[str, Any]], list[dict[str, Any]]]:
    """Constrained selection, a bounded one-photo refinement, then exact layout."""
    representatives = {g.group_id: g.representative_id for g in burst_groups}
    groups = {}
    for group in burst_groups:
        eligible = [
            pid for pid in group.member_ids
            if pid in photos_map
            and photos_map[pid]["sharpness"] >= BLUR_THRESHOLD
            and photos_map[pid]["excludePenalty"] < EXCLUDE_HARD_THRESHOLD
        ]
        if eligible:
            groups[group.group_id] = eligible

    target = int(requested_target or max(VALID_GRID_SIZES))
    target_count = min(VALID_GRID_SIZES, key=lambda n: abs(n - target))
    recommended_count, locked_map, available = _fit_grid(
        photos_map, locked_slots, target_count, groups
    )
    if not requested_target:
        target_count = recommended_count

    def portrait(pid: str) -> bool:
        return photos_map[pid]["category"] == "portrait"

    def score(pid: str, selected: Sequence[str]) -> tuple[float, float]:
        p = photos_map[pid]
        row = sim_matrix.get(pid, {})
        red = max(0.0, max((row.get(s, 0.0) for s in selected if s != pid), default=0.0))
        value = compute_final_score(p["themeScore"], p["qualityScore"], red, p["excludePenalty"])
        return value, red

    chosen = list(locked_map.values())
    locked_portraits = sum(map(portrait, chosen))
    desired_quota = max(0, int(portrait_quota))
    free = recommended_count - len(chosen)
    needed = min(free, max(0, desired_quota - locked_portraits))
    pool_ids = _selection_pool(photos_map, available, representatives, free, needed)
    if not pool_ids and not chosen:
        # Retain the single-photo fallback only when no eligible group or lock is available.
        fallback = [pid for pid in representatives.values() if pid in photos_map] or list(photos_map)
        pick = min(
            fallback, key=lambda pid: (-score(pid, [])[0], -photos_map[pid]["sharpness"], pid)
        )
        pool_ids = [pick]

    while len(chosen) < recommended_count:
        need_portrait = sum(map(portrait, chosen)) < desired_quota
        pick = min(
            (pid for pid in pool_ids if pid not in chosen),
            key=lambda pid: (
                portrait(pid) != need_portrait,
                -score(pid, chosen)[0],
                -photos_map[pid]["sharpness"],
                pid,
            ),
        )
        chosen.append(pick)

    warnings: list[dict[str, Any]] = []
    if recommended_count < target_count:
        scenes = len(available) + len({photos_map[pid]["burstGroupId"] for pid in locked_map.values()})
        warnings.append(
            {
                "code": "INSUFFICIENT_SCENES",
                "message": f"当前仅检测到 {scenes} 组可用独立场景",
                "suggestedAction": {
                    "label": f"切换为 {recommended_count} 宫格",
                    "targetCount": recommended_count,
                },
            }
        )

    actual_portraits = sum(map(portrait, chosen))
    if locked_portraits > desired_quota:
        warnings.append(
            {
                "code": "LOCKED_EXCEEDS_QUOTA",
                "message": f"已锁定 {locked_portraits} 张人像，超出当前设定 ({desired_quota})",
                "suggestedAction": {
                    "label": f"调整为 {actual_portraits} 张",
                    "portraitQuota": actual_portraits,
                },
            }
        )
    elif actual_portraits != desired_quota:
        warnings.append(
            {
                "code": (
                    "INSUFFICIENT_PORTRAITS" if actual_portraits < desired_quota
                    else "INSUFFICIENT_NON_PORTRAITS"
                ),
                "message": f"人像配额 {desired_quota} 张，当前可排 {actual_portraits} 张",
                "suggestedAction": {
                    "label": f"调整为 {actual_portraits} 张",
                    "portraitQuota": actual_portraits,
                },
            }
        )

    slots = arrange_slots_2opt(chosen, locked_map, photos_map, sim_matrix)

    # Adding a similar photo can lower *other* photos' final scores too. Re-score
    # the whole set for each legal single replacement, never all album subsets.
    def total(values: list[float]) -> float:
        return round(math.fsum(values), 12)

    def displayed_total(ids: list[str]) -> float:
        return math.fsum(round(score(pid, ids)[0], 4) for pid in ids)

    best, best_score = chosen, total([score(pid, chosen)[0] for pid in chosen])
    replaceable: dict[bool, list[int]] = {False: [], True: []}
    # For one photo the greedy choice already maximizes the final score.
    if len(chosen) > 1:
        for i in range(len(locked_map), len(chosen)):
            replaceable[portrait(chosen[i])].append(i)

    # Removing a photo leaves the same set for every possible replacement.
    # Cache its internal redundancies, then compare only the incoming photo.
    kept: dict[int, tuple[list[str], dict[str, float]]] = {}
    for candidate in pool_ids:
        indices = replaceable[portrait(candidate)]
        if candidate in chosen or not indices:
            continue
        for i in indices:
            if i not in kept:
                rest = chosen[:i] + chosen[i + 1:]
                kept[i] = rest, {pid: score(pid, rest)[1] for pid in rest}
            rest, internal = kept[i]
            values = [score(candidate, rest)[0]]
            for pid, red in internal.items():
                p = photos_map[pid]
                added = sim_matrix.get(pid, {}).get(candidate, 0.0)
                values.append(compute_final_score(
                    p["themeScore"], p["qualityScore"], max(red, added), p["excludePenalty"]
                ))
            value = total(values)
            if value > best_score:
                best = chosen.copy()
                best[i] = candidate
                best_score = value

    if best != chosen and displayed_total(best) >= displayed_total(chosen):

        def energy(layout: list[dict[str, Any]]) -> float:
            ids = [s["photoId"] for s in layout]
            return math.fsum(
                _neighbor_cost(ids[u], ids[v], photos_map, sim_matrix)
                for u, v in _grid_edges(len(ids))
            )

        # Only lay out the best proposal, and keep it only if adjacency doesn't get worse.
        alternative = arrange_slots_2opt(best, locked_map, photos_map, sim_matrix)
        if round(energy(alternative), 12) <= round(energy(slots), 12):
            slots = alternative

    selected = [s["photoId"] for s in slots]
    for pid, p in photos_map.items():
        fscore, red = score(pid, selected)
        p["redundancyPenalty"] = round(red, 4)
        p["finalScore"] = round(fscore, 4)

    return target_count, recommended_count, warnings, slots


def build_caption_prompt(
    *,
    theme: str,
    style: str,
    location: str | None = None,
    avoid_text: str | None = None,
    attempt: int = 0,
) -> str:
    """Build deterministic contact-sheet caption prompt with anti-repeat guidance."""
    style_name, style_rule = STYLE_INSTRUCTIONS.get(style, STYLE_INSTRUCTIONS["casual"])
    loc = (location or "").strip()
    lines = [
        "请根据这张朋友圈九宫格联系表，写一段适合微信朋友圈发布的中文短配文。",
        f"主题：{theme or '日常分享'}",
        f"地点：{loc if loc else '未提供'}",
        f"文风：{style_name}（{style_rule}）",
        "要求：",
        "1. 输出 1 到 2 句自然简短的中文配文（不超过 50 字），直接输出正文，不要标题、不要编号、不要引号或解释。",
        "2. 只描述画面中真实可见的元素以及用户明确给出的主题和地点，严禁编造未提供的地名、具体日期或同行人物。",
    ]
    if avoid_text and avoid_text.strip():
        hint = PERSPECTIVE_HINTS[attempt % len(PERSPECTIVE_HINTS)]
        lines.append(
            f"3. 请换一种完全不同的句式和切入点，不要重复或照搬这句：「{avoid_text.strip()}」。"
        )
        lines.append(f"4. 本次视角提示：{hint}。")
    return "\n".join(lines)


def _get_or_embed_text(
    backend: WePMBackend,
    cache: CacheStore,
    text: str,
    *,
    cancel_event: threading.Event | None = None,
) -> tuple[np.ndarray, float]:
    cached = cache.get_text_embedding(backend.fingerprint, text)
    if cached is not None:
        return cached, 0.0
    vec, secs = backend.embed_text(text, dim=1024, cancel_event=cancel_event)
    cache.set_text_embedding(backend.fingerprint, text, vec)
    return vec, secs


def curate_session(
    backend: WePMBackend,
    cache: CacheStore,
    session: SessionData,
    request: dict[str, Any],
    *,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Execute full WePM Embed -> Decide -> Layout -> Generate pipeline."""
    _check_cancel(cancel_event)
    requested_ids = request.get("photoIds") or list(session.photo_order)
    selected_stored: list[StoredPhoto] = [
        session.photos[pid] for pid in requested_ids if pid in session.photos
    ]
    if not selected_stored:
        raise ValueError("未找到可用的待选照片")

    theme = str(request.get("theme") or "旅行与日常").strip()
    exclude_str = str(request.get("exclude") or "").strip()
    target_req = request.get("targetCount")
    portrait_quota = int(request.get("portraitQuota", 0) or 0)
    locked_slots = request.get("lockedSlots") or []
    style = str(request.get("style") or "casual")
    if style not in STYLE_INSTRUCTIONS:
        style = "casual"
    location = str(request.get("location") or "").strip()

    # Merge any manual category overrides from request into session state.
    req_overrides = request.get("categoryOverrides") or {}
    if isinstance(req_overrides, dict):
        for pid, cat in req_overrides.items():
            if pid in session.photos and cat in CATEGORY_ANCHORS:
                session.manual_categories[pid] = cat

    def emit(payload: dict[str, Any]) -> None:
        if on_progress is not None:
            on_progress(payload)

    # ---------------- Stage 1: Embed + Burst Clustering ----------------
    embed_start = time.monotonic()
    total_photos = len(selected_stored)
    emit(
        {
            "stage": "embed",
            "step": 1,
            "totalSteps": 3,
            "current": 0,
            "total": total_photos,
            "message": f"正在编码照片向量 (0/{total_photos})",
        }
    )

    anchor_vecs: dict[str, np.ndarray] = {}
    for cat, anchor_text in CATEGORY_ANCHORS.items():
        _check_cancel(cancel_event)
        vec, _ = _get_or_embed_text(backend, cache, anchor_text, cancel_event=cancel_event)
        anchor_vecs[cat] = vec

    theme_vec, _ = _get_or_embed_text(backend, cache, theme, cancel_event=cancel_event)
    exclude_terms = split_exclude_terms(exclude_str)
    exclude_vecs = [
        _get_or_embed_text(backend, cache, term, cancel_event=cancel_event)[0]
        for term in exclude_terms
    ]

    embeddings: dict[str, np.ndarray] = {}
    image_cache_records: dict[str, dict[str, Any]] = {}
    zero_shot_info: dict[str, tuple[str, float]] = {}  # id -> (top1_cat, margin)

    for idx, photo in enumerate(selected_stored, start=1):
        _check_cancel(cancel_event)
        cached_img = cache.get_image_cache(backend.fingerprint, photo.sha256)
        if cached_img and "embedding_1024" in cached_img:
            emb = np.asarray(cached_img["embedding_1024"], dtype=np.float32)
            rec = dict(cached_img)
        else:
            emb, _ = backend.embed_image(
                photo.read_full_bytes(), dim=1024, cancel_event=cancel_event
            )
            rec = {
                "embedding_1024": [float(x) for x in emb.tolist()],
                "sharpness": float(photo.sharpness),
            }

        cat_sims = sorted(
            ((cat, float(np.dot(emb, a_vec))) for cat, a_vec in anchor_vecs.items()),
            key=lambda kv: -kv[1],
        )
        top1_cat, top1_sim = cat_sims[0]
        top2_sim = cat_sims[1][1] if len(cat_sims) > 1 else -1.0
        margin = top1_sim - top2_sim
        zero_shot_info[photo.id] = (top1_cat, margin)

        if rec.get("category_zero_shot") != top1_cat:
            rec["category_zero_shot"] = top1_cat
            cache.set_image_cache(backend.fingerprint, photo.sha256, rec)
        elif cached_img is None:
            cache.set_image_cache(backend.fingerprint, photo.sha256, rec)

        embeddings[photo.id] = emb
        image_cache_records[photo.id] = rec
        emit(
            {
                "stage": "embed",
                "step": 1,
                "totalSteps": 3,
                "current": idx,
                "total": total_photos,
                "message": f"正在编码照片向量 ({idx}/{total_photos})",
            }
        )

    raw_theme_sims = [float(np.dot(embeddings[p.id], theme_vec)) for p in selected_stored]
    norm_theme_scores = minmax_normalize(raw_theme_sims, default=0.5)
    theme_score_map = {
        p.id: round(score, 4)
        for p, score in zip(selected_stored, norm_theme_scores, strict=True)
    }

    if exclude_vecs:
        raw_excl = [
            max(float(np.dot(embeddings[p.id], e_vec)) for e_vec in exclude_vecs)
            for p in selected_stored
        ]
        excl_penalties = compute_exclude_penalties(raw_excl)
    else:
        excl_penalties = [0.0 for _ in selected_stored]
    exclude_map = {
        p.id: round(pen, 4)
        for p, pen in zip(selected_stored, excl_penalties, strict=True)
    }

    burst_inputs = [
        BurstCandidate(
            id=p.id,
            filename=p.filename,
            taken_at=p.taken_at,
            sharpness=p.sharpness,
            theme_score=theme_score_map[p.id],
            embedding=embeddings[p.id],
            gray64=p.gray64,
        )
        for p in selected_stored
    ]
    burst_groups = cluster_bursts(burst_inputs)
    group_by_photo: dict[str, BurstGroupResult] = {}
    for g in burst_groups:
        for mid in g.member_ids:
            group_by_photo[mid] = g

    embed_seconds = round(time.monotonic() - embed_start, 2)

    # ---------------- Stage 2: Two-stage Funnel (Decide) ----------------
    decide_start = time.monotonic()
    rep_ids = [g.representative_id for g in burst_groups]
    locked_id_set = {str(s.get("photoId", "")) for s in locked_slots if s.get("photoId")}
    window_size = max(CANDIDATE_SCORE_WINDOW, int(target_req or 9) + 6)
    reps_sorted = sorted(
        rep_ids,
        key=lambda pid: (
            0 if pid in locked_id_set else 1,
            -theme_score_map[pid],
            -session.photos[pid].sharpness,
            pid,
        ),
    )
    score_target_ids = reps_sorted[:window_size]
    total_decide = len(score_target_ids)

    emit(
        {
            "stage": "decide",
            "step": 2,
            "totalSteps": 3,
            "current": 0,
            "total": total_decide,
            "burstCount": len(burst_groups),
            "message": f"已折叠为 {len(burst_groups)} 组场景，正在评估构图与适合度 (0/{total_decide})",
        }
    )

    theme_norm_key = theme.strip().lower()
    score_state = f"用户准备发微信朋友圈，主题为「{theme}」。请评价当前照片作为朋友圈分享图的适合程度。"
    score_instructions = "综合主题相关性、主体清晰度、构图完整性与分享观感，选择最符合的一档。"
    choice_state = "请判断这张照片最主要的内容类别。"
    choice_instructions = "根据照片主体选择最贴切的一个类别。"

    # An exact duplicate can be selected as a burst alternate. Share the
    # verified category by image content, but keep manual overrides per ID.
    verified_categories: dict[str, str] = {}
    score_probs_map: dict[str, list[float]] = {}
    quality_map: dict[str, float] = {}

    for idx, pid in enumerate(score_target_ids, start=1):
        _check_cancel(cancel_event)
        photo = session.photos[pid]
        rec = image_cache_records[pid]
        img_bytes: bytes | None = None

        # Step 2a: Ambiguous category choice verification
        if pid not in session.manual_categories:
            top1_cat, margin = zero_shot_info[pid]
            if margin < AMBIGUOUS_MARGIN:
                choice = verified_categories.get(photo.sha256) or rec.get("category_choice")
                if choice not in CATEGORY_ANCHORS:
                    img_bytes = photo.read_full_bytes()
                    choice_probs, _ = backend.decide_choice(
                        img_bytes,
                        choice_state,
                        choice_instructions,
                        CATEGORY_CHOICE_CRITERIA,
                        cancel_event=cancel_event,
                    )
                    choice = max(choice_probs.items(), key=lambda kv: kv[1])[0]
                    rec["category_choice"] = choice
                    cache.set_image_cache(backend.fingerprint, photo.sha256, rec)
                verified_categories[photo.sha256] = choice

        # Step 2b: Theme & quality score evaluation
        cached_score = cache.get_score_cache(backend.fingerprint, photo.sha256, theme_norm_key)
        if cached_score and "scoreProbs" in cached_score:
            probs = [float(x) for x in cached_score["scoreProbs"]]
            q_score = float(cached_score["qualityScore"])
        else:
            if img_bytes is None:
                img_bytes = photo.read_full_bytes()
            probs, _ = backend.decide_score(
                img_bytes,
                score_state,
                score_instructions,
                SCORE_CRITERIA,
                cancel_event=cancel_event,
            )
            q_score = sum(i * p_val for i, p_val in enumerate(probs)) / 4.0
            cache.set_score_cache(
                backend.fingerprint,
                photo.sha256,
                theme_norm_key,
                {"scoreProbs": probs, "qualityScore": q_score},
            )

        score_probs_map[pid] = [round(p_val, 4) for p_val in probs]
        quality_map[pid] = round(q_score, 4)
        emit(
            {
                "stage": "decide",
                "step": 2,
                "totalSteps": 3,
                "current": idx,
                "total": total_decide,
                "burstCount": len(burst_groups),
                "message": f"正在评估主题与构图适合度 ({idx}/{total_decide})",
            }
        )

    # Estimate all remaining representatives first. An alternate can now be
    # selected even when it precedes its representative in the request.
    for pid in reps_sorted[window_size:]:
        photo = session.photos[pid]
        q_est = max(0.05, min(0.95, 0.5 * photo.sharpness + 0.5 * theme_score_map[pid]))
        quality_map[pid] = round(q_est, 4)
        score_probs_map[pid] = [0.05, 0.1, 0.35, 0.35, 0.15]

    for photo in selected_stored:
        pid = photo.id
        rep_id = group_by_photo[pid].representative_id
        if pid == rep_id:
            continue
        rep_sharp = max(0.05, session.photos[rep_id].sharpness)
        ratio = min(1.0, photo.sharpness / rep_sharp)
        base_q = quality_map[rep_id] * (0.85 + 0.15 * ratio)
        score_probs_map[pid] = list(score_probs_map[rep_id])
        quality_map[pid] = round(max(0.0, min(1.0, base_q)), 4)

    decide_seconds = round(time.monotonic() - decide_start, 2)

    # Build similarityMatrix (4 decimal places)
    ids_list = [p.id for p in selected_stored]
    emb_matrix = np.stack([embeddings[pid] for pid in ids_list], axis=0)
    dot_matrix = np.clip(emb_matrix @ emb_matrix.T, -1.0, 1.0)
    similarity_matrix: dict[str, dict[str, float]] = {}
    for i, pid_i in enumerate(ids_list):
        similarity_matrix[pid_i] = {
            pid_j: round(float(dot_matrix[i, j]), 4) for j, pid_j in enumerate(ids_list)
        }

    # Build PhotoItem dictionary
    photos_map: dict[str, dict[str, Any]] = {}
    for photo in selected_stored:
        pid = photo.id
        group = group_by_photo[pid]
        if pid in session.manual_categories:
            cat, cat_src = session.manual_categories[pid], "manual"
        elif photo.sha256 in verified_categories:
            cat, cat_src = verified_categories[photo.sha256], "decision_choice"
        else:
            cat, cat_src = zero_shot_info[pid][0], "embedding"
        photos_map[pid] = {
            "id": pid,
            "filename": photo.filename,
            "thumbUrl": f"/api/sessions/{session.session_id}/assets/{photo.thumb_name}",
            "fullUrl": f"/api/sessions/{session.session_id}/assets/{photo.full_name}",
            "width": photo.width,
            "height": photo.height,
            "takenAt": photo.taken_at,
            "burstGroupId": group.group_id,
            "burstSize": len(group.member_ids),
            "sharpness": round(float(photo.sharpness), 4),
            "category": cat,
            "categorySource": cat_src,
            "themeScore": theme_score_map[pid],
            "excludePenalty": exclude_map[pid],
            "qualityScore": quality_map[pid],
            "scoreProbs": score_probs_map[pid],
            "redundancyPenalty": 0.0,
            "finalScore": 0.0,
        }

    target_count, recommended_count, warnings, slots = select_and_arrange(
        photos_map=photos_map,
        burst_groups=burst_groups,
        sim_matrix=similarity_matrix,
        requested_target=target_req,
        portrait_quota=portrait_quota,
        locked_slots=locked_slots,
    )

    # ---------------- Stage 3: Contact Sheet + Caption ----------------
    emit(
        {
            "stage": "generate",
            "step": 3,
            "totalSteps": 3,
            "current": 0,
            "total": 1,
            "message": "正在生成九宫格联系表与配文",
        }
    )
    _check_cancel(cancel_event)

    ordered_ids = [s["photoId"] for s in slots]
    caption_obj = regenerate_caption(
        backend,
        session,
        {
            "orderedPhotoIds": ordered_ids,
            "theme": theme,
            "style": style,
            "location": location,
        },
        cancel_event=cancel_event,
    )
    emit(
        {
            "stage": "generate",
            "step": 3,
            "totalSteps": 3,
            "current": 1,
            "total": 1,
            "message": "配文已生成",
        }
    )

    burst_groups_json = [
        {
            "groupId": g.group_id,
            "representativeId": g.representative_id,
            "memberIds": g.member_ids,
            "maxSimilarity": g.max_similarity,
        }
        for g in burst_groups
    ]

    response = {
        "sessionId": session.session_id,
        "targetCount": target_count,
        "recommendedCount": recommended_count,
        "warnings": warnings,
        "slots": slots,
        "photos": photos_map,
        "burstGroups": burst_groups_json,
        "caption": caption_obj,
        "timings": {
            "embedSeconds": embed_seconds,
            "decideSeconds": decide_seconds,
            "generateSeconds": caption_obj["seconds"],
        },
        "similarityMatrix": similarity_matrix,
    }
    session.last_curate = {
        "photos": photos_map,
        "similarityMatrix": similarity_matrix,
        "burstGroups": burst_groups_json,
        "theme": theme,
    }
    return response


def regenerate_caption(
    backend: WePMBackend,
    session: SessionData,
    request: dict[str, Any],
    *,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Build contact sheet for orderedPhotoIds and call WePM generate_caption."""
    _check_cancel(cancel_event)
    ordered_ids = [str(pid) for pid in (request.get("orderedPhotoIds") or [])]
    ordered_bytes = [
        session.photos[pid].read_full_bytes()
        for pid in ordered_ids
        if pid in session.photos
    ]
    if not ordered_bytes:
        raise ValueError("orderedPhotoIds 不能为空")

    theme = str(request.get("theme") or (session.last_curate or {}).get("theme") or "旅行与日常")
    style = str(request.get("style") or "casual")
    if style not in STYLE_INSTRUCTIONS:
        style = "casual"
    location = str(request.get("location") or "").strip()
    avoid_text = str(request.get("avoidText") or "").strip()

    attempt = session.caption_attempts if avoid_text else 0
    if avoid_text:
        session.caption_attempts += 1

    sheet_bytes = build_contact_sheet(ordered_bytes, numbered=False, max_long_edge=1200)
    _, sheet_url = session_asset_save(session, "contact", sheet_bytes)

    prompt = build_caption_prompt(
        theme=theme,
        style=style,
        location=location,
        avoid_text=avoid_text or None,
        attempt=attempt,
    )
    gen_start = time.monotonic()
    text, model_secs = backend.generate_caption(
        sheet_bytes, prompt, max_new_tokens=96, cancel_event=cancel_event
    )
    elapsed = round(max(model_secs, time.monotonic() - gen_start), 2)
    return {
        "text": text,
        "style": style,
        "contactSheetUrl": sheet_url,
        "seconds": elapsed,
    }


def session_asset_save(session: SessionData, prefix: str, data: bytes) -> tuple[str, str]:
    import hashlib

    digest = hashlib.sha256(data).hexdigest()[:12]
    name = f"{prefix}_{digest}.jpg"
    path = session.temp_dir / name
    path.write_bytes(data)
    return name, f"/api/sessions/{session.session_id}/assets/{name}"


def get_slot_candidates(session: SessionData, request: dict[str, Any]) -> dict[str, Any]:
    """Return top-3 replacement candidates for a single slot using cached scores & similarities (<20ms)."""
    state = session.last_curate
    if not state:
        raise ValueError("请先执行一次智能选片")

    photos_map: dict[str, dict[str, Any]] = state["photos"]
    sim_matrix: dict[str, dict[str, float]] = state["similarityMatrix"]

    # Apply any manual category overrides from session or request
    req_overrides = request.get("categoryOverrides") or {}
    if isinstance(req_overrides, dict):
        for pid, cat in req_overrides.items():
            if pid in photos_map and cat in CATEGORY_ANCHORS:
                session.manual_categories[pid] = cat
                photos_map[pid]["category"] = cat
                photos_map[pid]["categorySource"] = "manual"
    for pid, cat in session.manual_categories.items():
        if pid in photos_map:
            photos_map[pid]["category"] = cat
            photos_map[pid]["categorySource"] = "manual"

    current_slots = request.get("currentSlots") or []
    slot_index = int(request.get("slotIndex", -1))
    if not (0 <= slot_index < len(current_slots)):
        raise ValueError("slotIndex 超出范围")

    current_id = str(current_slots[slot_index].get("photoId", ""))
    if current_id not in photos_map:
        raise ValueError("当前格照片不存在")
    current_photo = photos_map[current_id]

    other_ids = [
        str(s["photoId"])
        for i, s in enumerate(current_slots)
        if i != slot_index and str(s.get("photoId", "")) in photos_map
    ]
    other_groups = {photos_map[oid]["burstGroupId"] for oid in other_ids}

    filter_category = request.get("filterCategory") or None
    include_burst = bool(request.get("includeBurstGroup", False))
    portrait_quota = request.get("portraitQuota")

    ranked: list[dict[str, Any]] = []
    for pid, p in photos_map.items():
        if pid == current_id:
            continue
        if p["burstGroupId"] in other_groups:
            continue
        if include_burst:
            if p["burstGroupId"] != current_photo["burstGroupId"]:
                continue
        else:
            if p["sharpness"] < BLUR_THRESHOLD:
                continue
            if p["excludePenalty"] >= EXCLUDE_HARD_THRESHOLD:
                continue
        if filter_category and p["category"] != filter_category:
            continue

        row = sim_matrix.get(pid, {})
        red = max(0.0, max((row.get(oid, 0.0) for oid in other_ids), default=0.0))
        fscore = compute_final_score(
            p["themeScore"], p["qualityScore"], red, p["excludePenalty"]
        )
        cand = dict(p)
        cand["redundancyPenalty"] = round(red, 4)
        cand["finalScore"] = round(fscore, 4)
        ranked.append(cand)

    ranked.sort(key=lambda c: (-c["finalScore"], -c["sharpness"], c["id"]))

    # Prioritize distinct burst groups first unless user asked for same burst group.
    if not include_burst:
        seen_groups: set[str] = set()
        unique: list[dict[str, Any]] = []
        rest: list[dict[str, Any]] = []
        for cand in ranked:
            gid = cand["burstGroupId"]
            if gid not in seen_groups:
                seen_groups.add(gid)
                unique.append(cand)
            else:
                rest.append(cand)
        ranked = unique + rest

    top3 = ranked[:3]
    warning = ""
    if not top3:
        warning = "没有符合条件的候选照片"
    elif portrait_quota is not None:
        other_portraits = sum(
            1 for oid in other_ids if photos_map[oid]["category"] == "portrait"
        )
        if filter_category == "portrait" and other_portraits + 1 > int(portrait_quota):
            warning = f"替换后人像将增至 {other_portraits + 1} 张（当前配额 {int(portrait_quota)} 张）"
        elif (
            filter_category
            and filter_category != "portrait"
            and current_photo["category"] == "portrait"
            and other_portraits < int(portrait_quota)
        ):
            warning = f"替换后人像将减至 {other_portraits} 张（当前配额 {int(portrait_quota)} 张）"

    return {"candidates": top3, "warning": warning}
