"""Combine local and whole-screen evidence without changing similarity scores."""

from __future__ import annotations

from statistics import mean
from typing import NamedTuple

import page_identity as page
from matching import MIN_SIMILARITY
from screen_features import Landmarks, covered, landmarks, local_support, matching_size, recover

__all__ = ["Landmarks", "landmarks", "filter_candidates"]


class _Ranking(NamedTuple):
    best: list[float]
    unique: list[bool]

    @classmethod
    def from_rows(cls, rows):
        best, unique = [], []
        for row in rows:
            high = max(row)
            best.append(high)
            unique.append(row.count(high) == 1)
        return cls(best, unique)


def _components(scores):
    """Connected components of the eligible bipartite graph, in input order."""
    remaining = set(range(len(scores)))
    for start in range(len(scores)):
        if start not in remaining:
            continue
        remaining.remove(start)
        rows, cols = [start], set()
        # Grow the queue while iterating. Visit each row and column only once.
        for i in rows:
            for j, score in enumerate(scores[i]):
                if score < MIN_SIMILARITY or j in cols:
                    continue
                cols.add(j)
                for k, row in enumerate(scores):
                    if k in remaining and row[j] >= MIN_SIMILARITY:
                        remaining.remove(k)
                        rows.append(k)
        if cols:
            yield sorted(rows), sorted(cols)


def _reconcile(scores, result, identity, best_a, best_b, supported, *, model_evidence=True):
    """Challenge a batch-wide permutation, or repair a corroborated isolated error."""
    links, repairs = identity
    if not links:
        return
    contested = links - supported
    # A swap can affect a minority. Require corroboration on every
    # contested link and competition from multiple reachable edges.
    if not contested:
        return
    # Decide against one snapshot. Removing one edge can free another endpoint.
    occupied_a = [max(row) >= MIN_SIMILARITY for row in result]
    occupied_b = [max(col) >= MIN_SIMILARITY for col in zip(*result)]
    occupied = max(sum(occupied_a), sum(occupied_b))
    # In preview the score and the strips both come from grayscale pixels.
    # A minority disagreement cannot justify a less complete reconstruction.
    if not model_evidence and 2 * len(contested) < len(links) < occupied:
        current = ((i, j) for i, row in enumerate(result)
                   for j, score in enumerate(row) if score >= MIN_SIMILARITY)
        if len(links) < matching_size(current):
            return
    alternatives = supported - links
    swap = len(contested) >= len(alternatives) > 1 and contested <= repairs
    split = len(contested) * 2 == len(links) and contested <= repairs
    if swap or split or len(contested) * 2 > len(links):
        for i, row in enumerate(scores):
            for j, score in enumerate(row):
                if score >= MIN_SIMILARITY:
                    result[i][j] = score if (i, j) in links else 0.0
        return
    missing = {(i, j) for i, j in links if result[i][j] < MIN_SIMILARITY}
    filling = len(links) > occupied
    for i, j in missing:
        score = scores[i][j]
        first_a = best_a[i] == score and scores[i].count(score) == 1
        first_b = best_b[j] == score and sum(row[j] == score for row in scores) == 1
        if occupied_a[i] or occupied_b[j]:
            if (i, j) not in repairs or (occupied_a[i] and not first_a) or (occupied_b[j] and not first_b):
                continue
            for row in result:
                if row[j] >= MIN_SIMILARITY:
                    row[j] = 0.0
            result[i] = [0.0 if s >= MIN_SIMILARITY else s for s in result[i]]
        elif not (first_a or first_b or (filling and (i, j) in repairs)):
            continue
        result[i][j] = scores[i][j]


def _page_evidence(scores, left, right, supported, best_a, best_b, model_evidence, stable):
    """Return the broad consensus and the independent strip hypothesis."""
    if not all(f.luma for side in (left, right) for f in side):
        return None, (None, set())
    cells = page.cell_distances(left, right)
    identity = page.identity(scores, cells, model_evidence=model_evidence)
    # Search translations only if one view established coverage. An aligned
    # hypothesis may add missing pages but must preserve every seed.
    if stable != bool(identity[0]):
        seeds = identity[0] or set(page.separated(page.sum_cells(cells), scores, require_margin=False))
        if len(seeds) * 2 > max(len(left), len(right)) and len(seeds) < min(len(left), len(right)):
            aligned = page.aligned_identity(scores, left, right, seeds)
            if aligned[0] and seeds <= aligned[0]:
                identity = aligned
    if model_evidence and not identity[0] and (stable or not supported):
        anchors = page.reflow(scores, left, right, supported)
        if anchors:
            identity = anchors, anchors
    consensus = page.consensus(scores, left, right, supported, best_a, best_b, cells) if stable else identity[0]
    return consensus, identity


def _prune(scores, supported, a, b, *, strict):
    """Local evidence allows a strong reciprocal alternative for moving artwork."""
    result = [row.copy() for row in scores]
    active_a = {i for i, _ in supported}
    active_b = {j for _, j in supported}
    typical = mean(a.best + b.best)
    for i in range(len(scores)):
        for j, score in enumerate(scores[i]):
            if score < MIN_SIMILARITY or (i, j) in supported:
                continue
            if not strict and i in active_a and j in active_b:
                if ((score > typical or score == 1.0) and a.best[i] == score == b.best[j]
                        and a.unique[i] and b.unique[j]):
                    continue
            result[i][j] = 0.0
    return result


def _preserve_identical(scores, result, left, right):
    """No heuristic may delete an eligible match between identical RGB frames."""
    for i, row in enumerate(result):
        for j, value in enumerate(row):
            # Keep every duplicate alternative. The assignment solver resolves
            # multiplicities and filename bonuses without using discovery order.
            if value != scores[i][j] and left[i].same_pixels(right[j]):
                row[j] = scores[i][j]


def filter_candidates(scores: list[list[float]], left: list[Landmarks], right: list[Landmarks],
                      *, model_evidence: bool = True) -> list[list[float]]:
    """Calibrate and prune each group independently. Keep raw scores on all other edges."""
    if min(len(left), len(right)) < 3:
        return scores
    result = None
    for rows, cols in _components(scores):
        if min(len(rows), len(cols)) < 3:
            continue
        if len(rows) == len(left) and len(cols) == len(right):
            return _filter_component(scores, left, right, model_evidence)
        # Inside a component, even a below-floor rival can invalidate a vote.
        block = [[scores[i][j] for j in cols] for i in rows]
        filtered = _filter_component(block, [left[i] for i in rows], [right[j] for j in cols], model_evidence)
        if filtered is block:
            continue
        if result is None:
            result = [row.copy() for row in scores]
        for i, row in zip(rows, filtered):
            for j, score in zip(cols, row):
                result[i][j] = score
    return scores if result is None else result


def _filter_component(scores, left, right, model_evidence):
    a, b = _Ranking.from_rows(scores), _Ranking.from_rows(zip(*scores))
    supported = local_support(scores, left, right, a.best, b.best)
    stable = covered(supported, left, right)
    consensus, identity = _page_evidence(scores, left, right, supported, a.best, b.best, model_evidence, stable)
    if consensus is None and not stable:
        return scores

    anchors = consensus if consensus is not None else supported
    result = _prune(scores, anchors, a, b, strict=consensus is not None)
    if consensus is None and anchors != identity[0]:
        recover(scores, left, right, result)
    # Without independent model evidence, keep a more complete broad consensus.
    if identity[0] and (model_evidence or consensus is None or len(identity[0]) >= len(consensus)):
        _reconcile(scores, result, identity, a.best, b.best, anchors, model_evidence=model_evidence)
    _preserve_identical(scores, result, left, right)
    return result
