"""Exact one-to-one matching of two screenshot sets, using only the stdlib."""

from __future__ import annotations

from typing import Callable

MIN_SIMILARITY = 0.70


def optimal_pairs(scores: list[list[float]], *,
                  prefer: Callable[[int, int], bool] | None = None) -> list[tuple[int, int]]:
    """Maximize eligible pair count, then total score, for a rectangular [0, 1] matrix.

    On an exact tie, maximize the number of preferred edges. The callback
    receives original (baseline, candidate) indices, even for tall matrices.
    """
    if not scores:
        return []
    width = len(scores[0])
    for row in scores:
        if len(row) != width:
            raise ValueError("expected a rectangular score matrix")
        # Reject NaN and infinities as well as values outside the solver's scale.
        if not all(0.0 <= score <= 1.0 for score in row):
            raise ValueError("matching scores must be finite and in [0, 1]")
    if not width:
        return []

    # Assign the smaller side. A maximum-cardinality matching can be completed
    # with below-threshold entries, which we discard after solving.
    transpose = len(scores) > width
    rows = list(zip(*scores)) if transpose else scores

    def preferred(i, j):
        return prefer is not None and (prefer(j, i) if transpose else prefer(i, j))

    # Distinct row maxima attain every bound, including the tie-break.
    best = []
    for i, row in enumerate(rows):
        high = max(row)
        j = row.index(high)
        if prefer is not None and high >= MIN_SIMILARITY and row.count(high) > 1:
            j = next((k for k, s in enumerate(row) if s == high and preferred(i, k)), j)
        best.append(j)
    pairs = [(i, j) for i, j in enumerate(best) if rows[i][j] >= MIN_SIMILARITY]
    if len({j for _, j in pairs}) < len(pairs):
        # All eligible binary64 scores lie in [0.70, 1], so multiplying by
        # 2**53 is exact. One rejected edge costs more than ALL valid losses
        # combined, without rounding away tiny differences between solutions.
        scale = 1 << 53
        # All tie penalties together cost less than one binary64 score step.
        unit = len(rows) + 1 if prefer is not None else 1
        rejected = len(rows) * scale * unit
        costs = [[(scale - int(score * scale)) * unit + int(prefer is not None and not preferred(i, j))
                  if score >= MIN_SIMILARITY else rejected
                  for j, score in enumerate(row)] for i, row in enumerate(rows)]
        assignment = _min_cost_assignment(costs)
        pairs = [(i, j) for i, j in enumerate(assignment) if costs[i][j] != rejected]

    if transpose:
        return sorted((j, i) for i, j in pairs)
    return pairs


def _min_cost_assignment(costs: list[list[int]]) -> list[int]:
    """Rectangular Hungarian algorithm, with rows <= columns."""
    height, width = len(costs), len(costs[0])
    row_price = [0] * height
    # In a square assignment every column is used, so its minimum is a
    # constant cost. Subtracting it up front helps sets with similar layouts.
    col_price = [min(column) for column in zip(*costs)] if height == width else [0] * width
    # Column width is a sentinel at the root of each augmenting path.
    owner = [-1] * (width + 1)
    parent = [-1] * width
    for root in range(height):
        owner[width] = root
        column = width
        visited = []
        remaining = list(range(width))
        slack = [float("inf")] * width
        while owner[column] != -1:
            visited.append(column)
            row = owner[column]
            row_cost = costs[row]
            delta = float("inf")
            next_column = remaining[0]
            for j in remaining:
                reduced = row_cost[j] - row_price[row] - col_price[j]
                if reduced < slack[j]:
                    slack[j] = reduced
                    parent[j] = column
                # Prefer a free column on ties to end the search immediately.
                if slack[j] < delta or (
                    slack[j] == delta and owner[next_column] != -1 and owner[j] == -1
                ):
                    delta = slack[j]
                    next_column = j

            # Maintain nonnegative reduced costs. At least one new edge is
            # tight after the update, extending the tree or reaching a free column.
            for j in visited:
                row_price[owner[j]] += delta
                if j != width:
                    col_price[j] -= delta
            for j in remaining:
                slack[j] -= delta
            column = next_column
            remaining.remove(column)

        while column != width:
            previous = parent[column]
            owner[column] = owner[previous]
            column = previous

    result = [-1] * height
    for column, row in enumerate(owner[:width]):
        if row != -1:
            result[row] = column
    return result
