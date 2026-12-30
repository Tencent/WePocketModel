"""Estimate page identity from strip agreement, shifted layouts and model anchors."""

from __future__ import annotations

import math
from collections import Counter
from statistics import median
from typing import NamedTuple

from matching import MIN_SIMILARITY
from screen_features import covered, foreground_overlap


class _Field(NamedTuple):
    index: int
    strip: range
    links: set[tuple[int, int]]
    verified: set[tuple[int, int]]
    strength: float


def _nearest(row):
    # Only the two shortest distances matter. Equal winners have no margin.
    first = second = math.inf
    index = None
    for i, d in enumerate(row):
        if d < first:
            first, second, index = d, first, i
        elif d < second:
            second = d
    return (index if first < second else None), second


def cell_distances(left, right):
    """Pairwise L1 distances for non-overlapping 8 x 8 cells of each thumbnail."""
    from array import array
    from PIL import Image, ImageChops

    def pack(screen):
        # Arrange cell pixels consecutively once per screen, before the pair loop.
        data = screen.luma
        pixels = b"".join(
            data[row * 64 + x:row * 64 + x + 8]
            for y in range(0, 64, 8) for x in range(0, 64, 8) for row in range(y, y + 8)
        )
        return Image.frombytes("L", (64, 64), pixels)

    cells = [[] for _ in range(64)]
    targets = list(map(pack, right))
    for a in map(pack, left):
        differences = [ImageChops.difference(a, b).tobytes() for b in targets]
        # At most 64 * 255 per cell. Store two bytes per pair instead of Python ints.
        for index, cell in enumerate(cells):
            offset = index * 64
            cell.append(array("H", [sum(d[offset:offset + 64]) for d in differences]))
    return cells


def sum_cells(cells):
    return [list(map(sum, zip(*rows))) for rows in zip(*cells)]


def separated(matrix, scores, *, require_margin=True):
    """Mutual unique winners, with an optional lead larger than their own change."""
    cols = [_nearest(col) for col in zip(*matrix)]
    links = {}
    for i, row in enumerate(matrix):
        j, other = _nearest(row)
        if j is None or cols[j][0] != i or scores[i][j] < MIN_SIMILARITY:
            continue
        runner = min(other, cols[j][1])
        if not require_margin or runner - row[j] > row[j]:
            # One intensity count is the resolution of the L1 distance.
            links[i, j] = (runner + 1) / (row[j] + 1)
    return links


def _model_votes(scores):
    """Only real embeddings can corroborate luma independently."""
    rows = [_nearest([-v for v in row])[0] for row in scores]
    cols = [_nearest([-v for v in col])[0] for col in zip(*scores)]
    return {(i, j) for i, j in enumerate(rows) if j is not None and cols[j] == i}


def reflow(scores, left, right, supported):
    """A layout change can make the coordinates on the two sides incomparable."""
    matches = _model_votes(scores)
    if 2 * len(matches) <= max(len(scores), len(scores[0])) or not supported <= matches:
        return None
    # Require substantial movement of the foreground in every anchor.
    if any(not any(f.texture) for side in (left, right) for f in side):
        return None
    if any(foreground_overlap(left[i], right[j]) >= 0.5 for i, j in matches):
        return None
    # Admit a runner-up only when its sole better option has already
    # been claimed by a reciprocal anchor. Use one immutable snapshot.
    rows, cols = map(set, zip(*matches))
    if any(scores[i][j] < MIN_SIMILARITY for i, j in matches):
        return None
    available = set(range(len(right))) - cols
    if not available:
        return matches
    for i, row in enumerate(scores):
        if i in rows:
            continue
        j = max(available, key=row.__getitem__)
        score = row[j]
        if score < MIN_SIMILARITY or row.count(score) != 1:
            continue
        column = [r[j] for r in scores]
        if column.count(score) != 1:
            continue
        above_a = {v for v, x in enumerate(row) if x > score}
        above_b = {u for u, x in enumerate(column) if x > score}
        if len(above_a) + len(above_b) == 1 and above_a <= cols and above_b <= rows:
            matches.add((i, j))
    return matches


def _verified_fields(scores, cells, population):
    """A field must agree with the rest of its strip even when removed."""
    fields = []
    witnesses, margins = {}, {}
    for start in range(8):
        for indices in (range(start * 8, start * 8 + 8), range(start, 64, 8)):
            strip = sum_cells([cells[i] for i in indices])
            links = separated(strip, scores, require_margin=False)
            if len(links) * 2 <= population:
                continue
            for index in indices:
                cell = cells[index]
                if index not in margins:
                    margins[index] = separated(cell, scores)
                local = margins[index]
                common = local.keys() & links.keys()
                if len(common) * 2 <= population:
                    continue
                # Hold the field out. Its surroundings must still independently
                # choose the same partner, with strict winners on both sides.
                rest = [[x - y for x, y in zip(row, patch)] for row, patch in zip(strip, cell)]
                rows = [_nearest(row)[0] for row in rest]
                cols = [_nearest(col)[0] for col in zip(*rest)]
                verified = {(i, j) for i, j in common if rows[i] == j and cols[j] == i}
                if len(verified) * 2 <= population:
                    continue
                for link in verified:
                    witnesses.setdefault(link, set()).add(index)
                strength = median([local[p] for p in verified] + [1] * (population - len(verified)))
                fields.append(_Field(index, indices, set(links), verified, strength))
    return fields, witnesses


def identity(scores, cells, *, model_evidence=True):
    """Select a repeatable field without letting larger widgets cast more votes."""
    population = max(len(scores), len(scores[0]))
    fields, witnesses = _verified_fields(scores, cells, population)

    # Competing fields can each identify an entire permutation. A compact
    # label needs less space to distinguish pages than a travelling panel.
    # Charge a hypothesis once for the span of all cells carrying its mapping.
    model = _model_votes(scores) if model_evidence else set()
    best, leaders = 0.0, []
    for field in fields:
        links, verified = field.links, field.verified
        positions = [divmod(other.index, 8) for other in fields
                     if len(links & other.verified) * 2 > max(len(verified), len(other.verified))]
        ys, xs = zip(*positions)
        span = math.sqrt(len(set(ys)) * len(set(xs)))
        # When the same panel covers most cells, a full-image match adds
        # little independent evidence. Count each distinct position once.
        overlap = sum(len(witnesses[p]) for p in model & verified)
        bonus = (len(model & verified) - overlap / len(cells)) / len(verified)
        value = math.log(field.strength) / span + bonus
        if not model_evidence:
            # Without an independent view, discount the fraction of strip
            # matches the held-out test could not confirm.
            value *= len(verified) / len(links)
        if value > best:
            best, leaders = value, [links]
        elif value == best:
            leaders.append(links)
    if not leaders:
        return None, set()
    return _confirm(fields, witnesses, model, set.intersection(*leaders), population)


def _confirm(fields, witnesses, model, chosen, population):
    """Keep only corroborated links and flag those safe to use for repairs."""
    if len(chosen) * 2 <= population:
        return None, set()
    # Count matching strips once per direction and position, even if
    # several cells nominate the same strip.
    strips = {}
    confirmed = set()
    for field in fields:
        if len(chosen & field.verified) * 2 > len(field.verified):
            strips[field.strip] = field.links
            confirmed.update(field.verified)
    if not strips:
        return None, set()
    votes = Counter(p for strip in strips.values() for p in strip)
    # Without a strong local margin, require a majority of ALL 16 strips.
    confirmed.update(p for p, count in votes.items() if count > 8)
    quorum = {p for p in confirmed if 2 * votes[p] >= len(strips)}
    strong = {p for p in quorum if 2 * votes[p] > len(strips)} | (confirmed & model)
    leading = chosen
    chosen = leading & (quorum | strong)
    # Do not break ties between conflicting extensions by scan order.
    extensions = set()
    for i, j in (strong | quorum) - chosen:
        rivals = strong if (i, j) in strong else votes.keys()
        if not any(u == i or v == j for u, v in (chosen | rivals) - {(i, j)}):
            extensions.add((i, j))
    chosen.update(extensions)
    if len(chosen) * 2 <= population:
        return None, set()
    repairs = {p for p in chosen if (p in leading and len(witnesses.get(p, ())) > 1)
               or (p in strong and votes[p] > 1)}
    return chosen, repairs


def _aligned_cells(left, right):
    """Allow one-pixel drift or scroll by up to half a cell, symmetrically."""
    from PIL import Image, ImageChops

    def views(screen):
        image = Image.frombytes("L", (64, 64), screen.luma)
        yield image
        offsets = [(dx, dy) for dx in (-1, 1) for dy in (-1, 1)]
        for d in range(1, 5):
            offsets.extend(((d, 0), (-d, 0), (0, d), (0, -d)))
        for dx, dy in offsets:
            # Extend the border rather than wrapping a header onto a footer.
            shifted = ImageChops.offset(image, dx, dy)
            if dx:
                x = dx if dx > 0 else 63 + dx
                border = shifted.crop((x, 0, x + 1, 64)).resize((abs(dx), 64))
                shifted.paste(border, (0 if dx > 0 else 64 + dx, 0))
            if dy:
                y = dy if dy > 0 else 63 + dy
                border = shifted.crop((0, y, 64, y + 1)).resize((64, abs(dy)))
                shifted.paste(border, (0, 0 if dy > 0 else 64 + dy))
            yield shifted

    def distance(a, b):
        return ImageChops.difference(a, b).resize((8, 8), Image.Resampling.BOX)

    targets = [list(views(f)) for f in right]
    cells = [[] for _ in range(64)]
    for screen in left:
        a = list(views(screen))
        row = []
        for b in targets:
            best = distance(a[0], b[0])
            for u, v in zip(a[1:], b[1:]):
                best = ImageChops.darker(best, distance(u, b[0]))
                best = ImageChops.darker(best, distance(a[0], v))
            row.append(best.tobytes())
        for cell, values in zip(cells, zip(*row)):
            cell.append(values)
    return cells


def aligned_identity(scores, left, right, seeds):
    """Trust displaced strips only when they reproduce the original anchors."""
    cells = _aligned_cells(left, right)
    votes = []
    for k in range(8):
        for strip in (cells[8 * k:8 * k + 8], cells[k::8]):
            matches = set(separated(sum_cells(strip), scores, require_margin=False))
            if len(seeds & matches) * 2 > len(seeds) and len(matches) * 2 > max(len(left), len(right)):
                votes.append(matches)
    if len(votes) < 2:
        return None, set()
    counts = Counter(p for strip in votes for p in strip)
    repeated = {p for p, n in counts.items() if 2 * n > len(votes)}
    if len(repeated) * 2 <= max(len(left), len(right)):
        return None, set()
    links = repeated.copy()
    for i, j in counts.keys() - repeated:
        if any(u == i or v == j for u, v in counts.keys() - {(i, j)}):
            continue
        # A minority match needs a unique first choice on at least one side.
        score, column = scores[i][j], [row[j] for row in scores]
        if any(score == max(line) and line.count(score) == 1 for line in (scores[i], column)):
            links.add((i, j))
    return links, repeated


def consensus(scores, left, right, supported, best_a, best_b, cells=None):
    """Challenge a batch-wide permutation induced by a transplanted widget."""
    if cells is None:
        if not all(f.luma for side in (left, right) for f in side):
            return None
        cells = cell_distances(left, right)
    bands = [sum_cells(cells[i:i + 16]) for i in range(0, 64, 16)]

    # Within a broad strip every pixel contributes to ONE distance. A large
    # card can no longer collect dozens of votes by subdividing its contents.
    winner_a = [s if row.count(s) == 1 else None for row, s in zip(scores, best_a)]
    winner_b = [s if col.count(s) == 1 else None for col, s in zip(zip(*scores), best_b)]
    joint = set()
    alternatives = [joint]
    for matrix in bands:
        separated = set()
        columns = [_nearest(col) for col in zip(*matrix)]
        for i, row in enumerate(matrix):
            j, runner = _nearest(row)
            if j is None or columns[j][0] != i or scores[i][j] < MIN_SIMILARITY:
                continue
            if winner_a[i] == scores[i][j] == winner_b[j]:
                joint.add((i, j))
            # The lead must exceed the observed change in both directions.
            if min(runner, columns[j][1]) - row[j] > row[j]:
                separated.add((i, j))
        alternatives.append(separated)
    size = max(map(len, alternatives))
    anchors = set.intersection(*(s for s in alternatives if len(s) == size))
    if not covered(anchors, left, right):
        return None
    # Isolated disagreements should not overturn a stable local solution.
    if len(anchors & supported) * 2 >= len(anchors):
        return None
    return anchors
