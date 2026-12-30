"""Extract screen features and find local matches from fragments and texture."""

from __future__ import annotations

import hashlib
import math
import re
from statistics import mean, median
from typing import Any, Callable, NamedTuple

from matching import MIN_SIMILARITY

# Five consecutive zero differences identify a run of six equal pixels.
_BACKGROUND = re.compile(b"\0\0\0\0\0+")
_LENGTH = 48
_MAX_FEATURES = 1024
_SCAN_PIXELS = 128 * 1024
_SIDE = 256
_POSITIVE = [0] + [255] * 255
_bit_count = getattr(int, "bit_count", lambda n: bin(n).count("1"))


def _rgb_digest(image):
    # The preflight decoder may be closed immediately after feature extraction.
    # Bound temporary copies for large screenshots by streaming whole scanlines.
    digest = hashlib.sha256()
    step = max(1, _SCAN_PIXELS // image.width)
    for y in range(0, image.height, step):
        band = image.crop((0, y, image.width, min(y + step, image.height)))
        if band.mode != "RGB":
            band = band.convert("RGB")
        digest.update(band.tobytes())
    return digest.digest()


class _Pixels:
    """Only read the full RGB buffer when a potential duplicate needs checking."""

    def __init__(self, load_rgb: Callable[[], Any] | None, image: Any = None):
        self._load_rgb = load_rgb
        self._key = None if load_rgb is not None else (image.size, _rgb_digest(image))

    def key(self):
        if self._load_rgb is not None:
            image = self._load_rgb()
            self._key = image.size, _rgb_digest(image)
            self._load_rgb = None
        return self._key


class Landmarks(NamedTuple):
    native: dict[bytes, tuple[int, int]]
    texture: bytes
    luma: bytes = b""
    pixels: _Pixels | None = None

    @classmethod
    def pixels_only(cls, load_rgb: Callable[[], Any]) -> Landmarks:
        """Small batches use RGB identity for empty directions and exact ties."""
        return cls({}, b"", pixels=_Pixels(load_rgb))

    def same_pixels(self, other: Landmarks) -> bool:
        """A matching thumbnail only shortlists a pair. Verify the original RGB."""
        a, b = self.pixels, other.pixels
        return a is not None and b is not None and self.luma == other.luma and a.key() == b.key()


def _fragments(gray):
    """Anchor a strip to the end of a solid run, independent of horizontal shift."""
    from PIL import Image, ImageChops

    width, height = gray.size
    if width < _LENGTH + 6:
        return {}
    stride = max(4, (width * height + _SCAN_PIXELS - 1) // _SCAN_PIXELS)
    pixels = gray.tobytes()
    lines = b"".join(pixels[i:i + width] for i in range(0, len(pixels), stride * width))
    sampled = Image.frombytes("L", (width, len(lines) // width), lines)
    # Compute adjacent differences in Pillow. A literal prefix scan skips
    # textured areas without running a regex backreference at every pixel.
    edges = ImageChops.subtract_modulo(sampled, ImageChops.offset(sampled, 1, 0))
    features = {}
    for run in _BACKGROUND.finditer(edges.tobytes()):
        pos = run.end()
        y, x = divmod(pos, width)
        # Exclude wraparound and runs spilling across a scanline boundary.
        if 6 <= x <= width - _LENGTH:
            features.setdefault(lines[pos:pos + _LENGTH], (x, y * stride))
            if len(features) == _MAX_FEATURES:
                break
    return features


def landmarks(image: Any, *, load_rgb: Callable[[], Any] | None = None) -> Landmarks:
    """Use a run-scoped loader or snapshot the pixels of a borrowed image."""
    from PIL import Image, ImageChops, ImageFilter

    # Normalize palette and alpha modes the same way as the drift comparison.
    if image.mode not in ("L", "RGB"):
        image = image.convert("RGB")
    gray = image.convert("L")
    native = _fragments(gray)
    small = gray.resize((_SIDE, _SIDE), Image.Resampling.BILINEAR)
    # A pixel is a 1 if brighter than its local average. No fixed gray cutoff.
    delta = ImageChops.subtract(small, small.filter(ImageFilter.BoxBlur(2)))
    packed = delta.point(_POSITIVE, "1").tobytes()
    luma = small.resize((64, 64), Image.Resampling.BOX).tobytes()
    return Landmarks(native, packed, luma, _Pixels(load_rgb, image))


def _index(screens):
    # None denotes a template fragment shared by multiple screens on this side.
    locations = {}
    for i, screen in enumerate(screens):
        for key, (x, y) in screen.native.items():
            locations[key] = None if key in locations else (i, x, y)
    return locations


def _native_votes(left, right):
    before, after = _index(left), _index(right)
    rows = {}
    for key, source in before.items():
        target = after.get(key)
        if source is not None and target is not None:
            i, x, y = source
            j, u, v = target
            rows.setdefault((i, j, u - x, v - y), set()).add(y)
    votes = [[0] * len(right) for _ in left]
    for (i, j, _, _), ys in rows.items():
        votes[i][j] = max(votes[i][j], len(ys))
    return votes


def _tiles(screen):
    # Each 32-bit word holds an 8 x 4 patch. Endianness is irrelevant for equality.
    data = screen.texture
    stride = _SIDE // 8
    return memoryview(b"".join(data[x::stride] for x in range(stride))).cast("I")


def _unique(values, *, skip_uniform=False):
    indices = {}
    for i, value in enumerate(values):
        # An empty region might be unique simply because all the other
        # screens put a header or card there. It cannot identify a page.
        if skip_uniform and value in (0, 0xffffffff):
            continue
        indices[value] = None if value in indices else i
    return indices


def _independent_count(edges):
    """Maximum number of hits sharing neither row nor column."""
    owner = {}

    def augment(u, seen):
        for v in edges[u]:
            if v not in seen:
                seen.add(v)
                if v not in owner or augment(owner[v], seen):
                    owner[v] = u
                    return True
        return False

    for u in edges:
        augment(u, set())
    return len(owner)


def _texture_votes(left, right):
    """Join unique patches at the same relative position without comparing all pairs."""
    hits = {}
    before = zip(*map(_tiles, left))
    after = zip(*map(_tiles, right))
    for pos, (a, b) in enumerate(zip(before, after)):
        opposite = _unique(b, skip_uniform=True)
        x, y = divmod(pos, _SIDE // 4)
        for key, i in _unique(a, skip_uniform=True).items():
            j = opposite.get(key)
            if i is not None and j is not None:
                hits.setdefault((i, j), {}).setdefault(x, []).append(y)
    votes = [[0] * len(right) for _ in left]
    for (i, j), edges in hits.items():
        votes[i][j] = _independent_count(edges)
    return votes


def _peaks(matrix):
    first, second = [], []
    for row in matrix:
        high = low = 0
        for v in row:
            if v >= high:
                high, low = v, high
            elif v > low:
                low = v
        first.append(high)
        second.append(low)
    return first, second


def _support(votes, scores, best_a, best_b, *, quantized=False):
    # Each endpoint can have only one true partner. Runner-up votes estimate
    # accidental overlap, even when the number of screens changes.
    peak_a, next_a = _peaks(votes)
    peak_b, next_b = _peaks(zip(*votes))
    signal = median(peak_a + peak_b)
    noise = median(next_a + next_b)
    if signal <= max(1, noise):
        return set()
    # Geometric midpoint between the first whole count above background and
    # a typical peak. Allow one count of uncertainty for quantized
    # patches. A reciprocal first choice needs only above-noise support.
    boundary = math.sqrt((math.floor(noise) + 1) * (signal + int(quantized)))
    supported = set()
    for i, row in enumerate(votes):
        for j, v in enumerate(row):
            if v <= max(1, noise) or v != peak_a[i] or v != peak_b[j]:
                continue
            score = scores[i][j]
            if score >= MIN_SIMILARITY and (v > boundary or best_a[i] == score == best_b[j]):
                supported.add((i, j))
    return supported


def _shared_layout(a, b):
    """Two different rows surviving the same translation establish native scale."""
    offsets = {}
    for key in a.keys() & b.keys():
        x, y = a[key]
        u, v = b[key]
        if offsets.setdefault((u - x, v - y), y) != y:
            return True
    return False


def foreground_overlap(a, b):
    x, y = int.from_bytes(a.texture, "little"), int.from_bytes(b.texture, "little")
    return _bit_count(x & y) / max(1, min(_bit_count(x), _bit_count(y)))


def matching_size(links):
    """Maximum number of simultaneously usable links, including tied votes."""
    edges = {}
    for i, j in links:
        edges.setdefault(i, []).append(j)
    return _independent_count(edges)


def covered(links, left, right):
    """At least half of each side must fit simultaneously."""
    population = max(len(left), len(right))
    return 2 * len(links) >= population and 2 * matching_size(links) >= population


def _blocks(screen):
    """Pack non-overlapping 16 x 16 neighbourhoods of the same contrast map."""
    data = screen.texture
    stride = _SIDE // 8
    for x in range(0, stride, 2):
        hi, lo = data[x::stride], data[x + 1::stride]
        for y in range(0, len(hi), 16):
            yield int.from_bytes(hi[y:y + 16] + lo[y:y + 16], "little")


def _context_votes(left, right):
    """A region can vote only for a reciprocal, strictly nearest neighbour."""
    votes = [[0] * len(right) for _ in left]
    for a, b in zip(zip(*map(_blocks, left)), zip(*map(_blocks, right))):
        # Duplicate patterns cannot vote, but still compete with other
        # patterns. Evaluate their distances only once per position.
        src, dst = _unique(a), _unique(b)
        if len(src) == 1 or len(dst) == 1:
            continue
        for x, i in src.items():
            if i is None:
                continue
            closest, winner = math.inf, None
            for y, j in dst.items():
                distance = _bit_count(x ^ y)
                if distance < closest:
                    closest, winner = distance, j
                elif distance == closest:
                    winner = None
            if winner is not None and all(_bit_count(u ^ b[winner]) > closest for u in src if u != x):
                votes[i][winner] += 1
    return votes


def recover(scores, left, right, result):
    """Restore isolated edges only. Never displace an already eligible pair."""
    rows = [i for i, row in enumerate(result) if max(row) < MIN_SIMILARITY]
    cols = [j for j, col in enumerate(zip(*result)) if max(col) < MIN_SIMILARITY]
    if not rows or not cols:
        return
    a, b = ([int.from_bytes(f.texture, "little") for f in side] for side in (left, right))

    def jaccard(x, y):
        return _bit_count(x & y) / max(1, _bit_count(x | y))

    candidates = []
    best_a, best_b = {}, {}
    for i in rows:
        for j in cols:
            if scores[i][j] < MIN_SIMILARITY:
                continue
            x, y = a[i], b[j]
            if _bit_count(x & y) <= _bit_count(x ^ y):
                continue
            # A surviving native layout already had a chance to identify
            # this pair. Context recovery is for lost scale or compression.
            if _shared_layout(left[i].native, right[j].native):
                continue
            # More shared than changed detail, and a whole-screen first
            # choice from at least one side, including already paired rivals.
            overlap = jaccard(x, y)
            if i not in best_a:
                best_a[i] = max(jaccard(x, v) for v in b)
            if j not in best_b:
                best_b[j] = max(jaccard(u, y) for u in a)
            if overlap == best_a[i] or overlap == best_b[j]:
                candidates.append((i, j))
    if not candidates:
        return
    votes = _context_votes(left, right)
    peak_a, next_a = _peaks(votes)
    peak_b, next_b = _peaks(zip(*votes))
    # Context votes must beat both runners-up outright. Use the geometric
    # midpoint on their observed scale, with one vote as the resolution.
    boundary = math.sqrt(median(peak_a + peak_b) * max(1, median(next_a + next_b)))
    for i, j in candidates:
        count = votes[i][j]
        if count == peak_a[i] == peak_b[j] and count > max(1, next_a[i], next_b[j], boundary):
            result[i][j] = scores[i][j]


def local_support(scores, left, right, best_a, best_b):
    """Fill gaps using texture without displacing any native fragment anchors."""
    typical = mean(best_a + best_b)
    supported = _support(_native_votes(left, right), scores, best_a, best_b)
    active_a = {i for i, _ in supported}
    active_b = {j for _, j in supported}
    if len(active_a) == len(left) or len(active_b) == len(right):
        return supported
    # Mixed batches can include just one resized screen. Calibrate with
    # the full batch, then fill gaps without displacing native anchors.
    texture = _support(_texture_votes(left, right), scores, best_a, best_b, quantized=True)
    stable = covered(supported, left, right)
    for i, j in texture:
        if i in active_a or j in active_b:
            continue
        a, b = left[i], right[j]
        score = scores[i][j]
        overlap = foreground_overlap(a, b)
        # A status bar alone can identify a spurious pair. Require more
        # shared than lost foreground, or a strong reciprocal model match.
        if overlap <= 0.5 and not (best_a[i] == score == best_b[j] and score > typical):
            continue
        if stable and _shared_layout(a.native, b.native):
            # If the original layout survived without its distinctive
            # details, two independent rankings must agree on a partner.
            if not ((score == best_a[i] and all(foreground_overlap(a, other) <= overlap for other in right))
                    or (score == best_b[j] and all(foreground_overlap(other, b) <= overlap for other in left))):
                continue
        supported.add((i, j))
    return supported
