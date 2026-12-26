"""Image normalization, EXIF orientation handling, sharpness, and contact sheets."""

from __future__ import annotations

import hashlib
import io
import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    from pillow_heif import register_heif_opener
except ImportError:  # pragma: no cover - optional HEIC support
    register_heif_opener = None
else:
    register_heif_opener()

BLUR_THRESHOLD = 0.20
MAX_CONTACT_LONG_EDGE = 1500
_EXIF_DATE_TAGS = (36867, 36868, 306)  # DateTimeOriginal, DateTimeDigitized, DateTime
_EXIF_DATE_RE = re.compile(r"^(\d{4}):(\d{2}):(\d{2})[ T](\d{2}):(\d{2}):(\d{2})")


@dataclass(frozen=True)
class NormalizedImage:
    """EXIF-corrected RGB image with derived metadata and previews."""

    rgb_bytes: bytes
    thumb_bytes: bytes
    width: int
    height: int
    taken_at: str | None
    sha256: str
    sharpness: float
    gray64: np.ndarray


def extract_taken_at(image: Image.Image) -> str | None:
    """Extract capture timestamp from EXIF in ISO-8601 local format."""
    try:
        exif = image.getexif()
    except Exception:
        return None
    if not exif:
        return None

    # Check both top-level IFD and Exif sub-IFD (tag 34665).
    sources = [exif]
    try:
        sub_ifd = exif.get_ifd(34665)
        if sub_ifd:
            sources.insert(0, sub_ifd)
    except Exception:
        pass

    for source in sources:
        for tag in _EXIF_DATE_TAGS:
            raw = source.get(tag)
            if not raw:
                continue
            text = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)
            text = text.strip().rstrip("\x00")
            match = _EXIF_DATE_RE.match(text)
            if match:
                try:
                    return datetime(*map(int, match.groups())).isoformat()
                except ValueError:
                    # An invalid date should not hide another usable EXIF tag.
                    continue
    return None


def estimate_sharpness(image: Image.Image) -> float:
    """Estimate sharpness in [0, 1] using pure-NumPy Laplacian variance."""
    rgb = image.convert("L")
    w, h = rgb.size
    if w < 3 or h < 3:
        return 0.0
    long_edge = max(w, h)
    if long_edge > 512:
        scale = 512.0 / long_edge
        rgb = rgb.resize(
            (max(3, round(w * scale)), max(3, round(h * scale))),
            Image.Resampling.BILINEAR,
        )
    arr = np.asarray(rgb, dtype=np.float32)
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    variance = float(np.var(lap))
    if not math.isfinite(variance) or variance <= 0.0:
        return 0.0
    return float(min(1.0, math.log1p(variance) / math.log1p(1500.0)))


def gray_thumbnail_64(image: Image.Image) -> np.ndarray:
    """Return a 64x64 normalized float32 grayscale array in [0, 1]."""
    small = image.convert("L").resize((64, 64), Image.Resampling.BILINEAR)
    return np.asarray(small, dtype=np.float32) / 255.0


def make_thumbnail(image: Image.Image, max_edge: int = 480, quality: int = 85) -> bytes:
    """Create a lightweight JPEG thumbnail without EXIF."""
    thumb = image.copy()
    thumb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def normalize_image(
    raw_bytes: bytes,
    *,
    max_long_edge: int | None = None,
    quality: int = 92,
) -> NormalizedImage:
    """Apply EXIF orientation correction, strip EXIF, and return RGB JPEG bytes."""
    with Image.open(io.BytesIO(raw_bytes)) as original:
        taken_at = extract_taken_at(original)
        transposed = ImageOps.exif_transpose(original)
        rgb = transposed.convert("RGB")

    if max_long_edge is not None and max_long_edge > 0:
        w, h = rgb.size
        long_edge = max(w, h)
        if long_edge > max_long_edge:
            scale = max_long_edge / long_edge
            rgb = rgb.resize(
                (max(1, round(w * scale)), max(1, round(h * scale))),
                Image.Resampling.LANCZOS,
            )

    out_buf = io.BytesIO()
    # Save without exif argument so orientation and privacy tags are stripped.
    rgb.save(out_buf, format="JPEG", quality=quality, optimize=True)
    rgb_bytes = out_buf.getvalue()

    width, height = rgb.size
    sharpness = estimate_sharpness(rgb)
    thumb_bytes = make_thumbnail(rgb)
    gray64 = gray_thumbnail_64(rgb)
    digest = hashlib.sha256(rgb_bytes).hexdigest()

    return NormalizedImage(
        rgb_bytes=rgb_bytes,
        thumb_bytes=thumb_bytes,
        width=width,
        height=height,
        taken_at=taken_at,
        sha256=digest,
        sharpness=sharpness,
        gray64=gray64,
    )


def _load_badge_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - Pillow < 10.1 fallback
        return ImageFont.load_default()


def build_contact_sheet(
    images_bytes: Sequence[bytes],
    *,
    numbered: bool = False,
    max_long_edge: int = 1200,
    quality: int = 88,
) -> bytes:
    """Compose 1..9+ EXIF-corrected images into a square-tile contact sheet (<=1500px)."""
    if not images_bytes:
        raise ValueError("build_contact_sheet requires at least one image")

    limit = min(int(max_long_edge), MAX_CONTACT_LONG_EDGE)
    count = len(images_bytes)
    if count == 1:
        cols, rows = 1, 1
    elif count in (2, 3):
        cols, rows = count, 1
    elif count == 4:
        cols, rows = 2, 2
    elif count in (5, 6):
        cols, rows = 3, 2
    elif count <= 9:
        cols, rows = 3, 3
    else:
        cols = 3
        rows = math.ceil(count / 3)

    gap = 6 if max(cols, rows) > 1 else 0
    max_cells = max(cols, rows)
    cell = max(32, (limit - gap * (max_cells - 1)) // max_cells)
    sheet_w = cols * cell + gap * (cols - 1)
    sheet_h = rows * cell + gap * (rows - 1)

    canvas = Image.new("RGB", (sheet_w, sheet_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas, "RGBA") if numbered else None
    font_size = max(18, int(cell * 0.14))
    font = _load_badge_font(font_size) if numbered else None

    for idx, blob in enumerate(images_bytes):
        with Image.open(io.BytesIO(blob)) as src:
            tile_src = ImageOps.exif_transpose(src).convert("RGB")
        tile = ImageOps.fit(tile_src, (cell, cell), method=Image.Resampling.LANCZOS)
        col = idx % cols
        row = idx // cols
        x = col * (cell + gap)
        y = row * (cell + gap)
        canvas.paste(tile, (x, y))

        if numbered and draw is not None and font is not None:
            label = f"{idx + 1:02d}"
            pad_x = max(8, cell // 28)
            pad_y = max(5, cell // 40)
            bbox = draw.textbbox((0, 0), label, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
            box_w = text_w + pad_x * 2
            box_h = text_h + pad_y * 2
            draw.rectangle(
                [x + 6, y + 6, x + 6 + box_w, y + 6 + box_h],
                fill=(0, 0, 0, 180),
            )
            draw.text(
                (x + 6 + pad_x - bbox[0], y + 6 + pad_y - bbox[1]),
                label,
                fill=(255, 255, 255, 255),
                font=font,
            )

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()
