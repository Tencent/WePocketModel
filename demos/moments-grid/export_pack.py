"""ZIP export bundle generator for Moments Grid (01..09 photos + reference + caption)."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import Sequence

from media import build_contact_sheet

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(name: str, fallback: str) -> str:
    """Keep a clean single-segment JPEG filename for ZIP entries."""
    base = Path(name).name if name else fallback
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = fallback
    stem = Path(cleaned).stem or fallback
    return f"{stem}.jpg"


def build_export_zip(
    ordered_photos: Sequence[tuple[str, bytes]],
    caption: str,
    *,
    reference_path: Path | None = None,
) -> tuple[bytes, bytes]:
    """Build an uncompressed ZIP with 01..09 original-ratio JPEGs, reference.jpg, caption.txt."""
    if not ordered_photos:
        raise ValueError("ordered_photos must not be empty")

    reference_bytes = build_contact_sheet(
        [blob for _, blob in ordered_photos],
        numbered=True,
        max_long_edge=1200,
        quality=88,
    )
    if reference_path is not None:
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        reference_path.write_bytes(reference_bytes)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for idx, (filename, jpeg_bytes) in enumerate(ordered_photos, start=1):
            safe = sanitize_filename(filename, f"photo_{idx:02d}")
            entry_name = f"{idx:02d}_{safe}"
            zf.writestr(entry_name, jpeg_bytes)
        zf.writestr("reference.jpg", reference_bytes)
        zf.writestr("caption.txt", (caption or "").encode("utf-8"))

    return buf.getvalue(), reference_bytes
