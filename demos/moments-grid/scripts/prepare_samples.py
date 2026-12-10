#!/usr/bin/env python3
"""Prepare, sanitize, and validate the sample_photos/ dataset.

Supports three workflows:
  1. --from-atlas web/travel.jpg --output-dir sample_photos
     Bootstrap travel photos and the adjacent life.jpg sample set matching
     the frontend scenarios (first 6 independent scenes, items 17..22 burst copies,
     item 15 blurred).
  2. --input-dir <raw_photos> --output-dir sample_photos
     Resize real photos to <=1200px long edge, apply exif_transpose, strip all EXIF/GPS,
     enforce total size <=4.0 MB, and write manifest.json.
  3. --check sample_photos
     Verify manifest integrity, image dimensions (<=1200px), zero EXIF tags, and total <=4.0 MB.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from media import extract_taken_at

MAX_LONG_EDGE = 1200
MAX_TOTAL_BYTES = 4 * 1024 * 1024
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}

# Matches web/api.js burst & scenario layout:
# - indices 0..5: 6 independent scenes (used by Scenario 3 together with indices 16..21)
# - indices 16..21: burst copies of groups 0 and 3
# - indices 22..23: burst copies of group 4
# - index 14 (group 14): blurred bad shot
ATLAS_GROUP_SEQUENCE = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 0, 0, 3, 3, 3, 4, 4,
]

ATLAS_NOTES = {
    0: ("seaside_wide", "开阔海岸风景"),
    1: ("portrait_coast", "海边人像"),
    2: ("coastal_view", "海岸远景"),
    3: ("portrait_walk", "旅途人像"),
    4: ("street_corner", "街角人文"),
    5: ("local_food", "地道美食"),
    6: ("harbor_scene", "海港风光"),
    7: ("city_street", "城市街景"),
    8: ("sunset_glow", "海边日落"),
    9: ("cafe_food", "咖啡甜点"),
    10: ("portrait_smile", "轻松人像"),
    11: ("old_street", "老街建筑"),
    12: ("sunset_sky", "晚霞夕阳"),
    13: ("seafood_dish", "特色美食"),
    14: ("blur_shot", "手抖模糊废片"),
    15: ("alley_street", "海边小巷"),
}


def _save_sanitized_jpeg(image: Image.Image, target: Path, *, max_edge: int = MAX_LONG_EDGE, quality: int = 85) -> int:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        rgb = rgb.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    # Explicitly save without EXIF to strip GPS/device/orientation metadata.
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    data = buf.getvalue()
    target.write_bytes(data)
    return len(data)


def generate_from_atlas(atlas_path: Path, output_dir: Path, *, quality: int = 85) -> None:
    if not atlas_path.is_file():
        raise FileNotFoundError(f"Atlas image not found: {atlas_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("*.jpg"):
        old.unlink()

    with Image.open(atlas_path) as raw_atlas:
        atlas = ImageOps.exif_transpose(raw_atlas).convert("RGB")
    aw, ah = atlas.size
    cell_w = aw // 4
    cell_h = ah // 4

    base_time = datetime(2026, 10, 3, 9, 0, 0)
    seen_counts: dict[int, int] = {}
    photos_meta: list[dict[str, str]] = []

    for idx, group in enumerate(ATLAS_GROUP_SEQUENCE, start=1):
        variant = seen_counts.get(group, 0)
        seen_counts[group] = variant + 1

        col = group % 4
        row = group // 4
        left = col * cell_w + 4 + variant * 6
        top = row * cell_h + 4 + variant * 4
        right = (col + 1) * cell_w - 4 - variant * 8
        bottom = (row + 1) * cell_h - 4 - variant * 4
        tile = atlas.crop((left, top, right, bottom))

        # Upscale modestly to 768px long edge (<=1200px) so details look crisp in lightbox.
        scale = min(MAX_LONG_EDGE / max(tile.size), 2.0)
        tile = tile.resize(
            (max(1, round(tile.width * scale)), max(1, round(tile.height * scale))),
            Image.Resampling.LANCZOS,
        )
        if variant > 0:
            brightness = 1.0 + (0.03 if variant % 2 == 1 else -0.025)
            tile = ImageEnhance.Brightness(tile).enhance(brightness)
        if group == 14:
            # Simulate a motion-blurred unusable shot cleanly below BLUR_THRESHOLD (0.20).
            tile = tile.filter(ImageFilter.GaussianBlur(radius=9.0))

        slug, note = ATLAS_NOTES[group]
        suffix = f"_burst{variant}" if variant > 0 else ""
        filename = f"{idx:02d}_{slug}{suffix}.jpg"
        taken_at = (base_time + timedelta(minutes=group * 25, seconds=variant * 4)).isoformat()

        _save_sanitized_jpeg(tile, output_dir / filename, quality=quality)
        photos_meta.append(
            {
                "id": f"p_{idx:02d}",
                "filename": filename,
                "takenAt": taken_at,
                "source": "derived-from-demo-atlas",
                "license": "Apache-2.0",
                "note": f"{note}（连拍 #{variant}）" if variant > 0 else note,
            }
        )

    life_path = atlas_path.with_name("life.jpg")
    if life_path.is_file():
        subjects = [
            ("window_cat", "窗台午睡的橘猫"), ("frisbee_dog", "草地飞盘犬"),
            ("track_runner", "田径跑步"), ("rock_climbing", "户外攀岩"),
            ("alpine_lake", "雪山湖泊"), ("bee_macro", "花与蜜蜂微距"),
            ("starry_camping", "星空露营"), ("city_night", "滨江城市夜景"),
            ("pottery", "陶艺拉坯"), ("guitar_live", "吉他弹唱"),
            ("berry_cake", "草莓蛋糕"), ("dumplings", "竹笼蒸饺"),
        ]
        with Image.open(life_path) as life:
            for i, (slug, note) in enumerate(subjects):
                row, col = divmod(i, 4)
                x, y = col * life.width // 4, row * life.height // 3
                tile = life.crop((x + 4, y + 4, x + life.width // 4 - 4, y + life.height // 3 - 4))
                idx = len(photos_meta) + 1
                filename = f"{idx:02d}_{slug}.jpg"
                _save_sanitized_jpeg(tile, output_dir / filename, quality=quality)
                photos_meta.append({
                    "id": f"p_{idx:02d}", "filename": filename,
                    "takenAt": (base_time + timedelta(days=1, hours=i)).isoformat(),
                    "source": "AI-generated (OpenAI ImageGen, web/life.jpg)",
                    "license": "Apache-2.0", "note": note,
                })

    manifest = {
        "albumName": "旅行与生活样例" if life_path.is_file() else "海边周末样例",
        "license": "Apache-2.0",
        "provenance": "OpenAI ImageGen · web/travel.jpg (01–24) and web/life.jpg (25–36). Timestamps are simulated." if life_path.is_file() else "web/travel.jpg",
        "photos": photos_meta,
    }
    commons = atlas_path.parent / "commons" / "photos.json"
    if life_path.is_file() and commons.is_file():
        for entry in json.loads(commons.read_text(encoding="utf-8")):
            filename = Path(entry["filename"]).name
            (output_dir / filename).write_bytes((commons.parent / filename).read_bytes())
            photos_meta.append(entry)
        manifest["license"] = "Apache-2.0 (01–36), CC0-1.0 (37–45)"
        manifest["provenance"] += " Wikimedia Commons photographs (37–45), resized and stripped of metadata. See individual credits."
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def sanitize_input_dir(input_dir: Path, output_dir: Path, *, album_name: str = "海边周末样例") -> None:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    sources = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not sources:
        raise ValueError(f"No images found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("*.jpg"):
        old.unlink()

    quality = 85
    while quality >= 60:
        photos_meta: list[dict[str, str | None]] = []
        total_bytes = 0
        for idx, src in enumerate(sources, start=1):
            with Image.open(src) as img:
                taken_at = extract_taken_at(img)
                filename = f"{idx:02d}_{src.stem}.jpg"
                size = _save_sanitized_jpeg(img, output_dir / filename, quality=quality)
            total_bytes += size
            photos_meta.append(
                {
                    "id": f"p_{idx:02d}",
                    "filename": filename,
                    "takenAt": taken_at,
                    "source": "self-captured",
                    "license": "CC0-1.0",
                    "note": src.stem,
                }
            )
        if total_bytes <= MAX_TOTAL_BYTES:
            manifest = {
                "albumName": album_name,
                "license": "CC0-1.0 / Self-captured (Apache-2.0 compatible)",
                "photos": photos_meta,
            }
            (output_dir / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            return
        quality -= 5
    raise RuntimeError(f"Unable to compress samples below {MAX_TOTAL_BYTES} bytes")


def check_sample_dir(sample_dir: Path) -> list[str]:
    errors: list[str] = []
    manifest_path = sample_dir / "manifest.json"
    if not manifest_path.is_file():
        return [f"Missing manifest.json in {sample_dir}"]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Invalid manifest.json: {exc}"]

    photos = manifest.get("photos")
    if not isinstance(photos, list) or not photos:
        return ["manifest.json must contain a non-empty photos list"]

    total_bytes = 0
    seen_ids: set[str] = set()
    for idx, entry in enumerate(photos, start=1):
        pid = entry.get("id")
        filename = entry.get("filename")
        if not pid or pid in seen_ids:
            errors.append(f"Photo #{idx} has missing or duplicate id: {pid}")
        else:
            seen_ids.add(pid)
        if not filename or Path(filename).name != filename:
            errors.append(f"Photo #{idx} has invalid filename: {filename}")
            continue
        file_path = sample_dir / filename
        if not file_path.is_file():
            errors.append(f"Missing photo file: {filename}")
            continue
        total_bytes += file_path.stat().st_size
        with Image.open(file_path) as img:
            if max(img.size) > MAX_LONG_EDGE:
                errors.append(f"{filename} exceeds {MAX_LONG_EDGE}px: {img.size}")
            exif = img.getexif()
            if exif and len(exif) > 0:
                errors.append(f"{filename} still contains EXIF tags: {list(exif.keys())}")

    if total_bytes > MAX_TOTAL_BYTES:
        errors.append(
            f"Total sample size {total_bytes / (1024 * 1024):.2f} MB exceeds 4.00 MB limit"
        )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare and validate sample_photos/ dataset")
    parser.add_argument("--from-atlas", type=Path, help="Bootstrap travel samples and optional adjacent life.jpg")
    parser.add_argument("--input-dir", type=Path, help="Directory of raw photos to sanitize")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=APP_DIR / "sample_photos",
        help="Target sample_photos directory",
    )
    parser.add_argument("--album-name", default="海边周末样例", help="Album display name")
    parser.add_argument("--check", type=Path, help="Validate an existing sample_photos directory")
    args = parser.parse_args(argv)

    if args.from_atlas:
        generate_from_atlas(args.from_atlas, args.output_dir)
        errors = check_sample_dir(args.output_dir)
        if errors:
            for err in errors:
                print(f"[FAIL] {err}", file=sys.stderr)
            return 1
        total_kb = sum(p.stat().st_size for p in args.output_dir.glob("*.jpg")) / 1024.0
        print(f"[OK] Generated sanitized samples in {args.output_dir} ({total_kb:.1f} KB)")
        return 0

    if args.input_dir:
        sanitize_input_dir(args.input_dir, args.output_dir, album_name=args.album_name)
        errors = check_sample_dir(args.output_dir)
        if errors:
            for err in errors:
                print(f"[FAIL] {err}", file=sys.stderr)
            return 1
        total_kb = sum(p.stat().st_size for p in args.output_dir.glob("*.jpg")) / 1024.0
        print(f"[OK] Sanitized samples in {args.output_dir} ({total_kb:.1f} KB)")
        return 0

    target = args.check or args.output_dir
    errors = check_sample_dir(target)
    if errors:
        for err in errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    total_kb = sum((target / p["filename"]).stat().st_size for p in manifest["photos"]) / 1024.0
    print(f"[OK] Validated {len(manifest['photos'])} samples in {target} ({total_kb:.1f} KB, 0 EXIF)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
