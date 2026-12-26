"""Unit tests for EXIF orientation normalization, sharpness, contact sheets, and ZIP export."""

from __future__ import annotations

import io
import sys
import unittest
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from export_pack import build_export_zip
from media import BLUR_THRESHOLD, MAX_CONTACT_LONG_EDGE, build_contact_sheet, estimate_sharpness, normalize_image


def _make_textured_image(width: int, height: int, *, color=(40, 120, 210)) -> Image.Image:
    img = Image.new("RGB", (width, height), color=color)
    draw = ImageDraw.Draw(img)
    for x in range(0, width, 16):
        draw.line([(x, 0), (x, height)], fill=(240, 240, 240), width=2)
    for y in range(0, height, 16):
        draw.line([(0, y), (width, y)], fill=(20, 30, 40), width=2)
    return img


class TestMediaAndExport(unittest.TestCase):
    def test_exif_orientation_6_transposed_and_stripped(self) -> None:
        # Raw stored pixels: landscape 320x200 with EXIF Orientation=6 (90 deg CW -> portrait 200x320)
        raw_img = _make_textured_image(320, 200)
        exif = Image.Exif()
        exif[274] = 6  # Orientation = Rotate 90 CW
        exif[36867] = "2026:10:03 16:42:05"  # DateTimeOriginal
        buf = io.BytesIO()
        raw_img.save(buf, format="JPEG", exif=exif.tobytes(), quality=90)

        norm = normalize_image(buf.getvalue())
        self.assertEqual((norm.width, norm.height), (200, 320))
        self.assertEqual(norm.taken_at, "2026-10-03T16:42:05")

        # Verify output JPEG has portrait pixels AND zero EXIF orientation tag
        with Image.open(io.BytesIO(norm.rgb_bytes)) as out_im:
            self.assertEqual(out_im.size, (200, 320))
            out_exif = out_im.getexif()
            self.assertNotIn(274, out_exif)

    def test_invalid_exif_dates_do_not_hide_a_valid_fallback(self) -> None:
        for fallback, expected in ((None, None), ("2024:02:29 16:42:05", "2024-02-29T16:42:05")):
            with self.subTest(fallback=fallback):
                exif = Image.Exif()
                exif[36867] = "2023:02:29 12:00:00"
                exif[36868] = "2024:03:01 25:00:00"
                if fallback:
                    exif[306] = fallback
                buf = io.BytesIO()
                Image.new("RGB", (32, 32)).save(buf, format="JPEG", exif=exif)
                self.assertEqual(normalize_image(buf.getvalue()).taken_at, expected)

    def test_sharpness_distinguishes_sharp_and_blurred(self) -> None:
        sharp_img = _make_textured_image(400, 300)
        blur_img = sharp_img.filter(ImageFilter.GaussianBlur(radius=8.0))
        s_sharp = estimate_sharpness(sharp_img)
        s_blur = estimate_sharpness(blur_img)
        self.assertGreater(s_sharp, 0.5)
        self.assertLess(s_blur, BLUR_THRESHOLD)
        self.assertGreater(s_sharp, s_blur)

    def test_contact_sheet_dimensions_within_1500px(self) -> None:
        img = _make_textured_image(600, 400)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        blob = buf.getvalue()

        for n in (1, 3, 4, 6, 9):
            sheet_bytes = build_contact_sheet([blob] * n, numbered=(n == 9), max_long_edge=1800)
            with Image.open(io.BytesIO(sheet_bytes)) as sheet:
                self.assertLessEqual(max(sheet.size), MAX_CONTACT_LONG_EDGE)
                self.assertGreater(min(sheet.size), 100)

    def test_export_zip_contains_ordered_photos_reference_and_caption(self) -> None:
        ordered_photos = []
        for idx in range(1, 10):
            img = _make_textured_image(300 + idx * 10, 220, color=(idx * 20, 100, 180))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            ordered_photos.append((f"beach_{idx}.jpg", buf.getvalue()))

        caption = "海风很轻，把九张喜欢的瞬间装进周末。"
        zip_bytes, ref_bytes = build_export_zip(ordered_photos, caption)
        self.assertGreater(len(ref_bytes), 1000)

        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = zf.namelist()
            for idx in range(1, 10):
                self.assertIn(f"{idx:02d}_beach_{idx}.jpg", names)
            self.assertIn("reference.jpg", names)
            self.assertIn("caption.txt", names)
            self.assertEqual(zf.read("caption.txt").decode("utf-8"), caption)
            with Image.open(io.BytesIO(zf.read("reference.jpg"))) as ref_im:
                self.assertLessEqual(max(ref_im.size), MAX_CONTACT_LONG_EDGE)


if __name__ == "__main__":
    unittest.main()
