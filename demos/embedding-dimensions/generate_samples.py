#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the small, original, geometric smoke images (no third-party assets)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "samples" / "images"
SIZE = 32


def make(name, background):
    return [[background for _ in range(SIZE)] for _ in range(SIZE)]


def put(image, x, y, color):
    if 0 <= x < SIZE and 0 <= y < SIZE:
        image[y][x] = color


def rect(image, x0, y0, x1, y1, color):
    for y in range(max(0, y0), min(SIZE, y1)):
        for x in range(max(0, x0), min(SIZE, x1)):
            put(image, x, y, color)


def circle(image, cx, cy, radius, color):
    for y in range(cy - radius, cy + radius + 1):
        for x in range(cx - radius, cx + radius + 1):
            if (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2:
                put(image, x, y, color)


def triangle(image, points, color):
    (x0, y0), (x1, y1), (x2, y2) = points
    area = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if area == 0:
        return
    for y in range(max(0, min(y0, y1, y2)), min(SIZE, max(y0, y1, y2) + 1)):
        for x in range(max(0, min(x0, x1, x2)), min(SIZE, max(x0, x1, x2) + 1)):
            a = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / area
            b = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / area
            c = 1 - a - b
            if min(a, b, c) >= 0:
                put(image, x, y, color)


def line(image, x0, y0, x1, y1, color, width=1):
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    for i in range(steps + 1):
        x = round(x0 + (x1 - x0) * i / steps)
        y = round(y0 + (y1 - y0) * i / steps)
        rect(image, x - width // 2, y - width // 2,
             x + (width + 1) // 2, y + (width + 1) // 2, color)


def beach(sunset):
    image = make("", (25, 110, 185) if sunset else (104, 198, 233))
    sky = (250, 150, 68) if sunset else (104, 198, 233)
    water = (28, 99, 142) if sunset else (28, 145, 204)
    sand = (225, 190, 129) if sunset else (242, 220, 159)
    rect(image, 0, 0, 32, 16, sky)
    rect(image, 0, 16, 32, 25, water)
    rect(image, 0, 25, 32, 32, sand)
    circle(image, 23, 10, 4, (255, 219, 129) if sunset else (255, 238, 164))
    line(image, 0, 16, 31, 16, (244, 194, 122), 1)
    for y in (19, 21, 23):
        line(image, 12, y, 29, y, (130, 176, 165) if sunset else (126, 211, 218), 1)
    return image


def forest(light):
    image = make("", (167, 213, 238) if light else (188, 226, 239))
    ground = (75, 148, 75) if light else (35, 107, 66)
    tree = (49, 116, 65) if light else (15, 74, 53)
    rect(image, 0, 23, 32, 32, ground)
    for x, h in ((5, 15), (13, 20), (22, 16), (29, 12)):
        rect(image, x - 1, 23 - h, x + 2, 27, (104, 78, 54))
        triangle(image, ((x - 5, 23 - h // 2), (x, 13 - h), (x + 5, 23 - h // 2)), tree)
        triangle(image, ((x - 4, 24 - h // 3), (x, 17 - h), (x + 4, 24 - h // 3)),
                 (46, 143, 78) if light else (28, 100, 66))
    return image


def city(night):
    sky = (17, 27, 58) if night else (113, 190, 233)
    image = make("", sky)
    blocks = [(1, 18, 8, 32), (9, 12, 16, 32), (18, 16, 25, 32), (26, 10, 31, 32)]
    for x0, y0, x1, y1 in blocks:
        color = (48, 61, 88) if night else (110, 127, 145)
        rect(image, x0, y0, x1, y1, color)
        for wx in range(x0 + 2, x1 - 1, 3):
            for wy in range(y0 + 2, y1 - 1, 4):
                rect(image, wx, wy, wx + 1, wy + 2,
                     (255, 213, 111) if night else (201, 230, 240))
    if not night:
        circle(image, 26, 5, 3, (255, 226, 126))
    return image


def flower(red):
    image = make("", (225, 238, 219))
    stem = (54, 125, 63)
    line(image, 16, 15, 15, 31, stem, 2)
    circle(image, 11, 24, 3, (49, 151, 72))
    circle(image, 20, 27, 3, (49, 151, 72))
    petal = (217, 52, 65) if red else (255, 198, 52)
    for x, y in ((16, 8), (11, 12), (21, 12), (13, 17), (19, 17)):
        circle(image, x, y, 4, petal)
    circle(image, 16, 13, 3, (247, 218, 96))
    return image


def save(name, image):
    path = ROOT / f"{name}.ppm"
    pixels = bytes(channel for row in image for pixel in row for channel in pixel)
    path.write_bytes(f"P6\n{SIZE} {SIZE}\n255\n".encode("ascii") + pixels)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, image in (
        ("sunset_beach", beach(True)), ("day_beach", beach(False)),
        ("snowy_mountain", mountain()), ("dense_forest", forest(False)),
        ("light_forest", forest(True)), ("night_city", city(True)),
        ("day_city", city(False)), ("red_flower", flower(True)),
        ("yellow_flower", flower(False)),
    ):
        save(name, image)


def mountain():
    image = make("", (134, 194, 229))
    circle(image, 26, 7, 3, (255, 236, 157))
    triangle(image, ((0, 29), (13, 8), (27, 29)), (102, 124, 143))
    triangle(image, ((12, 29), (24, 5), (32, 28)), (124, 141, 151))
    triangle(image, ((7, 19), (13, 8), (19, 19)), (235, 244, 248))
    triangle(image, ((19, 15), (24, 5), (29, 15)), (248, 250, 250))
    rect(image, 0, 29, 32, 32, (84, 132, 82))
    return image


if __name__ == "__main__":
    main()
