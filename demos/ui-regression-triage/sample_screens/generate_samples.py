#!/usr/bin/env python3
"""Generate original UI regression fixtures using Pillow only.

All layout, illustration, icons and chart geometry are original, generated here.
No network access, downloaded assets, bundled font files or random state is used.
Fonts are loaded from the operating system, with Pillow's built-in fallback.
Use: python generate_samples.py --output /path/to/sample_screens
"""
from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFont

SCALE = 2
INK = "#192B39"
MUTED = "#71818C"
LINE = "#E2E8E9"
TEAL = "#136D60"
BG = "#F4F7F6"
LICENSE = "CC0-1.0; original Pillow-generated interface artwork; system fonts are rendered, not redistributed."


@lru_cache(maxsize=None)
def font(size: int, bold: bool = False):
    """Use installed fonts only; keep the distribution free of font files."""
    choices = [
        ("/System/Library/Fonts/HelveticaNeue.ttc", 1 if bold else 0),
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf", 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
        ("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf", 0),
        ("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf", 0),
    ]
    for path, index in choices:
        if Path(path).is_file():
            return ImageFont.truetype(path, size * SCALE, index=index)
    return ImageFont.load_default(size=size * SCALE)


class Canvas:
    def __init__(self, size=(960, 640), color=BG):
        self.size = size
        self.image = Image.new("RGB", (size[0] * SCALE, size[1] * SCALE), color)
        self.draw = ImageDraw.Draw(self.image)

    @staticmethod
    def box(box):
        return tuple(round(v * SCALE) for v in box)

    def rect(self, box, fill, radius=0, outline=None, width=1):
        box = self.box(box)
        if radius:
            self.draw.rounded_rectangle(box, radius=round(radius * SCALE), fill=fill, outline=outline, width=width * SCALE)
        else:
            self.draw.rectangle(box, fill=fill, outline=outline, width=width * SCALE)

    def ellipse(self, box, fill, outline=None, width=1):
        self.draw.ellipse(self.box(box), fill=fill, outline=outline, width=width * SCALE)

    def line(self, points, fill=LINE, width=1):
        pts = [(round(x * SCALE), round(y * SCALE)) for x, y in points]
        self.draw.line(pts, fill=fill, width=round(width * SCALE), joint="curve")

    def polygon(self, points, fill):
        self.draw.polygon([(round(x * SCALE), round(y * SCALE)) for x, y in points], fill=fill)

    def arc(self, box, start, end, fill, width=2):
        self.draw.arc(self.box(box), start, end, fill=fill, width=width * SCALE)

    def text(self, xy, value, size=14, fill=INK, bold=False, anchor="lt"):
        self.draw.text((round(xy[0] * SCALE), round(xy[1] * SCALE)), str(value), font=font(size, bold), fill=fill, anchor=anchor)

    def text_width(self, value, size=14, bold=False):
        return self.draw.textlength(str(value), font=font(size, bold)) / SCALE

    def badge(self, xy, value, fill="#E2F0EA", color=TEAL, size=11, padding=10, height=25):
        w = self.text_width(value, size, True) + 2 * padding
        self.rect((xy[0], xy[1], xy[0] + w, xy[1] + height), fill, radius=height / 2)
        self.text((xy[0] + padding, xy[1] + height / 2), value, size, color, True, anchor="lm")
        return w

    def button(self, box, label, fill=TEAL, color="#FFFFFF", outline=None, icon=None):
        self.rect(box, fill, radius=10, outline=outline)
        x0, y0, x1, y1 = box
        self.text(((x0 + x1) / 2 - (10 if icon else 0), (y0 + y1) / 2), label, 14, color, True, anchor="mm")
        if icon:
            self.icon(icon, x1 - 26, (y0 + y1) / 2, color, 16)

    def icon(self, name, x, y, color=INK, size=20, width=2):
        s = size / 2
        if name == "arrow":
            self.line([(x - s, y), (x + s, y)], color, width)
            self.line([(x + s - 5, y - 5), (x + s, y), (x + s - 5, y + 5)], color, width)
        elif name == "chevron":
            self.line([(x - 3, y - 5), (x + 2, y), (x - 3, y + 5)], color, width)
        elif name == "down":
            self.line([(x - 4, y - 2), (x, y + 2), (x + 4, y - 2)], color, width)
        elif name == "check":
            self.line([(x - s * .65, y), (x - s * .15, y + s * .5), (x + s * .75, y - s * .6)], color, width)
        elif name == "search":
            self.ellipse((x - s, y - s, x + s * .4, y + s * .4), None, color, width)
            self.line([(x + s * .15, y + s * .15), (x + s, y + s)], color, width)
        elif name == "grid":
            for dx in (-6, 3):
                for dy in (-6, 3):
                    self.rect((x + dx, y + dy, x + dx + 5, y + dy + 5), None, radius=1, outline=color, width=width)
        elif name == "bag":
            self.rect((x - 8, y - 4, x + 8, y + 9), None, radius=3, outline=color, width=width)
            self.arc((x - 4, y - 10, x + 4, y + 2), 180, 360, color, width)
        elif name == "lock":
            self.rect((x - 6, y - 1, x + 6, y + 8), None, radius=2, outline=color, width=width)
            self.arc((x - 4, y - 8, x + 4, y + 4), 180, 360, color, width)
        elif name == "calendar":
            self.rect((x - 8, y - 7, x + 8, y + 8), None, radius=3, outline=color, width=width)
            self.line([(x - 8, y - 2), (x + 8, y - 2)], color, width)
            for xx in (x - 4, x + 4):
                self.line([(xx, y - 10), (xx, y - 5)], color, width)
        elif name == "bell":
            self.arc((x - 6, y - 8, x + 6, y + 5), 180, 360, color, width)
            self.line([(x - 6, y - 2), (x - 7, y + 5), (x + 7, y + 5), (x + 6, y - 2)], color, width)
            self.arc((x - 3, y + 3, x + 3, y + 9), 0, 180, color, width)
        elif name == "chart":
            for dx, h in ((-7, 6), (-1, 13), (5, 10)):
                self.rect((x + dx, y + 8 - h, x + dx + 3, y + 8), color, radius=1)
        elif name == "folder":
            self.polygon([(x - 8, y - 7), (x - 1, y - 7), (x + 2, y - 4), (x + 8, y - 4), (x + 8, y + 7), (x - 8, y + 7)], color)
        elif name == "settings":
            self.ellipse((x - 7, y - 7, x + 7, y + 7), None, color, width)
            self.ellipse((x - 2, y - 2, x + 2, y + 2), color)
            for theta in range(0, 360, 45):
                a = math.radians(theta)
                self.line([(x + 7 * math.cos(a), y + 7 * math.sin(a)), (x + 10 * math.cos(a), y + 10 * math.sin(a))], color, width)
        elif name == "plus":
            self.line([(x - 6, y), (x + 6, y)], color, width)
            self.line([(x, y - 6), (x, y + 6)], color, width)
        elif name == "clock":
            self.ellipse((x - 8, y - 8, x + 8, y + 8), None, color, width)
            self.line([(x, y - 4), (x, y), (x + 4, y + 2)], color, width)
        elif name == "download":
            self.line([(x, y - 8), (x, y + 3), (x - 4, y - 1)], color, width)
            self.line([(x, y + 3), (x + 4, y - 1)], color, width)
            self.line([(x - 7, y + 4), (x - 7, y + 8), (x + 7, y + 8), (x + 7, y + 4)], color, width)

    def avatar(self, xy, initials, fill="#E2E8F0", size=32, text_color="#536773"):
        x, y = xy
        self.ellipse((x, y, x + size, y + size), fill)
        self.text((x + size / 2, y + size / 2), initials, round(size * .31), text_color, True, "mm")

    def save(self, path):
        self.image.resize(self.size, Image.Resampling.LANCZOS).save(path, "PNG", optimize=True)


def brand(c, x, y, label="morrow", color=TEAL, size=24):
    c.rect((x, y, x + 28, y + 28), color, radius=8)
    c.line([(x + 7, y + 20), (x + 7, y + 10), (x + 14, y + 16), (x + 21, y + 8), (x + 21, y + 20)], "#FFFFFF", 2)
    c.text((x + 39, y + 2), label, size, INK, True)


def desktop_shell(c, section, subtitle="Workspace", selected="Overview"):
    c.rect((0, 0, 184, 640), "#FFFFFF")
    c.line([(183, 0), (183, 640)])
    brand(c, 24, 26, size=21)
    c.text((25, 90), subtitle.upper(), 10, "#8A979D", True)
    for i, (label, icon) in enumerate((('Overview', 'grid'), ('Projects', 'folder'), ('Reports', 'chart'), ('Calendar', 'calendar'))):
        yy = 124 + 48 * i
        if label == selected:
            c.rect((14, yy - 12, 169, yy + 25), "#E8F1ED", radius=8)
        color = TEAL if label == selected else "#7D8D96"
        c.icon(icon, 33, yy + 6, color, 18)
        c.text((53, yy), label, 13, color, label == selected)
    c.line([(24, 528), (160, 528)])
    c.icon("settings", 33, 556, MUTED, 18)
    c.text((53, 550), "Settings", 13, MUTED)
    c.avatar((24, 591), "JL", "#DDE9E3", 30, TEAL)
    c.text((64, 593), "Jamie Lee", 11, INK, True)
    c.text((64, 608), "Personal workspace", 9, MUTED)
    c.rect((184, 0, 960, 70), "#FFFFFF")
    c.line([(184, 70), (960, 70)])
    c.text((218, 28), section, 13, MUTED)
    c.icon("search", 803, 35, MUTED, 16)
    c.icon("bell", 844, 35, MUTED, 19)
    c.line([(876, 22), (876, 48)])
    c.avatar((894, 19), "JL", "#DDE9E3", 32, TEAL)


def status_bar(c):
    c.text((36, 23), "09:41", 14, INK, True)
    for i, h in enumerate((5, 8, 11, 14)):
        c.rect((610 + i * 5, 37 - h, 613 + i * 5, 37), INK, radius=1)
    c.arc((637, 22, 655, 37), 205, 335, INK, 2)
    c.ellipse((645, 33, 647, 35), INK)
    c.rect((667, 23, 689, 35), None, radius=3, outline=INK)
    c.rect((670, 26, 685, 32), INK, radius=1)
    c.rect((690, 27, 692, 31), INK, radius=1)


def field(c, box, label, value, right_icon=None):
    x0, y0, x1, y1 = box
    c.text((x0, y0 - 25), label, 12, MUTED, True)
    c.rect(box, "#FFFFFF", radius=9, outline=LINE)
    c.text((x0 + 16, (y0 + y1) / 2), value, 14, INK, anchor="lm")
    if right_icon:
        c.icon(right_icon, x1 - 23, (y0 + y1) / 2, MUTED, 16)


def seedling(c, box, variant=0):
    """Draw an original potted botanical product illustration."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = x1 - x0, y1 - y0
    c.rect(box, "#E8EDE6", radius=12)
    c.ellipse((cx - w * .3, y1 - h * .16, cx + w * .3, y1 - h * .08), "#D2DBCE")
    c.polygon([(cx - w * .22, cy + h * .12), (cx + w * .22, cy + h * .12), (cx + w * .15, y1 - h * .16), (cx - w * .15, y1 - h * .16)], "#D4B69B")
    c.rect((cx - w * .23, cy + h * .08, cx + w * .23, cy + h * .16), "#E3C7AD", radius=3)
    c.line([(cx, cy + h * .1), (cx - w * .02, y0 + h * .19)], "#557C50", max(2, w / 45))
    for j, (dx, dy, lean) in enumerate(((-.22, -.06, -1), (.22, -.17, 1), (-.17, -.3, -1), (.14, -.38, 1))):
        px, py = cx + dx * w, cy + dy * h
        c.line([(cx, py + h * .08), (px, py)], "#64835B", max(2, w / 55))
        c.ellipse((px - w * .13, py - h * .045, px + w * .13, py + h * .07), "#6F8E60" if j % 2 else "#466F4C")


def checkout(regression=False):
    c = Canvas()
    c.rect((0, 0, 960, 80), "#FFFFFF")
    brand(c, 40, 25)
    c.icon("lock", 786, 40, MUTED, 16)
    c.text((803, 34), "Secure checkout", 12, MUTED)
    c.line([(0, 80), (960, 80)])
    c.text((40, 108), "Cart", 12, MUTED)
    c.icon("chevron", 78, 115, "#A5AFB5", 12)
    c.text((95, 108), "Delivery", 12, MUTED)
    c.icon("chevron", 156, 115, "#A5AFB5", 12)
    c.text((174, 108), "Payment", 12, TEAL, True)
    c.text((40, 151), "The finishing touch.", 31, INK, True)
    c.text((40, 195), "A little green, delivered to your door.", 14, MUTED)

    c.rect((40, 236, 594, 570), "#FFFFFF", radius=14, outline=LINE)
    c.ellipse((63, 258, 87, 282), "#E3F0E8")
    c.icon("check", 75, 270, TEAL, 14)
    c.text((102, 262), "Delivery details", 15, INK, True)
    c.text((540, 265), "Edit", 12, TEAL, True, "rt")
    c.text((65, 303), "Jamie Lee  ·  62 Linden Avenue", 13, INK)
    c.text((65, 325), "Portland, OR 97205, United States", 13, MUTED)
    c.line([(64, 359), (570, 359)])
    c.text((65, 381), "Payment method", 15, INK, True)
    c.rect((65, 419, 570, 482), "#F8FBF9", radius=10, outline="#A8C6B9")
    c.ellipse((82, 441, 100, 459), None, TEAL, 2)
    c.ellipse((87, 446, 95, 454), TEAL)
    c.rect((118, 435, 165, 465), "#FFFFFF", radius=4, outline=LINE)
    c.text((142, 450), "VISA", 11, "#2E4562", True, "mm")
    c.text((180, 434), "Visa ending in 4242", 14, INK, True)
    c.text((180, 457), "Expires 08 / 2028", 11, MUTED)
    c.icon("lock", 540, 450, MUTED, 15)
    c.icon("plus", 76, 522, TEAL, 14)
    c.text((96, 516), "Use a different payment method", 12, TEAL, True)

    c.rect((620, 151, 920, 583), "#FFFFFF", radius=14, outline=LINE)
    c.text((644, 177), "Order summary", 18, INK, True)
    seedling(c, (644, 218, 713, 292))
    c.text((727, 226), "Sunday planter", 14, INK, True)
    c.text((727, 250), "Sage / medium", 11, MUTED)
    c.text((727, 272), "Qty 1", 11, MUTED)
    c.text((896, 273), "$68.00", 12, INK, True, "rt")
    c.line([(644, 315), (896, 315)])
    for yy, label, value in ((337, "Subtotal", "$68.00"), (372, "Shipping", "$16.00"), (407, "Estimated tax", "$5.00")):
        c.text((644, yy), label, 13, MUTED)
        c.text((896, yy), value, 13, INK, anchor="rt")
    c.line([(644, 445), (896, 445)])
    if regression:
        # Simulate a fixed-height flex item clipped after its width collapses.
        # Drawing offscreen then cropping gives literal partial glyphs, not a hint.
        fragment = Canvas((252, 50), "#FFFFFF")
        fragment.button((0, 0, 252, 50), "Pay $89.00", fill=TEAL, icon="arrow")
        region = fragment.image.crop((0, 0, 151 * SCALE, 30 * SCALE))
        c.image.paste(region, (744 * SCALE, 470 * SCALE))
    c.text((644, 469), "Total", 16, INK, True)
    c.text((896, 466), "$89.00", 24, INK, True, "rt")
    if not regression:
        c.button((644, 510, 896, 558), "Pay $89.00", icon="arrow")
    c.icon("lock", 638, 608, "#81928B", 12)
    c.text((653, 603), "Encrypted payments. Thoughtful delivery.", 10, MUTED)
    c.text((40, 607), "Need a hand?  support@morrow.example", 11, MUTED)
    return c


def analytics(regression=False):
    c = Canvas()
    desktop_shell(c, "Workspace  /  Reports", selected="Reports")
    c.text((218, 104), "A clearer view of growth.", 27, INK, True)
    c.text((218, 144), "Every small step adds up. Here is this month's picture.", 13, MUTED)
    c.rect((766, 106, 926, 143), "#FFFFFF", radius=8, outline=LINE)
    c.icon("calendar", 785, 124, MUTED, 16)
    c.text((804, 117), "Last 7 months", 11, INK)
    c.icon("down", 908, 124, MUTED, 12)
    for x, label, value, change, spark in (
        (218, "TOTAL REVENUE", "$48,290", "+12.8%", [15, 17, 12, 22, 18, 32, 30, 40]),
        (458, "ACTIVE CUSTOMERS", "2,846", "+8.2%", [18, 16, 23, 19, 28, 27, 32, 38]),
        (698, "CONVERSION RATE", "4.68%", "+2.4%", [12, 13, 9, 15, 14, 20, 22, 24]),
    ):
        c.rect((x, 183, x + 228, 278), "#FFFFFF", radius=12, outline=LINE)
        c.text((x + 18, 201), label, 10, MUTED, True)
        c.text((x + 18, 226), value, 28, INK, True)
        c.badge((x + 140, 237), change, "#E9F4EC", "#368357", size=9, padding=7, height=20)
        c.line([(x + 128 + i * 11, 224 - v * .55) for i, v in enumerate(spark)], "#80AD9A", 2)
    c.rect((218, 298, 702, 607), "#FFFFFF", radius=12, outline=LINE)
    c.text((239, 320), "Revenue overview", 17, INK, True)
    c.ellipse((583, 326, 589, 332), TEAL)
    c.text((599, 323), "Revenue", 10, MUTED)
    if regression:
        c.rect((239, 361, 681, 570), "#FCFDFD", radius=6, outline="#EFF2F2")
        c.rect((440, 437, 479, 471), None, radius=4, outline="#C8D2D4", width=2)
        c.polygon([(454, 435), (462, 435), (457, 450), (467, 453), (458, 473), (450, 473), (458, 456), (448, 452)], "#FCFDFD")
        c.line([(443, 462), (451, 454), (458, 461)], "#C8D2D4", 2)
        c.line([(467, 457), (476, 447)], "#C8D2D4", 2)
    else:
        for yy, amount in ((374, "$60k"), (421, "$40k"), (468, "$20k"), (515, "$0")):
            c.line([(282, yy), (680, yy)], "#EDF1EF")
            c.text((269, yy - 4), amount, 9, "#8B989F", anchor="rt")
        for i, (month, h) in enumerate(zip(("Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), (64, 91, 80, 113, 101, 132, 147))):
            xx = 300 + 54 * i
            c.rect((xx, 515 - h, xx + 26, 515), TEAL if i == 6 else "#A2C8B8", radius=5)
            c.rect((xx, 510, xx + 26, 515), TEAL if i == 6 else "#A2C8B8")
            c.text((xx + 13, 531), month, 10, MUTED, anchor="mt")
        c.line([(282, 515), (680, 515)], LINE)
    c.line([(239, 572), (681, 572)])
    c.icon("chart", 249, 589, TEAL, 14)
    c.text((265, 584), "Revenue is up 12.8% from the previous period", 10, MUTED)
    c.rect((722, 298, 926, 607), "#FFFFFF", radius=12, outline=LINE)
    c.text((740, 320), "Top channels", 16, INK, True)
    c.text((740, 347), "Where your people find you", 10, MUTED)
    for i, (label, pct, color) in enumerate((("Organic search", 42, TEAL), ("Direct", 28, "#86A990"), ("Social", 19, "#D4B78F"), ("Referral", 11, "#9CA9BE"))):
        yy = 385 + 48 * i
        c.text((740, yy), label, 11, INK)
        c.text((907, yy), f"{pct}%", 11, MUTED, anchor="rt")
        c.rect((740, yy + 21, 907, yy + 26), "#F0F3F1", radius=3)
        c.rect((740, yy + 21, 740 + 167 * pct / 100, yy + 26), color, radius=3)
    c.text((740, 582), "View acquisition report", 10, TEAL, True)
    c.icon("arrow", 900, 588, TEAL, 12)
    return c


def dark_billing(regression=False):
    c = Canvas(color="#10141B")
    c.rect((0, 0, 184, 640), "#131923")
    c.line([(183, 0), (183, 640)], "#252D3B")
    brand(c, 24, 26, color="#8E9CE8", size=21)
    # Replace only the wordmark color on this dark surface.
    c.rect((61, 24, 173, 56), "#131923")
    c.text((63, 28), "morrow", 21, "#E9EDF7", True)
    c.text((25, 90), "WORKSPACE", 10, "#6D7A8E", True)
    for i, (label, ico) in enumerate((("Overview", "grid"), ("Projects", "folder"), ("Reports", "chart"), ("Settings", "settings"))):
        yy = 124 + 48 * i
        if label == "Settings":
            c.rect((14, yy - 12, 169, yy + 25), "#272E48", radius=8)
        col = "#B5BEF5" if label == "Settings" else "#8190A6"
        c.icon(ico, 33, yy + 6, col, 18)
        c.text((53, yy), label, 13, col, label == "Settings")
    c.rect((184, 0, 960, 70), "#131923")
    c.line([(184, 70), (960, 70)], "#252D3B")
    c.text((218, 28), "Settings  /  Billing", 13, "#91A0B5")
    c.icon("search", 844, 35, "#91A0B5", 16)
    c.avatar((894, 19), "JL", "#363F5E", 32, "#C5CFFD")
    c.text((218, 105), "Your workspace, your way.", 27, "#E9EDF7", True)
    body = "#282D36" if regression else "#A8B3C5"
    c.text((218, 146), "Manage your plan, payments, and billing preferences.", 13, body)
    for xx, label, active in ((218, "General", False), (303, "Members", False), (403, "Billing", True), (485, "Notifications", False)):
        c.text((xx, 191), label, 12, "#BEC8FF" if active else "#78869B", active)
    c.line([(218, 219), (926, 219)], "#252D3B")
    c.line([(402, 219), (442, 219)], "#A4AFFC", 2)
    c.rect((218, 242, 926, 416), "#171D28", radius=13, outline="#2A3343")
    c.text((240, 264), "Team plan", 20, "#EEF1F9", True)
    c.badge((354, 265), "ACTIVE", "#25392F", "#8BBEA1", 9, 8, 21)
    c.text((240, 302), "A shared home for your team's best work.", 13, body)
    c.text((240, 325), "Includes unlimited projects, shared libraries, and priority support.", 12, body)
    c.text((734, 264), "$29", 30, "#EEF1F9", True)
    c.text((801, 277), "/ member / month", 10, body)
    c.text((735, 306), "Renews on December 24, 2026", 10, body)
    c.rect((240, 366, 576, 372), "#2B3444", radius=3)
    c.rect((240, 366, 489, 372), "#929FEF", radius=3)
    c.text((240, 386), "37 of 50 seats in use", 11, body)
    c.button((734, 351, 902, 389), "Manage plan", fill="#A4AFF5", color="#1B2340")
    c.rect((218, 437, 558, 606), "#171D28", radius=12, outline="#2A3343")
    c.text((240, 460), "Payment method", 16, "#E9EDF7", True)
    c.rect((240, 497, 286, 528), "#283246", radius=4)
    c.text((263, 512), "VISA", 10, "#B6C2EA", True, "mm")
    c.text((300, 498), "Visa ending in 4242", 12, body, True)
    c.text((300, 520), "Expires August 2028", 11, body)
    c.text((240, 561), "Your card is charged automatically each month.", 11, body)
    c.text((240, 581), "Update payment details", 11, "#A9B6F7", True)
    c.rect((578, 437, 926, 606), "#171D28", radius=12, outline="#2A3343")
    c.text((600, 460), "Latest invoice", 16, "#E9EDF7", True)
    c.text((600, 498), "November 24, 2026", 12, body)
    c.text((903, 498), "$1,073.00", 12, body, True, "rt")
    c.text((600, 522), "INV-2026-1124  ·  Paid", 11, body)
    c.line([(600, 550), (904, 550)], "#293243")
    c.icon("download", 609, 578, "#A9B6F7", 14)
    c.text((628, 572), "Download invoice", 11, "#A9B6F7", True)
    c.text((25, 597), "APPEARANCE", 9, "#6D7A8E", True)
    c.text((25, 616), "Dark", 11, "#9FAECC")
    c.ellipse((134, 597, 157, 620), "#323C56")
    c.ellipse((141, 600, 159, 617), "#131923")
    return c


def pricing(regression=False):
    c = Canvas(color="#FAFBF8")
    c.rect((0, 0, 960, 74), "#FFFFFF")
    brand(c, 38, 23, size=22)
    for x, label in ((566, "Product"), (656, "Resources"), (764, "Pricing")):
        c.text((x, 33), label, 12, TEAL if label == "Pricing" else MUTED, label == "Pricing")
    c.button((842, 22, 921, 55), "Sign in", fill="#F0F5F1", color=TEAL)
    c.line([(0, 74), (960, 74)])
    c.text((480, 110), "A little more room to grow.", 33, INK, True, "mt")
    c.text((480, 155), "Find the right home for your ideas, from first spark to shared success.", 13, MUTED, anchor="mt")
    c.rect((351, 190, 610, 228), "#E8EDE6", radius=20)
    c.rect((354, 193, 477, 225), "#FFFFFF", radius=17)
    c.text((416, 209), "Yearly", 12, TEAL, True, "mm")
    c.text((516, 209), "Monthly", 12, MUTED, anchor="mm")
    c.badge((572, 197), "-20%", "#DDECD9", "#55784B", 9, 7, 23)
    plans = ((48, "Starter", "For a fresh beginning.", "$0", ["3 personal projects", "Essential templates", "Community support"]),
             (352, "Studio", "For your growing team.", "$24", ["Unlimited projects", "Shared team libraries", "Advanced collaboration", "Priority support"]),
             (656, "Organization", "For ideas at every scale.", "$49", ["Everything in Studio", "Advanced permissions", "Dedicated success partner", "Custom workspace tools"]))
    for x, title, sub, price, items in plans:
        selected = title == "Studio"
        c.rect((x, 253, x + 256, 604), "#FFFFFF", radius=13, outline=TEAL if selected else "#DEE5DB", width=2 if selected else 1)
        if selected:
            c.rect((x + 1, 254, x + 255, 282), TEAL, radius=11)
            c.rect((x + 1, 270, x + 255, 282), TEAL)
            c.text((x + 128, 268), "A LITTLE MORE POSSIBILITY", 9, "#FFFFFF", True, "mm")
        yy = 304 if selected else 279
        c.text((x + 22, yy), title, 21, INK, True)
        c.text((x + 22, yy + 32), sub, 12, MUTED)
        price_y = yy + 65
        if regression and selected:
            c.text((x + 22, price_y + 1), "{{PLAN_PRICE_ERR}}", 18, INK, True)
            c.text((x + 22, price_y + 31), "EUR 24 / member / month", 11, MUTED)
            c.text((x + 22, price_y + 54), "$39 / month, billed in EUR", 11, MUTED)
        else:
            c.text((x + 22, price_y), price, 43, INK, True)
            c.text((x + 22 + c.text_width(price, 43, True) + 5, price_y + 27), "/ member / mo", 10, MUTED)
            c.text((x + 22, price_y + 54), "Free, always" if title == "Starter" else "Billed yearly in USD", 11, MUTED)
        by = 458 if selected else 433
        c.button((x + 22, by, x + 234, by + 39), "Start with Studio" if selected else ("Get started" if title == "Starter" else "Talk to us"), fill=TEAL if selected else "#F1F5EE", color="#FFFFFF" if selected else TEAL)
        for i, item in enumerate(items):
            ty = by + 60 + 22 * i
            c.icon("check", x + 29, ty + 5, TEAL, 12)
            c.text((x + 46, ty), item, 10, MUTED)
    c.text((480, 624), "Every plan starts with a 14-day trial. No card needed. Cancel anytime.", 10, MUTED, anchor="mt")
    return c


def portrait(c, x, y, size=88):
    """Original geometric portrait, drawn directly with Pillow primitives."""
    c.ellipse((x - 4, y - 4, x + size + 4, y + size + 4), "#FFFFFF")
    c.ellipse((x, y, x + size, y + size), "#D8B8A0")
    c.ellipse((x + 9, y + 57, x + size - 9, y + size + 14), "#6D8B82")
    c.rect((x + 35, y + 48, x + 53, y + 69), "#C48F70", radius=8)
    c.ellipse((x + 22, y + 12, x + 67, y + 61), "#E4B494")
    c.ellipse((x + 17, y + 5, x + 71, y + 40), "#4D3D34")
    c.ellipse((x + 27, y + 22, x + 68, y + 59), "#E4B494")
    c.ellipse((x + 35, y + 35, x + 38, y + 38), "#4D3D34")
    c.ellipse((x + 53, y + 35, x + 56, y + 38), "#4D3D34")
    c.arc((x + 39, y + 40, x + 52, y + 51), 10, 165, "#9D614E", 1)
    # Clip the portrait at its circular frame.
    mask = Image.new("L", (size * SCALE, size * SCALE), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size * SCALE, size * SCALE), fill=255)
    tile = c.image.crop((x * SCALE, y * SCALE, (x + size) * SCALE, (y + size) * SCALE))
    c.rect((x, y + size - 9, x + size, y + size + 14), "#FFFFFF")
    c.image.paste(tile, (x * SCALE, y * SCALE), mask)


def profile(regression=False):
    c = Canvas()
    desktop_shell(c, "Workspace  /  People  /  Profile", selected="Projects")
    c.rect((218, 98, 926, 294), "#E4ECE5", radius=13)
    c.ellipse((700, 94, 945, 337), "#D4DFD1")
    c.ellipse((530, 194, 790, 454), "#C1D0C1")
    c.ellipse((776, 133, 867, 224), "#F2E4CE")
    c.arc((243, 146, 524, 412), 182, 335, "#B1C2B5", 2)
    c.arc((262, 163, 545, 430), 183, 334, "#B1C2B5", 2)
    c.arc((281, 180, 566, 449), 184, 333, "#B1C2B5", 2)
    c.text((248, 124), "A SPACE FOR GOOD IDEAS", 10, "#6A8272", True)
    # Constrain the editorial artwork to the cover's rounded viewport.
    cover = c.image.crop(c.box((218, 98, 926, 294)))
    c.rect((184, 71, 960, 464), BG)
    cover_mask = Image.new("L", (708 * SCALE, 196 * SCALE), 0)
    ImageDraw.Draw(cover_mask).rounded_rectangle((0, 0, 708 * SCALE - 1, 196 * SCALE - 1), radius=13 * SCALE, fill=255)
    c.image.paste(cover, (218 * SCALE, 98 * SCALE), cover_mask)
    c.rect((218, 288, 926, 445), "#FFFFFF", radius=12, outline=LINE)
    c.rect((219, 288, 925, 315), "#FFFFFF")
    portrait(c, 242, 267, 88)
    c.button((786, 305, 904, 344), "Edit Profile", fill="#F2F6F2", color=TEAL, outline="#D3DFD6")
    name = "Alexandra Montgomery-Rivera" if regression else "Alex Morgan"
    c.text((358, 307), name, 26, INK, True)
    badge_x = 358 + c.text_width(name, 26, True) + 14
    c.badge((badge_x, 312), "DESIGN LEAD" if regression else "PRO", "#F0E8D6", "#8E7541", 9, 9, 23)
    c.text((359, 349), "@alexm  ·  Product designer", 12, MUTED)
    c.text((242, 389), "Building thoughtful tools for a slower, more connected world.", 13, MUTED)
    c.text((242, 416), "Portland, OR", 11, "#87948C")
    c.ellipse((332, 421, 335, 424), "#A5B3AA")
    c.text((346, 416), "Joined March 2024", 11, "#87948C")
    c.rect((218, 465, 483, 607), "#FFFFFF", radius=12, outline=LINE)
    c.text((240, 487), "A little about Alex", 16, INK, True)
    c.text((240, 520), "Designing with curiosity, care,", 12, MUTED)
    c.text((240, 540), "and a very full notebook.", 12, MUTED)
    c.badge((240, 570), "Design systems", "#EAF1EA", "#66836C", 9, 8, 21)
    c.badge((340, 570), "Typography", "#EDF0F4", "#7E8B9A", 9, 8, 21)
    c.rect((503, 465, 926, 607), "#FFFFFF", radius=12, outline=LINE)
    c.text((525, 487), "Recent activity", 16, INK, True)
    c.ellipse((525, 525, 553, 553), "#E5EEE7")
    c.icon("folder", 539, 539, "#7D9D86", 13)
    c.text((565, 523), "Updated the Everyday Objects library", 12, INK, True)
    c.text((565, 546), "12 components refined  ·  2 hours ago", 10, MUTED)
    c.line([(525, 570), (904, 570)])
    c.text((525, 584), "View all activity", 10, TEAL, True)
    c.icon("arrow", 895, 590, TEAL, 12)
    return c


def feed(dynamic=False):
    c = Canvas((720, 960), "#F8F9F5")
    status_bar(c)
    if dynamic:
        c.rect((31, 18, 95, 43), "#F8F9F5")
        c.text((36, 23), "14:28", 14, INK, True)
        c.rect((670, 26, 687, 32), "#F8F9F5")
        c.rect((670, 26, 679, 32), INK, radius=1)
    brand(c, 34, 78, size=26)
    c.icon("search", 599, 91, INK, 21)
    c.icon("bell", 658, 91, INK, 22)
    c.ellipse((662, 72, 683, 93), "#B7634B")
    c.text((672, 82), "7" if dynamic else "3", 10, "#FFFFFF", True, "mm")
    c.text((34, 145), "TUESDAY, DEC 10" if dynamic else "MONDAY, DEC 09", 11, "#819083", True)
    c.text((34, 174), "Good morning, Jamie.", 34, INK, True)
    c.text((34, 222), "A few good things, just for you.", 15, MUTED)
    c.rect((34, 268, 686, 499), "#E5E5F1", radius=19)
    c.text((60, 296), "THE DAILY PAUSE", 10, "#7B7B9A", True)
    c.text((60, 327), "Make room for", 28, "#3A405D", True)
    c.text((60, 366), "what matters.", 28, "#3A405D", True)
    c.button((60, 432, 252, 473), "Read today's brief", fill="#FFFFFF", color="#4D5774", icon="arrow")
    # Original editorial illustration: an abstract book, rising sun and leaves.
    c.ellipse((489, 294, 645, 450), "#D2D1E7")
    c.ellipse((533, 312, 591, 370), "#F3D7B0")
    c.polygon([(435, 404), (516, 419), (516, 478), (435, 461)], "#F8F5EE")
    c.polygon([(516, 419), (608, 392), (608, 451), (516, 478)], "#FDFCF7")
    c.line([(516, 422), (516, 474)], "#B9B9CA", 2)
    for yy in (425, 436, 447):
        c.line([(448, yy), (498, yy + 10)], "#C7C8D3", 2)
    for yy in (418, 429, 440):
        c.line([(532, yy + 3), (592, yy - 15)], "#C7C8D3", 2)
    c.line([(622, 474), (632, 387), (655, 358)], "#7C8B88", 3)
    c.ellipse((620, 375, 649, 391), "#9EAF9B")
    c.ellipse((640, 351, 670, 366), "#AAB99D")
    c.ellipse((612, 404, 638, 420), "#849C8F")
    c.text((34, 535), "Your collection", 22, INK, True)
    c.text((685, 543), "View all", 12, TEAL, True, "rt")
    for x, title, subtitle, color, ico in ((34, "Saved for later", "12 thoughtful finds", "#E6EEE4", "folder"), (369, "Weekly intentions", "One step at a time", "#F1E9DD", "check")):
        c.rect((x, 579, x + 317, 672), "#FFFFFF", radius=13, outline="#E4E9E0")
        c.rect((x + 17, 601, x + 63, 647), color, radius=12)
        c.icon(ico, x + 40, 624, "#6F8A73" if ico == "folder" else "#A08D6B", 20)
        c.text((x + 79, 601), title, 14, INK, True)
        c.text((x + 79, 627), subtitle, 12, MUTED)
        c.icon("chevron", x + 292, 624, "#9BA89C", 14)
    c.text((34, 706), "A little inspiration", 22, INK, True)
    c.rect((34, 751, 686, 869), "#FFFFFF", radius=14, outline="#E4E9E0")
    c.rect((49, 766, 166, 854), "#E0E9DD", radius=9)
    c.ellipse((66, 780, 107, 821), "#F0E4C9")
    c.polygon([(55, 844), (90, 805), (128, 844)], "#A5B79B")
    c.polygon([(90, 844), (139, 789), (159, 844)], "#74907B")
    c.text((187, 771), "MINDFUL LIVING", 9, "#819184", True)
    c.text((187, 794), "The quiet art of noticing", 19, INK, True)
    c.text((187, 829), "Small moments. A different perspective.   4 min read", 11, MUTED)
    c.icon("chevron", 653, 813, "#8B9B8B", 18)
    c.rect((0, 900, 720, 960), "#FFFFFF")
    c.line([(0, 900), (720, 900)], "#E6EAE3")
    for xx, label, ico, active in ((103, "Home", "grid", True), (274, "Explore", "search", False), (445, "Saved", "folder", False), (616, "You", "settings", False)):
        color = TEAL if active else "#9AA59E"
        if active:
            c.rect((xx - 30, 908, xx + 30, 937), "#EDF3EB", radius=15)
        c.icon(ico, xx, 922, color, 18)
        c.text((xx, 940), label, 9, color, active, "mt")
    return c


def multi_region_order(regression=False):
    """Keep the order body identical while separating header and footer defects."""
    c = Canvas()
    c.rect((0, 0, 960, 78), "#FFFFFF")
    brand(c, 40, 25, label="{{ORG_TITLE_ERR}}" if regression else "morrow", size=24)
    c.icon("lock", 786, 40, MUTED, 16)
    c.text((803, 34), "Secure checkout", 12, MUTED)
    c.line([(0, 78), (960, 78)])

    c.text((40, 111), "One last look before it grows.", 30, INK, True)
    c.text((40, 155), "Review your order and delivery details, then make it yours.", 14, MUTED)
    c.rect((40, 199, 920, 361), "#FFFFFF", radius=14, outline=LINE)
    seedling(c, (61, 219, 176, 340))
    c.text((201, 226), "Sunday planter", 21, INK, True)
    c.text((201, 261), "Sage / medium", 13, MUTED)
    c.badge((201, 299), "READY TO SHIP", size=9, padding=9, height=23)
    c.text((736, 249), "Quantity 1", 12, MUTED)
    c.text((895, 250), "$68.00", 18, INK, True, "rt")
    c.rect((40, 385, 590, 523), "#FFFFFF", radius=13, outline=LINE)
    c.icon("check", 68, 412, TEAL, 17)
    c.text((88, 405), "Delivery details", 15, INK, True)
    c.text((63, 444), "Jamie Lee  ·  62 Linden Avenue", 13, INK)
    c.text((63, 472), "Portland, OR 97205, United States", 12, MUTED)
    c.rect((614, 385, 920, 523), "#FFFFFF", radius=13, outline=LINE)
    c.text((637, 407), "Order details", 15, INK, True)
    for yy, label, amount in ((446, "Shipping", "$16.00"), (476, "Estimated tax", "$5.00")):
        c.text((637, yy), label, 12, MUTED)
        c.text((896, yy), amount, 13, INK, anchor="rt")

    c.rect((0, 552, 960, 640), "#FFFFFF")
    c.line([(0, 552), (960, 552)])
    c.text((40, 577), "Your order is ready.", 16, INK, True)
    c.text((40, 603), "Encrypted payment · thoughtful delivery", 11, MUTED)
    c.text((539, 584), "Total", 14, MUTED)
    c.text((682, 579), "$89.00", 23, INK, True, "rt")
    if regression:
        # A collapsed fixed-height action overlaps the separate summary column.
        # Crop the rendered button itself so both text and control are cut off.
        fragment = Canvas((216, 48), "#FFFFFF")
        fragment.button((0, 0, 216, 48), "Confirm Order", icon="arrow")
        region = fragment.image.crop((0, 0, 151 * SCALE, 29 * SCALE))
        c.image.paste(region, (596 * SCALE, 578 * SCALE))
    else:
        c.button((704, 572, 920, 620), "Confirm Order", icon="arrow")
    return c


CASES = [
    {
        "id": "checkout_cta_clipped",
        "title": "Checkout payment action",
        "title_zh": "结账支付操作",
        "baseline": "baseline/screen_k7.png",
        "candidate": "candidate/screen_c3.png",
        "expected_regression": True,
        "expected_category": "layout_overlap_or_clipping",
        "expected_severity": "P0",
        "description": "The candidate's Pay $89.00 action collapses into a severely clipped fragment and overlaps the Total row, obstructing the primary payment action.",
        "license": LICENSE,
    },
    {
        "id": "analytics_chart_missing",
        "title": "Workspace revenue report",
        "title_zh": "工作区营收报告",
        "baseline": "baseline/screen_b4.png",
        "candidate": "candidate/screen_n6.png",
        "expected_regression": True,
        "expected_category": "missing_or_broken_component",
        "expected_severity": "P1",
        "description": "KPI cards and the report layout remain intact, but the main revenue bar chart is replaced by a blank plot area with a broken component placeholder.",
        "license": LICENSE,
    },
    {
        "id": "dark_mode_low_contrast",
        "title": "Dark workspace billing",
        "title_zh": "深色工作区账单",
        "baseline": "baseline/screen_q8.png",
        "candidate": "candidate/screen_a2.png",
        "expected_regression": True,
        "expected_category": "contrast_or_readability",
        "expected_severity": "P1",
        "description": "On the dark billing page, supporting descriptions, payment details and invoice copy change to dark gray against near-black surfaces and become almost unreadable.",
        "license": LICENSE,
    },
    {
        "id": "pricing_wrong_currency_copy",
        "title": "Workspace subscription plans",
        "title_zh": "工作区订阅方案",
        "baseline": "baseline/screen_f5.png",
        "candidate": "candidate/screen_r9.png",
        "expected_regression": True,
        "expected_category": "wrong_state_or_copy",
        "expected_severity": "P1",
        "description": "The Studio plan leaks the unresolved {{PLAN_PRICE_ERR}} token and shows contradictory EUR 24 and $39 pricing, including a dollar amount described as billed in EUR.",
        "license": LICENSE,
    },
    {
        "id": "profile_header_overlap",
        "title": "Member profile header",
        "title_zh": "成员个人资料页眉",
        "baseline": "baseline/screen_m1.png",
        "candidate": "candidate/screen_g4.png",
        "expected_regression": True,
        "expected_category": "layout_overlap_or_clipping",
        "expected_severity": "P1",
        "description": "A longer display name and Design Lead badge fail to reserve room for the right-aligned Edit Profile action, colliding with and covering the button in the profile header.",
        "license": LICENSE,
    },
    {
        "id": "home_feed_dynamic_time_pass",
        "title": "Personal daily home feed",
        "title_zh": "个人每日首页动态",
        "baseline": "baseline/screen_d9.png",
        "candidate": "candidate/screen_j5.png",
        "expected_regression": False,
        "expected_category": "benign_dynamic_change",
        "expected_severity": "P3",
        "description": "Only routine dynamic values change: status time 09:41 to 14:28, battery level, the date and the unread notification count. Layout and all substantive content remain unchanged.",
        "license": LICENSE,
    },
    {
        "id": "multi_region_header_and_cta",
        "title": "Order review header and confirmation action",
        "title_zh": "订单复核页眉与确认操作",
        "baseline": "baseline/screen_p2.png",
        "candidate": "candidate/screen_v8.png",
        "expected_regression": True,
        "expected_category": "layout_overlap_or_clipping",
        "expected_categories": ["wrong_state_or_copy", "layout_overlap_or_clipping"],
        "expected_severity": "P0",
        "multi_region": True,
        "description": "Two spatially separated regressions: the top header leaks the unresolved {{ORG_TITLE_ERR}} organization-title token (wrong_state_or_copy), while the footer Confirm Order primary action is severely clipped and overlaps the Total summary (layout_overlap_or_clipping). The large intervening order body remains pixel-identical.",
        "license": LICENSE,
    },
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent, help="Destination directory for manifest.json, baseline/ and candidate/")
    args = parser.parse_args()
    root = args.output.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    renderers = (checkout, analytics, dark_billing, pricing, profile, feed, multi_region_order)
    for folder in ("baseline", "candidate"):
        (root / folder).mkdir(exist_ok=True)
    for case, renderer in zip(CASES, renderers):
        for variant, changed in (("baseline", False), ("candidate", True)):
            target = root / case[variant]
            renderer(changed).save(target)
            print(f"{case['id']}: {case[variant]} ({target.stat().st_size:,} bytes)")
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"cases": CASES}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(CASES)} cases and {len(CASES) * 2} original PNGs to {root}")


if __name__ == "__main__":
    main()
