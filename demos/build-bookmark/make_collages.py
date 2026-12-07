"""Render printable assembly cards and example views from local Twemoji artwork."""
import io
from pathlib import Path
from xml.etree import ElementTree as ET

import pymupdf
from PIL import Image, ImageDraw

from manuals import MANUALS

ROOT = Path(__file__).resolve().parent
# Each group adds pieces, keeping their original SVG paint order.
LAYERS = {
    "sailboat": ("26f5", [[1, 2, 5], [0], [3], [4]], (3, 4)),
    "locomotive": ("1f682", [[0, 1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 20],
                              [7, 9, 10, 11], [17, 18, 19, 21], [8, 16]], (2, 3)),
    "robot": ("1f916", [[5, 6, 7], [8, 9, 10, 13], [11, 12], [0, 1, 2, 3, 4]], (2, 4)),
    "sunflower": ("1f33b", [[0], [1], [2]], (2, 3)),
}


def render_pieces(svg, visible):
    root = ET.fromstring(svg)
    for index, element in enumerate(list(root)):
        if index not in visible:
            root.remove(element)
    with pymupdf.open(stream=ET.tostring(root), filetype="svg") as doc:
        pixmap = doc[0].get_pixmap(matrix=pymupdf.Matrix(9, 9), alpha=True)
        # PNG un-premultiplies the colors at transparent edges.
        return Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("RGBA")


def mount(pieces, view):
    color, size, offset, angle = {
        "card": ("#f8f4eb", 260, (38, 38), 0),
        "a": ("#d3e0dc", 235, (40, 54), 8),
        "b": ("#ecd9c1", 246, (52, 38), -9),
    }[view]
    canvas = Image.new("RGB", (336, 336), color)
    if view != "card":
        draw = ImageDraw.Draw(canvas)
        for y in range(0, 336, 16):
            draw.line((0, y, 336, y), fill="#cbdbd6" if view == "a" else "#e5d2bb")
    obj = pieces.resize((size, size), Image.Resampling.LANCZOS)
    obj = obj.rotate(angle, Image.Resampling.BICUBIC, expand=False)
    canvas.paste(obj, offset, obj)
    return canvas


def main():
    for key, (code, steps, sample_pages) in LAYERS.items():
        output = ROOT / "assets" / key
        output.mkdir(exist_ok=True)
        svg = (ROOT / "artwork" / f"{code}.svg").read_bytes()
        indices = [i for step in steps for i in step]
        assert sorted(indices) == list(range(len(ET.fromstring(svg))))
        assert len(steps) == len(MANUALS[key].pages)
        visible = set()
        for number, step in enumerate(steps, start=1):
            visible.update(step)
            pieces = render_pieces(svg, visible)
            mount(pieces, "card").save(output / f"step-{number}.png")
            for view, sample_page in zip(("a", "b"), sample_pages):
                if number == sample_page:
                    mount(pieces, view).save(output / f"workbench-{view}.jpg", quality=90)


if __name__ == "__main__":
    main()
