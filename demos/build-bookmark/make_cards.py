"""Draw the original five-piece paper-house manual and two example views."""
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFilter

ASSETS = Path(__file__).parent / "assets"


def draw_house(stage, desk=False, angle=0):
    rng = random.Random(185)
    size = 420
    bg = Image.new("RGB", (size, size), "#e2c8a6" if desk else "#f5f2e9")
    paper = ImageDraw.Draw(bg)
    for _ in range(6000):
        x, y = rng.randrange(size), rng.randrange(size)
        paper.point((x, y), fill="#d8bb97" if desk else "#eae6dc")
    layer = Image.new("RGBA", bg.size)
    draw = ImageDraw.Draw(layer)

    def cut(points, color, edge):
        draw.polygon([(x+2, y+4) for x,y in points], fill="#b2a68e")
        draw.polygon(points, fill=color, outline=edge, width=2)

    cut([(103,195),(309,195),(309,334),(103,334)], "#edc372", "#b88b45")
    if stage >= 2:
        cut([(74,202),(207,82),(338,202)], "#b95645", "#964332")
    if stage >= 3:
        cut([(182,243),(228,243),(228,333),(182,333)], "#426989", "#31526a")
    if stage >= 4:
        for x in (125,250):
            cut([(x,232),(x+36,232),(x+36,269),(x,269)], "#70aaa7", "#518c89")
    if stage >= 5:
        cut([(265,128),(265,92),(286,92),(286,149)], "#78564a", "#584139")
    if desk:
        layer = layer.rotate(angle, Image.Resampling.BICUBIC)
        bg.paste(layer, (8,-10), layer)
        return bg.filter(ImageFilter.GaussianBlur(0.4)).resize((336,336))
    bg.paste(layer, mask=layer)
    return bg.resize((336,336), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    for stage in range(1,6):
        draw_house(stage).save(ASSETS / f"step-{stage}.png")
    draw_house(3, True, 8).save(ASSETS / "workbench-a.jpg", quality=88)
    draw_house(5, True, -6).save(ASSETS / "workbench-b.jpg", quality=88)
