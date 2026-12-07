"""Retrieve nearby manual pages and choose the page that matches the build."""
from pathlib import Path
import sys
from threading import Lock
from manuals import MANUALS

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"


class BuildBookmark:
    def __init__(self, model, device):
        import torch
        sys.path.insert(0, str(ROOT.parents[1] / "inference"))
        from runtime import UniModelTransformers

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.runtime = UniModelTransformers(model, device=device)
        self.cards = {}

    def embed(self, image):
        return self.runtime.embed([{"type": "image", "bytes": image}],
                                  dims=[512])["embeddings"]["512"]

    def match(self, image, kit):
        manual = MANUALS[kit]
        if kit not in self.cards:
            self.cards[kit] = [
                self.embed((ASSETS / manual.asset(f"step-{i}.png")).read_bytes())
                for i in range(1, len(manual.pages) + 1)
            ]
        query = self.embed(image)
        similarities = [sum(a*b for a,b in zip(query, card, strict=True)) for card in self.cards[kit]]
        ordered = sorted(range(len(manual.pages)), key=similarities.__getitem__, reverse=True)
        closest = ordered[0]
        # A small added part can leave consecutive pages almost indistinguishable.
        shortlist = set(ordered[:3]) | {closest - 1, closest + 1}
        ranked = [i for i in ordered if i in shortlist]
        criteria = {f"step_{i+1}": manual.pages[i][2] for i in ranked}
        criteria["unclear"] = "None matches, the build is unrelated, or the key parts are hidden."
        request = {"state": manual.context,
                   "questions": {"q": {"type": "choice",
                       "instructions": "Look at the actual pieces in the image. Select the exact visible stage.",
                       "criteria": criteria}}}
        response = self.runtime.decide(request, images=[image])
        scores = response["answers"]["q"]["probabilities"]
        winner = max(scores, key=scores.get)
        return {"page": None if winner == "unclear" else int(winner.split("_")[1]),
                "candidates": [i+1 for i in ranked]}


def create_app(model, device):
    from flask import Flask, render_template, request
    from PIL import Image, ImageOps, UnidentifiedImageError
    import io

    app = Flask(__name__, static_folder="assets", static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
    lock = Lock()
    engine = None

    @app.get("/")
    def index():
        kit = request.args.get("kit", "house")
        if kit not in MANUALS:
            return {"error": "未知说明书。"}, 404
        return render_template("index.html", manuals=MANUALS, kit=kit, manual=MANUALS[kit], pages=MANUALS[kit].pages)

    @app.post("/match")
    def match():
        nonlocal engine
        kit = request.form.get("kit", "house")
        if kit not in MANUALS:
            return {"error": "未知说明书。"}, 400
        sample = request.form.get("sample")
        upload = request.files.get("photo")
        if upload:
            source = upload.stream
        elif sample in {"a", "b"}:
            source = ASSETS / MANUALS[kit].asset(f"workbench-{sample}.jpg")
        else:
            return {"error": "请选择一张照片。"}, 400
        try:
            with Image.open(source) as im:
                if im.width * im.height > 24_000_000:
                    return {"error": "照片太大，请缩小到 2400 万像素以内。"}, 400
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                rgb.thumbnail((800,800))
                buf = io.BytesIO()
                rgb.save(buf, format="PNG")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            return {"error": "无法读取图片，请选 JPG、PNG 或 WebP。"}, 400
        with lock:
            if engine is None:
                engine = BuildBookmark(model, device)
            return engine.match(buf.getvalue(), kit)

    return app


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Local WePM 2B/4B checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--port", type=int, default=8789)
    args = parser.parse_args()
    create_app(args.model, args.device).run(host="127.0.0.1", port=args.port, threaded=True)
