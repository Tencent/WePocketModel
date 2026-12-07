"""Instruction -> WePM keyword -> overlapping image embeddings -> similarity map."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps


def tile_boxes(width, height, sizes=(256, 512, 768), overlap=0.5):
    if min(width, height) < 1 or not sizes or min(sizes) < 16:
        raise ValueError("Image dimensions must be positive; tile sizes must be >= 16.")
    if not 0 <= overlap < 1:
        raise ValueError("Overlap must be in [0, 1).")

    def starts(length, extent, stride):
        end = max(0, length - extent)
        return sorted({*range(0, end + 1, stride), end})

    boxes = []
    seen = set()
    for size in sizes:
        stride = max(1, round(size * (1 - overlap)))
        tw, th = min(size, width), min(size, height)
        for y in starts(height, th, stride):
            for x in starts(width, tw, stride):
                box = (x, y, x + tw, y + th)
                if box not in seen:
                    boxes.append(box)
                    seen.add(box)
    return boxes


def fuse_scores(boxes, scores, size):
    """Exact rectangle-overlap average on the supplied pixel grid, O(N + W*H)."""
    width, height = size
    if len(boxes) != len(scores) or not boxes or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per image tile.")
    total = np.zeros((height + 1, width + 1), dtype=np.float32)
    count = np.zeros((height + 1, width + 1), dtype=np.int32)
    for (x0, y0, x1, y1), score in zip(boxes, scores):
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("Tile outside image bounds.")
        for y, x, sign in ((y0, x0, 1), (y1, x1, 1), (y0, x1, -1), (y1, x0, -1)):
            total[y, x] += sign * float(score)
            count[y, x] += sign
    total = total.cumsum(axis=0).cumsum(axis=1)[:-1, :-1]
    count = count.cumsum(axis=0).cumsum(axis=1)[:-1, :-1]
    if (count == 0).any():
        raise ValueError("Tiles must cover the complete image.")
    return (total / count).astype(np.float32)


def colorize(values):
    low, high = float(values.min()), float(values.max())
    normalized = (
        np.zeros_like(values) if high - low < 1e-6 else (values - low) / (high - low)
    )
    # Blue -> cyan -> yellow -> red. A constant map stays blue.
    anchors = np.array([[29, 58, 138], [23, 175, 205], [250, 223, 87], [224, 61, 44]])
    colors = np.stack(
        [np.interp(normalized, [0, 1 / 3, 2 / 3, 1], anchors[:, c]) for c in range(3)],
        axis=-1,
    )
    return Image.fromarray(np.uint8(colors)), low, high


def parse_keyword(text):
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and all(
            isinstance(value.get(k), str) and value[k].strip()
            for k in ("keyword", "query")
        ):
            return {k: value[k].strip() for k in ("keyword", "query")}
    raise ValueError(f"WePM did not return a keyword/query JSON object: {text[:300]}")


class Localizer:
    def __init__(self, model, lora=None, tile_batch_size=8):
        if tile_batch_size < 1:
            raise ValueError("Tile batch size must be positive.")
        from mlx_backend import MLXBackend

        self.model_path = str(model)
        self.lora_path = str(lora) if lora else None
        self.runtime = MLXBackend(model, lora)
        self.dim = self.runtime.dim
        self.tile_batch_size = tile_batch_size
        self.cache = None

    def encode(self, content, adapter):
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        result = self.runtime.embed(content, use_lora=bool(adapter))
        vector = np.asarray(result["embeddings"][str(self.dim)], dtype=np.float32)
        norm = np.linalg.norm(vector)
        if not np.isfinite(vector).all() or norm <= 0:
            raise ValueError("WePM returned an invalid embedding.")
        return vector / norm

    def encode_tiles(self, original, boxes, adapter, progress):
        """Encode tiles in bounded batches on Apple Silicon with MLX."""
        vectors = []
        for start in range(0, len(boxes), self.tile_batch_size):
            chunk = boxes[start : start + self.tile_batch_size]
            vectors.append(
                self.runtime.embed_images(
                    [original.crop(box) for box in chunk], use_lora=bool(adapter)
                )
            )
            progress(start + len(chunk), len(boxes))
        return np.concatenate(vectors, axis=0)

    def run(
        self,
        image_path,
        instruction,
        output,
        *,
        use_lora=True,
        sizes=(256, 512, 768),
        overlap=0.5,
        preview_side=2048,
        progress=None,
    ):
        progress = progress or (lambda fraction, message: None)
        if not instruction.strip():
            raise ValueError("Enter a localization instruction.")
        if use_lora and not self.lora_path:
            raise ValueError("No Embed LoRA was configured; select the base model.")
        started = time.monotonic()
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        image_path = Path(image_path)
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        with Image.open(image_path) as src:
            original = ImageOps.exif_transpose(src).convert("RGB")
        width, height = original.size
        boxes = tile_boxes(width, height, sizes, overlap)
        progress(0.01, "Extracting the search target with WePM")
        prompt = (
            "Extract the visual search target from the user instruction for an aerial image. "
            'Return ONLY JSON with "keyword" (the target in the user language) and '
            '"query" (one short English aerial-image description of that target). '
            "Preserve requested attributes, but do not invent attributes or locations. "
            "Do not answer the instruction. Example: Find the airport -> "
            '{"keyword":"airport","query":"an airport"}.\nUser instruction: ' + instruction
        )
        generated = self.runtime.generate(
            [{"type": "text", "text": prompt}], max_new_tokens=128
        )
        extracted = parse_keyword(generated["text"])
        progress(0.03, f"Target: {extracted['keyword']} · {extracted['query']}")
        adapter = "remote_sensing" if use_lora else None
        query = self.encode(extracted["query"], adapter)
        key = (digest, tuple(sizes), overlap, adapter)
        cached = self.cache is not None and self.cache[0] == key
        if cached:
            vectors = self.cache[1]
            progress(0.92, f"Reusing {len(boxes)} tile embeddings to compute similarity")
        else:
            vectors = self.encode_tiles(
                original,
                boxes,
                adapter,
                lambda count, total: progress(
                    0.05 + 0.85 * count / total,
                    f"Tile embeddings {count} / {total} · Target: {extracted['keyword']}",
                ),
            )
            self.cache = (key, vectors)
        scores = vectors @ query
        preview = original.copy()
        preview.thumbnail((preview_side, preview_side), Image.Resampling.LANCZOS)
        pw, ph = preview.size
        preview_boxes = [
            (
                math.floor(x0 * pw / width),
                math.floor(y0 * ph / height),
                min(pw, math.ceil(x1 * pw / width)),
                min(ph, math.ceil(y1 * ph / height)),
            )
            for x0, y0, x1, y1 in boxes
        ]
        field = fuse_scores(preview_boxes, scores, preview.size)
        heatmap, low, high = colorize(field)
        heatmap = heatmap.filter(ImageFilter.GaussianBlur(radius=2))
        overlay = Image.blend(preview, heatmap, 0.45)
        for name, value in (
            ("original", preview),
            ("heatmap", heatmap),
            ("overlay", overlay),
        ):
            value.save(output / f"{name}.png")
        result = {
            "instruction": instruction,
            **extracted,
            "generation_text": generated["text"],
            "model": self.model_path,
            "runtime": "mlx",
            "lora": self.lora_path if use_lora else None,
            "image_sha256": digest,
            "image_size": [width, height],
            "preview_size": [pw, ph],
            "tile_sizes": list(sizes),
            "overlap": overlap,
            "tile_count": len(boxes),
            "embedding_dim": self.dim,
            "tile_batch_size": self.tile_batch_size,
            "cache_hit": cached,
            "similarity_min": low,
            "similarity_max": high,
            "seconds": round(time.monotonic() - started, 2),
            "note": "Relative cosine similarity, not detection confidence. Tile coordinates refer to the EXIF-oriented original image; display fusion is on the preview grid.",
            "tiles": [
                {"box": list(box), "cosine": float(score)}
                for box, score in zip(boxes, scores)
            ],
        }
        (output / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
        progress(1.0, "Heatmap ready")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--lora")
    parser.add_argument("--image", required=True)
    parser.add_argument("--instruction", default="Find the bridge")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tile-sizes", default="256,512,768")
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--tile-batch-size", type=int, default=8)
    args = parser.parse_args()
    runner = Localizer(args.model, args.lora, args.tile_batch_size)
    result = runner.run(
        args.image,
        args.instruction,
        args.output,
        use_lora=bool(args.lora),
        sizes=tuple(map(int, args.tile_sizes.split(","))),
        overlap=args.overlap,
        progress=lambda f, s: print(f"{f:.0%} {s}", flush=True),
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "tiles"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
