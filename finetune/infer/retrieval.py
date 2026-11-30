"""Exact text/image retrieval evaluation for WePM and a Qwen3.5 hidden-state baseline."""

import argparse
import hashlib
import importlib.metadata
import json
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from common import sha256
from PIL import Image, ImageOps

from finetune import _runtime  # noqa: F401


def normalize_text(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def load_retrieval_data(path):
    """One image with its original captions per row; shared captions have multiple positives."""
    path = Path(path).resolve()
    records = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    if len(records) < 2:
        raise ValueError("retrieval evaluation needs at least two images")
    records.sort(key=lambda row: row["id"])
    image_ids, images, queries, positives, bound = [], [], {}, {}, {}
    for row in records:
        key = row["id"]
        if not isinstance(key, str) or not key or key in image_ids:
            raise ValueError("image IDs must be nonempty and unique")
        image = (path.parent / row["image"]).resolve()
        if not image.is_file():
            raise ValueError(f"missing image: {image}")
        captions = row["captions"]
        if not isinstance(captions, list) or not captions:
            raise ValueError("each image needs a nonempty caption list")
        image_ids.append(key)
        images.append(image)
        bound[key] = sha256(image)
        for caption in captions:
            if not isinstance(caption, str) or not normalize_text(caption):
                raise ValueError("captions must be nonblank strings")
            normalized = normalize_text(caption)
            queries.setdefault(normalized, caption)
            positives.setdefault(normalized, set()).add(key)
    keys = sorted(queries)
    mask = np.array([[key in positives[q] for key in image_ids] for q in keys])
    binding = {"jsonl_sha256": sha256(path), "image_sha256": bound}
    digest = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    return image_ids, images, [queries[q] for q in keys], mask, digest


def direction_metrics(scores, positives):
    scores, positives = np.asarray(scores), np.asarray(positives, dtype=bool)
    if scores.shape != positives.shape or scores.ndim != 2 or not scores.size:
        raise ValueError(
            "scores and relevance must have the same nonempty matrix shape"
        )
    if not np.isfinite(scores).all() or not positives.any(axis=1).all():
        raise ValueError("every query needs finite scores and at least one positive")
    order = np.argsort(-scores, axis=1, kind="stable")
    hits = np.take_along_axis(positives, order, axis=1)
    ranks = hits.argmax(axis=1) + 1
    cutoff = min(10, scores.shape[1])
    discounts = 1 / np.log2(np.arange(cutoff) + 2)
    dcg = (hits[:, :cutoff] * discounts).sum(axis=1)
    ideal = np.array(
        [discounts[: min(int(n), cutoff)].sum() for n in positives.sum(axis=1)]
    )
    metrics = {f"R@{k}": float((ranks <= k).mean() * 100) for k in (1, 5, 10)}
    metrics.update(
        {
            "nDCG@10": float((dcg / ideal).mean() * 100),
            "median_rank": float(np.median(ranks)),
            "queries": len(scores),
            "candidates": scores.shape[1],
        }
    )
    return metrics, ranks, order[:, :cutoff]


def normalized_vectors(values):
    vectors = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms <= 0):
        raise ValueError("nonfinite or zero embeddings")
    return vectors / norms


class QwenEncoder:
    """Generative Qwen baseline, explicitly defined rather than an embedding-model claim."""

    def __init__(self, model_path, device, pooling):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        self.device = torch.device(device)
        self.pooling = pooling
        self.processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True
        )
        dtype = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        self.model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=dtype,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        if (
            loading.get("missing_keys")
            or loading.get("mismatched_keys")
            or loading.get("error_msgs")
        ):
            raise ValueError(f"incomplete Qwen checkpoint: {loading}")
        self.loading_info = {
            key: sorted(value) if isinstance(value, set) else value
            for key, value in loading.items()
        }
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, value):
        if isinstance(value, Path):
            with Image.open(value) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
                image.load()
            content = [{"type": "image"}]
            images = [image]
        else:
            content, images = [{"type": "text", "text": value}], None
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        inputs = self.processor(text=[prompt], images=images, return_tensors="pt").to(
            self.device
        )
        # Call the multimodal backbone directly: no vocabulary logits, sampling or generation.
        hidden = self.model.model(
            **inputs, use_cache=False, return_dict=True
        ).last_hidden_state
        mask = inputs["attention_mask"].bool()
        if self.pooling == "last":
            indices = torch.arange(mask.shape[1], device=mask.device).masked_fill(
                ~mask[0], -1
            )
            vector = hidden[0, indices.max()]
        else:
            vector = hidden[0, mask[0]].float().mean(dim=0)
        return vector.float().cpu().numpy()


class WePMEncoder:
    def __init__(self, model_path, device, adapter):
        from runtime import UniModelTransformers

        from finetune.infer.runtime import AdapterRuntime

        self.runtime = AdapterRuntime(UniModelTransformers(model_path, device=device))
        self.dim = self.runtime.runtime.config["unimodel_embedding_dim"]
        self.adapter = "remote-sensing" if adapter else None
        if adapter:
            self.runtime.load_adapter(adapter, name=self.adapter, task="embed")

    def encode(self, value):
        content = (
            [{"type": "image", "path": str(value)}]
            if isinstance(value, Path)
            else [{"type": "text", "text": value}]
        )
        result = self.runtime.embed(content, dims=[self.dim], lora=self.adapter)
        return result["embeddings"][str(self.dim)]


def checkpoint_binding(path):
    path = Path(path)
    files = sorted(
        p
        for p in path.iterdir()
        if p.is_file() and p.suffix in {".json", ".safetensors", ".jinja"}
    )
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("a complete local safetensors checkpoint is required")
    return {p.name: sha256(p) for p in files}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["wepm", "qwen"], required=True)
    parser.add_argument(
        "--model", type=Path, required=True, help="local checkpoint directory"
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="new result directory"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--lora", type=Path)
    parser.add_argument(
        "--pooling",
        choices=["last", "mean"],
        default="last",
        help="Qwen only; fix before testing",
    )
    args = parser.parse_args(argv)
    if args.lora and args.backend != "wepm":
        parser.error("--lora is supported only by the WePM backend")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.manual_seed(42)
    ids, images, queries, positives, data_digest = load_retrieval_data(args.data)
    model_files = checkpoint_binding(args.model)
    adapter_files = checkpoint_binding(args.lora) if args.lora else None
    encoder = (
        WePMEncoder(args.model, args.device, args.lora)
        if args.backend == "wepm"
        else QwenEncoder(args.model, args.device, args.pooling)
    )
    encoded = []
    for label, values in [("images", images), ("queries", queries)]:
        vectors = []
        for i, value in enumerate(values):
            vectors.append(encoder.encode(value))
            if (i + 1) % 25 == 0:
                print(
                    json.dumps(
                        {
                            "stage": label,
                            "completed": i + 1,
                            "total": len(values),
                            "seconds": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
        encoded.append(normalized_vectors(vectors))
    documents, texts = encoded
    scores = texts @ documents.T
    t2i, ranks, order = direction_metrics(scores, positives)
    i2t, _, _ = direction_metrics(scores.T, positives.T)
    report = {
        "backend": args.backend,
        "model": str(args.model.resolve()),
        "adapter": str(args.lora.resolve()) if args.lora else None,
        "pooling": args.pooling
        if args.backend == "qwen"
        else "native-E-slot-and-projection",
        "dtype": "float32" if args.device.startswith("cpu") else "bfloat16",
        "embedding_dimension": texts.shape[1],
        "similarity": "FP32 exact cosine",
        "data_digest": data_digest,
        "model_files": model_files,
        "adapter_files": adapter_files,
        "text_to_image": t2i,
        "image_to_text": i2t,
        "mean_recall": float(
            np.mean([m[f"R@{k}"] for m in (t2i, i2t) for k in (1, 5, 10)])
        ),
        "tie_break": "stable image ID / normalized caption order",
        "versions": {
            p: importlib.metadata.version(p)
            for p in ["torch", "transformers", "peft", "Pillow", "numpy"]
        },
        "seconds": time.monotonic() - started,
    }
    if args.backend == "qwen":
        report["loading_info"] = encoder.loading_info
    np.savez_compressed(
        args.output / "embeddings.npz",
        images=documents,
        queries=texts,
        positives=positives,
    )
    with (args.output / "queries.jsonl").open("x") as stream:
        for query, mask, rank, top in zip(
            queries, positives, ranks, order, strict=True
        ):
            stream.write(
                json.dumps(
                    {
                        "query": query,
                        "positive_ids": [ids[i] for i in np.flatnonzero(mask)],
                        "first_positive_rank": int(rank),
                        "top10": [ids[i] for i in top],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    (args.output / "image_ids.json").write_text(json.dumps(ids) + "\n")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in ["backend", "text_to_image", "image_to_text", "mean_recall"]
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
