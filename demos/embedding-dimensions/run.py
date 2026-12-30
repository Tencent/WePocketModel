#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare checkpoint-supported image-retrieval dimensions, entirely offline."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sys
import tempfile

import numpy as np
from PIL import Image

try:
    from pillow_heif import register_heif_opener
except ImportError:
    register_heif_opener = None
else:
    register_heif_opener()

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCHEMA = 1


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def choose_dims(config, requested=None):
    allowed = config.get("unimodel_embedding_mrl_dims")
    full = config.get("unimodel_embedding_dim")
    if (not isinstance(allowed, list) or not allowed
            or any(type(d) is not int or d < 1 for d in allowed)
            or type(full) is not int or full != max(allowed)):
        raise ValueError("config must declare positive MRL dimensions and a full maximum")
    if len(set(allowed)) != len(allowed):
        raise ValueError("config MRL dimensions must be distinct")
    allowed = sorted(allowed)
    if len(allowed) < 2:
        raise ValueError("checkpoint must support at least two dimensions")
    dims = requested if requested is not None else sorted(
        {allowed[0], allowed[len(allowed) // 2], full}
    )
    if (not isinstance(dims, list) or len(dims) not in (2, 3)
            or any(type(d) is not int or d not in allowed for d in dims)
            or len(set(dims)) != len(dims) or full not in dims):
        raise ValueError(
            f"choose 2 or 3 distinct dimensions from {allowed}, including full {full}"
        )
    return sorted(dims)


def load_samples(manifest):
    manifest = Path(manifest).resolve()
    data = read_json(manifest)
    if not isinstance(data, dict):
        raise ValueError("sample manifest must be an object")
    images, queries = data.get("images"), data.get("queries")
    if not isinstance(images, list) or not images or not isinstance(queries, list) or not queries:
        raise ValueError("images and queries must be nonempty lists")
    for records, label in ((images, "image"), (queries, "query")):
        ids = [r.get("id") if isinstance(r, dict) else None for r in records]
        if any(not isinstance(i, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", i) for i in ids):
            raise ValueError(f"{label} IDs must use letters, numbers, underscores or hyphens")
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate {label} IDs")
    prepared = []
    for item in images:
        relative = item.get("path")
        if not isinstance(relative, str) or not relative.strip() or Path(relative).is_absolute():
            raise ValueError("image paths must be nonempty and relative to the manifest")
        path = (manifest.parent / relative).resolve()
        if not path.is_relative_to(manifest.parent):
            raise ValueError("image paths must stay inside the sample directory")
        if not path.is_file():
            raise ValueError(f"missing image: {relative}")
        try:
            if register_heif_opener is None and path.suffix.lower() in {".heic", ".heif"}:
                raise ValueError("HEIC input requires pillow-heif; install inference/requirements.txt")
            # Match runtime.prepare_content: opening a header alone does not decode pixels.
            with Image.open(path) as original:
                original.convert("RGB").close()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            raise ValueError(f"invalid image {item['id']!r} ({relative}): {error}") from error
        prepared.append({"id": item["id"], "path": relative,
                         "sha256": digest_file(path), "local_path": path})
    image_ids = {item["id"] for item in images}
    clean_queries = []
    for query in queries:
        text, relevant = query.get("text"), query.get("relevant")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("query text must be nonempty")
        if (not isinstance(relevant, list) or not relevant
                or any(not isinstance(i, str) for i in relevant)
                or len(set(relevant)) != len(relevant)
                or not set(relevant) <= image_ids):
            raise ValueError("each query needs distinct, known relevant image IDs")
        clean_queries.append({"id": query["id"], "text": text, "relevant": sorted(relevant)})
    return {"images": prepared, "queries": clean_queries}


def sample_identity(samples):
    return {"images": [{k: v for k, v in i.items() if k != "local_path"}
                       for i in samples["images"]], "queries": samples["queries"]}


def checkpoint_identity(model, model_id, revision):
    model = Path(model).expanduser().resolve()
    if not model.is_dir():
        raise ValueError("--model must be an existing local checkpoint directory; no downloads")
    if not re.fullmatch(r"[^/\s]+/[^/\s]+", model_id):
        raise ValueError("--model-id must identify the source as owner/name")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("--revision must be the immutable 40-character checkpoint commit")
    config = read_json(model / "config.json")
    if not isinstance(config, dict):
        raise ValueError("checkpoint config.json must contain an object")
    if config.get("unimodel_architecture") != "task_slots_v1" or (model / "bundle.json").exists():
        raise ValueError("only task_slots_v1 Transformers checkpoints are supported")
    # The upstream checkpoint checker is standard-library-only; no model is loaded.
    sys.path.insert(0, str(ROOT / "inference"))
    from checkpoint import WePMCheckpoint
    checkpoint = WePMCheckpoint(model)
    files = sorted({checkpoint.auxiliary_path, *(model / n for n in checkpoint.backbone_shards),
                    *model.glob("*.json"), *model.glob("*.jinja"), *model.glob("*.txt"),
                    *model.glob("*.model")})
    # Stream actual model contents: revision text alone cannot identify edited local weights.
    content = {p.relative_to(model).as_posix(): digest_file(p) for p in files}
    return config, {"model_id": model_id, "revision": revision, "files_sha256": content}


def runtime_identity():
    inference = ROOT / "inference"
    files = {p.relative_to(ROOT).as_posix(): digest_file(p)
             for p in sorted(inference.rglob("*.py"))}
    requirements = inference / "requirements.txt"
    if requirements.is_file():
        files[requirements.relative_to(ROOT).as_posix()] = digest_file(requirements)
    return files


def runtime_environment():
    packages = {}
    for name in ("torch", "torchvision", "transformers", "huggingface-hub", "accelerate",
                 "safetensors", "Pillow", "pillow-heif", "Jinja2", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": {"version": platform.python_version(),
                       "implementation": platform.python_implementation()},
            "platform": {"system": platform.system(), "release": platform.release(),
                         "version": platform.version(), "machine": platform.machine(),
                         "processor": platform.processor()},
            "packages": packages}


def validate_vectors(array, rows, dim):
    value = np.asarray(array, dtype=np.float32)
    if value.shape != (rows, dim) or not np.isfinite(value).all():
        raise ValueError(f"expected finite vectors of shape {(rows, dim)}")
    norms = np.linalg.norm(value.astype(np.float64), axis=1)
    if not np.allclose(norms, 1, atol=1e-4, rtol=0):
        raise ValueError("embedding vectors must be nonzero and L2-normalized")
    return value


def encode(runtime, samples, dims):
    matrices = {}
    for group in ("images", "queries"):
        rows = {dim: [] for dim in dims}
        for item in samples[group]:
            content = ([{"type": "image", "path": str(item["local_path"])}]
                       if group == "images" else [{"type": "text", "text": item["text"]}])
            result = runtime.embed(content, dims=dims)["embeddings"]
            for dim in dims:
                if str(dim) not in result:
                    raise ValueError(f"runtime did not return dimension {dim}")
                rows[dim].append(result[str(dim)])
        for dim in dims:
            matrices[f"{group}_{dim}"] = validate_vectors(rows[dim], len(samples[group]), dim)
    return matrices


def save_cache(path, identity, matrices):
    # One atomic file avoids pairing metadata from one run with arrays from another.
    stream = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False)
    temporary = Path(stream.name)
    try:
        # Close before replacing or removing the file on Windows.
        with stream:
            np.savez(stream, metadata=np.array(json.dumps(identity, sort_keys=True)), **matrices)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_cache(path, identity, samples, dims):
    try:
        with np.load(path, allow_pickle=False) as cached:
            if json.loads(str(cached["metadata"].item())) != identity:
                raise ValueError("cache identity mismatch; rerun without --reuse-cache")
            expected = {"metadata"} | {f"{g}_{d}" for g in ("images", "queries") for d in dims}
            if set(cached.files) != expected:
                raise ValueError("cache array keys mismatch")
            return {f"{g}_{d}": validate_vectors(cached[f"{g}_{d}"], len(samples[g]), d)
                    for g in ("images", "queries") for d in dims}
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid cache: {error}") from error


def evaluate(images, queries, samples, ks):
    image_ids = [i["id"] for i in samples["images"]]
    if not ks or any(type(k) is not int or not 1 <= k <= len(image_ids) for k in ks):
        raise ValueError("k values must be between 1 and the number of images")
    # The platform matmul path emitted warnings for finite normalized inputs in
    # validation. Use the generic contraction and accumulate in float64; stored
    # vectors remain float32 and the ranking still uses exact cosine search.
    scores = np.einsum("qd,id->qi", queries, images, dtype=np.float64, optimize=False)
    results = []
    for query, row in zip(samples["queries"], scores, strict=True):
        order = sorted(range(len(image_ids)), key=lambda index: (-float(row[index]), image_ids[index]))
        ranking = [image_ids[index] for index in order]
        relevant = set(query["relevant"])
        first = next(rank for rank, image_id in enumerate(ranking, 1) if image_id in relevant)
        results.append({"id": query["id"], "text": query["text"], "relevant": sorted(relevant),
                        "first_relevant_rank": first, "reciprocal_rank": 1 / first,
                        "recall": {str(k): len(set(ranking[:k]) & relevant) / len(relevant) for k in ks},
                        "ranking": [{"id": image_ids[index], "score": float(row[index]),
                                     "relevant": image_ids[index] in relevant} for index in order]})
    return {"recall": {str(k): sum(q["recall"][str(k)] for q in results) / len(results) for k in ks},
            "mrr": sum(q["reciprocal_rank"] for q in results) / len(results), "queries": results}


def top_k_changes(queries, baseline, ks):
    """Compare labeled hits for the same queries in manifest order."""
    changes = []
    for query, reference in zip(queries, baseline, strict=True):
        for k in ks:
            before = {r["id"] for r in reference["ranking"][:k] if r["relevant"]}
            after = {r["id"] for r in query["ranking"][:k] if r["relevant"]}
            if before != after:
                changes.append({"query": query["id"], "k": k,
                                "lost": sorted(before - after), "gained": sorted(after - before)})
    return changes


def markdown_report(report):
    lines = ["# Image retrieval dimension comparison", "",
             "Source: existing WePM Transformers runtime, CPU. "
             + ("Reused matching embedding cache." if report["cache_reused"] else "Computed embeddings in this run."),
             "", f"Checkpoint: `{report['identity']['checkpoint']['model_id']}` at "
             f"`{report['identity']['checkpoint']['revision']}`.", "",
             f"Images: {report['image_count']}; queries: {report['query_count']}. "
             f"Full-dimension baseline: {report['baseline_dim']}.", "",
             "| Dimension | " + " | ".join(f"Recall@{k}" for k in report["ks"])
             + " | MRR | Candidate float32 bytes | Saving vs full |", "| --- | "
             + " | ".join("---" for _ in report["ks"]) + " | --- | --- | --- |"]
    for row in report["dimensions"]:
        lines.append(f"| {row['dim']} | " + " | ".join(f"{row['recall'][str(k)]:.6f}" for k in report["ks"])
                     + f" | {row['mrr']:.6f} | {row['image_vector_bytes']} | {row['storage_saving']:.2%} |")
    lines += ["", "Recall@k is the macro mean of retrieved labeled positives / all labeled positives. "
              "MRR is the macro mean of 1 / first relevant rank across the full candidate ranking. "
              "Ties use ascending image ID. Scores are cosine similarities, not probabilities.", "",
              "Candidate payload is N × dimension × 4 bytes, equal to the float32 array nbytes. "
              "Query payload and the combined cache archive size are separately recorded in JSON. "
              "This excludes IDs, metadata, array headers, search working memory and model RAM. "
              "All dimensions coexist during comparison. No inference speed or peak-memory benefit was measured.", "",
              "## Changes in labeled hits versus full width", ""]
    changes = [(row["dim"], change) for row in report["dimensions"] for change in row["top_k_changes"]]
    if changes:
        lines += ["Only queries with a different set of relevant images in the top k are shown.", "",
                  "| Dimension | Query | k | Lost relevant IDs | Gained relevant IDs |",
                  "| --- | --- | --- | --- | --- |"]
        for dim, change in changes:
            lost = ", ".join(change["lost"]) or "-"
            gained = ", ".join(change["gained"]) or "-"
            lines.append(f"| {dim} | {change['query']} | {change['k']} | {lost} | {gained} |")
    else:
        lines.append("The same relevant images were retrieved at each requested cutoff across all dimensions.")
    lines += ["", "## Per-query results", ""]
    for row in report["dimensions"]:
        lines += [f"### {row['dim']} dimensions", "",
                  "| Query | First relevant rank | Reciprocal rank | "
                  + " | ".join(f"Recall@{k}" for k in report["ks"])
                  + " | Ranking (ID: cosine score, best first) |",
                  "| --- | --- | --- | " + " | ".join("---" for _ in report["ks"]) + " | --- |"]
        for query in row["queries"]:
            lines.append(f"| {query['id']} | {query['first_relevant_rank']} | "
                         f"{query['reciprocal_rank']:.6f} | "
                         + " | ".join(f"{query['recall'][str(k)]:.6f}" for k in report["ks"])
                         + " | " + ", ".join(f"{r['id']}: {r['score']:.6f}" for r in query["ranking"]) + " |")
        lines.append("")
    lines += ["The bundled drawings are smoke inputs, not a representative photo benchmark. "
              "Do not infer a general best dimension from this tiny sample. Full scores, labels, "
              "query text, provenance and quality deltas are in report.json.", ""]
    return "\n".join(lines)


def run_comparison(factory, samples, dims, identity, output, ks=(1, 3), reuse=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "embeddings.npz"
    if reuse:
        if not cache.is_file():
            raise ValueError("no cache found; first run without --reuse-cache")
        matrices = load_cache(cache, identity, samples, dims)
    else:
        matrices = encode(factory(), samples, dims)
        save_cache(cache, identity, matrices)
    baseline = max(dims)
    base_bytes = len(samples["images"]) * baseline * 4
    rows = []
    for dim in dims:
        image_array, query_array = matrices[f"images_{dim}"], matrices[f"queries_{dim}"]
        metrics = evaluate(image_array, query_array, samples, ks)
        rows.append({"dim": dim, **metrics, "image_vector_bytes": image_array.nbytes,
                     "theoretical_image_bytes": len(samples["images"]) * dim * 4,
                     "query_vector_bytes": query_array.nbytes,
                     "storage_saving": 1 - image_array.nbytes / base_bytes})
    full = next(row for row in rows if row["dim"] == baseline)
    for row in rows:
        row["top_k_changes"] = top_k_changes(row["queries"], full["queries"], ks)
        row["delta_from_full"] = {"recall": {str(k): row["recall"][str(k)] - full["recall"][str(k)] for k in ks},
                                  "mrr": row["mrr"] - full["mrr"]}
    report = {"schema": SCHEMA, "identity": identity, "cache_reused": reuse, "ks": list(ks),
              "image_count": len(samples["images"]), "query_count": len(samples["queries"]),
              "baseline_dim": baseline, "dimensions": rows, "cache_file_bytes": cache.stat().st_size}
    write_json(output / "report.json", report)
    (output / "report.md").write_text(markdown_report(report), encoding="utf-8")
    return report


def cpu_runtime(model):
    try:
        from runtime import UniModelTransformers
        import torch
    except ImportError as error:
        raise ValueError("missing inference dependencies; install the existing inference/requirements.txt "
                         "in your chosen environment (nothing is downloaded by this demo)") from error
    torch.manual_seed(0)
    torch.set_num_threads(4)
    return UniModelTransformers(model, device="cpu", trust_model_code=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=HERE / "samples" / "manifest.json")
    parser.add_argument("--check-inputs", action="store_true", help="validate samples without a model")
    parser.add_argument("--model", type=Path, help="complete local Transformers checkpoint, never a Hub ID")
    parser.add_argument("--model-id", help="source owner/name for provenance")
    parser.add_argument("--revision", help="immutable 40-character checkpoint source commit")
    parser.add_argument("--dims", nargs="+", type=int, help="2–3 config-supported dimensions including full")
    parser.add_argument("--k", nargs="+", type=int, default=[1, 3])
    parser.add_argument("--output", type=Path, default=HERE / "output")
    parser.add_argument("--reuse-cache", action="store_true", help="require exact cache identity match")
    args = parser.parse_args(argv)
    try:
        samples = load_samples(args.samples)
        if args.check_inputs:
            print(f"Valid inputs: {len(samples['images'])} images, {len(samples['queries'])} queries")
            return 0
        if any(not 1 <= k <= len(samples["images"]) for k in args.k):
            raise ValueError("k values must be between 1 and the number of images")
        if not all((args.model, args.model_id, args.revision)):
            raise ValueError("--model, --model-id and --revision are required for inference/cache evaluation")
        # Prohibit Hub access before importing the runtime or any Hub library.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        config, checkpoint = checkpoint_identity(args.model, args.model_id, args.revision)
        dims = choose_dims(config, args.dims)
        identity = {"schema": SCHEMA, "checkpoint": checkpoint, "dims": dims,
                    "samples": sample_identity(samples), "runtime_sha256": runtime_identity(),
                    "environment": runtime_environment(),
                    "demo_sha256": digest_file(__file__), "backend": "transformers-cpu-float32",
                    "seed": 0, "threads": 4}
        run_comparison(lambda: cpu_runtime(args.model), samples, dims, identity, args.output,
                       ks=sorted(set(args.k)), reuse=args.reuse_cache)
        print(f"Wrote {args.output / 'report.md'} and report.json")
        return 0
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
