"""Small JSONL datasets using the same text/image and JEV input contracts as inference."""

import hashlib
import json
import math
import unicodedata
from pathlib import Path

from finetune import _runtime  # noqa: F401
from finetune.train.adapters import canonical_task

# isort: split

from checkpoint import BUNDLED_RUNTIME
from common import load_contracts, sha256

PROTOCOL = load_contracts(BUNDLED_RUNTIME).decision_protocol


def content(value, root):
    if isinstance(value, str):
        value = [{"type": "text", "text": value}]
    if not isinstance(value, list) or not value:
        raise ValueError("content must be a nonempty text string or text/image array")
    result = []
    for item in value:
        if not isinstance(item, dict):
            raise TypeError("content items must be objects")
        if (
            item.get("type") == "text"
            and isinstance(item.get("text"), str)
            and item["text"].strip()
        ):
            result.append({"type": "text", "text": item["text"]})
        elif item.get("type") == "image" and isinstance(item.get("path"), str):
            path = Path(item["path"]).expanduser()
            path = (root / path).resolve() if not path.is_absolute() else path.resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            result.append({"type": "image", "path": str(path)})
        else:
            raise ValueError("content items require text or a local image path")
    return result


def content_key(items):
    # Comparison normalization does not modify the actual training text.
    parts = []
    for item in items:
        if item["type"] == "image":
            parts.append(("image", sha256(Path(item["path"]))))
        else:
            parts.append(
                ("text", " ".join(unicodedata.normalize("NFKC", item["text"]).split()))
            )
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def normalize_record(row, task, root):
    task = canonical_task(task)
    if not isinstance(row, dict):
        raise TypeError("each JSONL row must be an object")
    if task == "generation":
        answer = row.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("generation requires a nonempty answer")
        return {"content": content(row.get("content"), root), "answer": answer}
    if task == "embedding":
        positives, negatives = row.get("positives"), row.get("negatives", [])
        if (
            not isinstance(positives, list)
            or not positives
            or not isinstance(negatives, list)
        ):
            raise ValueError(
                "embedding requires nonempty positives and an optional negatives list"
            )
        positives = [content(x, root) for x in positives]
        negatives = [content(x, root) for x in negatives]
        positive_keys, negative_keys = (
            [content_key(x) for x in positives],
            [content_key(x) for x in negatives],
        )
        if set(positive_keys) & set(negative_keys):
            raise ValueError("a candidate cannot be both positive and negative")
        return {
            "query": content(row.get("query"), root),
            "positives": positives,
            "negatives": negatives,
            "positive_keys": positive_keys,
            "negative_keys": negative_keys,
        }
    if task != "jev":
        raise ValueError(f"unknown task: {task}")
    request = row.get("request")
    if not isinstance(request, dict):
        raise TypeError("JEV requires request.state and request.questions.q")
    # Reconstruct the inference-visible request. Gold and transport extras never enter the renderer.
    value = PROTOCOL.request_input(request)
    wire_images = PROTOCOL.request_images(request)
    local_images = row.get("images", [])
    if (
        not isinstance(local_images, list)
        or len(local_images) > 8
        or (wire_images and local_images)
    ):
        raise ValueError("use at most eight local images or request.images, not both")
    if sum(map(len, wire_images)) > 64 * 1024 * 1024:
        raise ValueError("decision image bytes exceed 64 MiB")
    items = (
        content([{"type": "image", "path": p} for p in local_images], root)
        if local_images
        else []
    )
    items.extend({"type": "image", "bytes": b} for b in wire_images)
    items.append({"type": "text", "text": PROTOCOL.render_input(value)[0]})
    if ("label" in row) == ("target" in row):
        raise ValueError("JEV requires exactly one of label or target")
    if "label" in row:
        label = row["label"]
        if isinstance(label, bool):
            label = "true" if label else "false"
        label = str(label)
        if label not in value.ids:
            raise ValueError("label must identify one of the request candidates")
        target = [float(key == label) for key in value.ids]
    else:
        target = row["target"]
        if not isinstance(target, dict) or set(target) != set(value.ids):
            raise ValueError("target must map every candidate ID to its probability")
        target = [target[key] for key in value.ids]
        if any(
            isinstance(p, bool)
            or not isinstance(p, (int, float))
            or not math.isfinite(p)
            or not 0 <= p <= 1
            for p in target
        ) or not math.isclose(sum(target), 1.0, abs_tol=1e-6):
            raise ValueError(
                "target probabilities must be finite, nonnegative and sum to one"
            )
    return {"content": items, "target": target, "kind": value.kind}


def load_jsonl(path, task):
    task = canonical_task(task)
    path = Path(path).resolve()
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(normalize_record(json.loads(line), task, path.parent))
        except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not rows:
        raise ValueError(f"empty dataset: {path}")
    return rows
