"""Compare three completed retrieval runs on the exact same data and base checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np


def read_run(path):
    path = Path(path)
    metrics = json.loads((path / "metrics.json").read_text())
    queries = [
        json.loads(line) for line in (path / "queries.jsonl").read_text().splitlines()
    ]
    return metrics, queries


def compare(qwen_path, base_path, lora_path):
    runs = [read_run(path) for path in (qwen_path, base_path, lora_path)]
    qwen, base, lora = [item[0] for item in runs]
    if len({item["data_digest"] for item, _ in runs}) != 1:
        raise ValueError(
            "all runs must use exactly the same annotation and image bytes"
        )
    if (
        qwen["backend"] != "qwen"
        or base["backend"] != "wepm"
        or lora["backend"] != "wepm"
    ):
        raise ValueError("expected Qwen, WePM base and WePM LoRA runs")
    if base["adapter"] is not None or lora["adapter"] is None:
        raise ValueError("expected an unadapted base and an adapted WePM run")
    if any(
        base[key] != lora[key]
        for key in ["model_files", "embedding_dimension", "dtype", "pooling"]
    ):
        raise ValueError("WePM base checkpoint/dimension differs between runs")
    signatures = [
        [(row["query"], row["positive_ids"]) for row in queries] for _, queries in runs
    ]
    if signatures[0] != signatures[1] or signatures[0] != signatures[2]:
        raise ValueError("query order or relevance labels differ")
    changes = {
        f"R@{k}": lora["text_to_image"][f"R@{k}"] - base["text_to_image"][f"R@{k}"]
        for k in (1, 5, 10)
    }
    # Sample image groups rather than treating five related captions as independent evidence.
    intervals = None
    if all(len(row["positive_ids"]) == 1 for row in runs[1][1]):
        image_ids = sorted({row["positive_ids"][0] for row in runs[1][1]})
        indexes = [
            [i for i, row in enumerate(runs[1][1]) if row["positive_ids"] == [key]]
            for key in image_ids
        ]
        base_ranks = np.array([row["first_positive_rank"] for row in runs[1][1]])
        lora_ranks = np.array([row["first_positive_rank"] for row in runs[2][1]])
        bootstrap = np.random.default_rng(42).integers(
            0, len(indexes), size=(2000, len(indexes))
        )
        weights = np.array([len(ix) for ix in indexes])
        intervals = {}
        for k in (1, 5, 10):
            delta = (lora_ranks <= k).astype(float) - (base_ranks <= k).astype(float)
            sums = np.array([delta[ix].sum() for ix in indexes])
            estimates = (
                sums[bootstrap].sum(axis=1) / weights[bootstrap].sum(axis=1) * 100
            )
            intervals[f"R@{k}"] = np.quantile(estimates, [0.025, 0.975]).tolist()
    return {
        "data_digest": base["data_digest"],
        "runs": {
            label: metrics
            for label, (metrics, _) in zip(
                ["Qwen baseline", "WePM base", "WePM + LoRA"], runs, strict=True
            )
        },
        "lora_minus_base_percentage_points": changes,
        "paired_image_bootstrap_95_percent_interval": intervals,
        "bootstrap": {
            "replicates": 2000,
            "seed": 42,
            "unit": "image group",
            "note": "Uncertainty within this fixed small subset; excludes seed and training variability.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.qwen, args.base, args.lora)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "| Model | T→I R@1 | R@5 | R@10 | I→T R@1 | R@5 | R@10 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in report["runs"].items():
        scores = [
            row[direction][f"R@{k}"]
            for direction in ["text_to_image", "image_to_text"]
            for k in [1, 5, 10]
        ]
        lines.append(
            "| " + name + " | " + " | ".join(f"{score:.2f}" for score in scores) + " |"
        )
    lines.extend(
        [
            "",
            "Recall values are percentages. Use the JSON for paired image-bootstrap intervals and input/model bindings.",
        ]
    )
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
