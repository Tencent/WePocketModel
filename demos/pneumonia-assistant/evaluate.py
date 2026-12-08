"""Evaluate base or Decision LoRA on an untouched official MedMNIST split."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from mlx_backend import MLXBackend
from prepare_data import OFFICIAL_MD5, load_dataset
from prompts import DECISION_REQUEST


def binary_metrics(labels, scores, threshold=0.5):
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    predicted = scores >= threshold
    tp = int((predicted & labels).sum())
    tn = int((~predicted & ~labels).sum())
    fp = int((predicted & ~labels).sum())
    fn = int((~predicted & labels).sum())
    # Mann–Whitney AUROC, assigning tied scores their average rank.
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    end_ranks = counts.cumsum()
    ranks = (end_ranks - (counts - 1) / 2)[inverse]
    npos, nneg = int(labels.sum()), int((~labels).sum())
    auc = float((ranks[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    sensitivity, specificity = tp / npos, tn / nneg
    return {
        "auc": auc,
        "accuracy": (tp + tn) / len(labels),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "threshold": float(threshold),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--lora")
    parser.add_argument("--npz", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be between 0 and 1")
    data = load_dataset(args.npz)
    images, labels = data[f"{args.split}_images"], data[f"{args.split}_labels"].reshape(-1)
    backend = MLXBackend(args.model, args.lora)
    started = time.monotonic()
    scores = []
    for start in range(0, len(images), args.batch_size):
        chunk = images[start : start + args.batch_size]
        probabilities = backend.decision_batch(
            DECISION_REQUEST,
            [Image.fromarray(image) for image in chunk],
            use_lora=bool(args.lora),
        )
        index = list(DECISION_REQUEST["questions"]["q"]["criteria"]).index("pneumonia")
        scores.extend(probabilities[:, index].tolist())
        print(f"{args.split}: {len(scores)}/{len(images)}", flush=True)
    report = {
        "dataset": "PneumoniaMNIST+",
        "source_md5": OFFICIAL_MD5,
        "split": args.split,
        "count": len(labels),
        "model": args.model,
        "lora": args.lora,
        "runtime": "mlx",
        "request": DECISION_REQUEST,
        "metrics": binary_metrics(labels, scores, args.threshold),
        "seconds": time.monotonic() - started,
        "labels": labels.tolist(),
        "scores": scores,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
