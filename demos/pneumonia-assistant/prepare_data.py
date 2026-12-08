"""Prepare a balanced PneumoniaMNIST+ pilot from the official training split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from prompts import DECISION_REQUEST

OFFICIAL_MD5 = "d6a3c71de1b945ea11211b03746c1fe1"


def load_dataset(path):
    path = Path(path)
    if hashlib.md5(path.read_bytes()).hexdigest() != OFFICIAL_MD5:
        raise ValueError("Expected the official pneumoniamnist_224.npz file (MD5 mismatch).")
    data = np.load(path, allow_pickle=False)
    for split, count in (("train", 4708), ("val", 524), ("test", 624)):
        if data[f"{split}_images"].shape != (count, 224, 224):
            raise ValueError(f"Unexpected {split} image array")
        labels = data[f"{split}_labels"].reshape(-1)
        if len(labels) != count or not np.isin(labels, [0, 1]).all():
            raise ValueError(f"Unexpected {split} labels")
    return data


def prepare(source, output, train_size=2000, seed=42):
    if train_size < 2 or train_size % 2:
        raise ValueError("train-size must be a positive even number")
    data = load_dataset(source)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    train_images = data["train_images"]
    labels = data["train_labels"].reshape(-1)
    rng = np.random.default_rng(seed)
    selected = []
    for label in (0, 1):
        available = np.flatnonzero(labels == label)
        selected.extend(rng.choice(available, train_size // 2, replace=False).tolist())
    rng.shuffle(selected)
    with (output / "train.jsonl").open("w") as stream:
        for index in selected:
            name = f"train-{index:05d}.png"
            Image.fromarray(train_images[index]).save(images / name)
            row = {
                "request": DECISION_REQUEST,
                "images": [f"images/{name}"],
                "label": "pneumonia" if labels[index] else "no_finding",
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "dataset": "PneumoniaMNIST+",
        "resolution": 224,
        "source_md5": OFFICIAL_MD5,
        "license": "CC BY 4.0",
        "source": "https://zenodo.org/records/10519652",
        "seed": seed,
        "train_count": len(selected),
        "train_class_counts": {"normal": train_size // 2, "pneumonia": train_size // 2},
        "train_indices": selected,
        "validation_count": 524,
        "test_count": 624,
        "decision_request": DECISION_REQUEST,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train-size", default=2000, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    result = prepare(args.npz, args.output, args.train_size, args.seed)
    print(json.dumps({k: v for k, v in result.items() if k != "train_indices"}, indent=2))


if __name__ == "__main__":
    main()
