"""Convert all original RSITMD image/caption pairs for this standalone demo."""

import argparse
import hashlib
import json
import shutil
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    images_dir = args.output / "images"
    images_dir.mkdir()
    with zipfile.ZipFile(args.zip) as archive:
        metadata = next(
            n for n in archive.namelist() if n.endswith("dataset_RSITMD.json")
        )
        source = json.loads(archive.read(metadata))["images"]
        members = {
            Path(n).name: n
            for n in archive.namelist()
            if "/images/" in "/" + n and not n.endswith("/")
        }
        captions = []
        positives = defaultdict(set)
        for row in source:
            filename = row["filename"]
            if Path(filename).name != filename:
                raise ValueError(f"Invalid image filename: {filename}")
            with (
                archive.open(members[filename]) as src,
                (images_dir / filename).open("wb") as dst,
            ):
                shutil.copyfileobj(src, dst)
            for sentence in row["sentences"]:
                text = sentence["raw"].strip()
                if not text:
                    raise ValueError(f"Empty caption for {filename}")
                key = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
                positives[key].add(filename)
                captions.append((text, key))
    with (args.output / "embed.jsonl").open("w") as target:
        for text, key in captions:
            # Preserve every caption; shared captions retain all known positives.
            record = {
                "query": text,
                "positives": [
                    [{"type": "image", "path": f"images/{name}"}]
                    for name in sorted(positives[key])
                ],
            }
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
    digest = hashlib.sha256()
    with args.zip.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    summary = {
        "source": str(args.zip.resolve()),
        "sha256": digest.hexdigest(),
        "images": len(source),
        "caption_rows": len(captions),
        "source_splits_included": dict(Counter(row.get("split") for row in source)),
        "max_known_positives_per_caption": max(map(len, positives.values())),
        "scope": "Standalone demonstration: all source splits included by user request; no evaluation-isolation filtering or held-out evaluation.",
    }
    (args.output / "source.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
