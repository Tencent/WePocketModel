"""Opt-in real-model sample check against an already running demo server."""

import argparse
import json
import time
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8094")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Evidence file outside samples, not for commit",
    )
    args = parser.parse_args()
    sample_dir = Path(__file__).resolve().parents[1] / "samples"
    manifest = json.loads((sample_dir / "manifest.json").read_text(encoding="utf-8"))
    results = []
    for sample in manifest["samples"]:
        start = time.monotonic()
        request = urllib.request.Request(
            args.url + "/extract",
            data=(sample_dir / sample["file"]).read_bytes(),
            headers={"Content-Type": "image/png", "X-Demo-Request": "1"},
        )
        with urllib.request.urlopen(request, timeout=360) as response:
            actual = json.load(response)
        comparisons = {
            key: actual.get(key) == value for key, value in sample["expected"].items()
        }
        comparisons.update(
            {
                "source." + key: actual.get("source", {}).get(key) == value
                for key, value in sample.get("expected_source", {}).items()
            }
        )
        results.append(
            {
                "sample": sample["id"],
                "seconds": round(time.monotonic() - start, 3),
                "expected": sample["expected"],
                "expected_source": sample.get("expected_source", {}),
                "field_matches": comparisons,
                "actual": actual,
            }
        )
        print(sample["id"], comparisons, flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"results": results}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    raise SystemExit(0 if all(all(r["field_matches"].values()) for r in results) else 1)


if __name__ == "__main__":
    main()
