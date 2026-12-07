#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare a local FP32 copy for the existing CPU runtime; no downloads."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def repack(path, destination):
    """Stream a trusted release safetensors file, checking every converted value."""
    with path.open("rb") as source:
        header_size = struct.unpack("<Q", source.read(8))[0]
        if not 0 < header_size <= 100 * 1024 * 1024:
            raise ValueError("invalid safetensors header size")
        header = json.loads(source.read(header_size))
        data_start = 8 + header_size
        converted = {"__metadata__": {**header.get("__metadata__", {}), "format": "pt"}}
        offset = 0
        for name, value in header.items():
            if name == "__metadata__":
                continue
            if value["dtype"] not in {"BF16", "F32"}:
                raise ValueError(f"unsupported dtype: {value['dtype']}")
            count = math.prod(value["shape"])
            begin, end = value["data_offsets"]
            width = 2 if value["dtype"] == "BF16" else 4
            if (count < 0 or begin < 0 or end - begin != count * width
                    or data_start + end > path.stat().st_size):
                raise ValueError("invalid tensor shape or byte offsets")
            converted[name] = {"dtype": "F32", "shape": value["shape"],
                               "data_offsets": [offset, offset + count * 4]}
            offset += count * 4
        encoded = json.dumps(converted, separators=(",", ":")).encode("utf-8")
        encoded += b" " * (-len(encoded) % 8)
        verified = 0
        with destination.open("xb") as target:
            target.write(struct.pack("<Q", len(encoded)))
            target.write(encoded)
            for name, value in header.items():
                if name == "__metadata__":
                    continue
                begin, end = value["data_offsets"]
                source.seek(data_start + begin)
                remaining = end - begin
                width = 2 if value["dtype"] == "BF16" else 4
                while remaining:
                    block = source.read(min(4 * 1024 * 1024, remaining))
                    if not block or len(block) % width:
                        raise ValueError("truncated tensor data")
                    remaining -= len(block)
                    if width == 2:
                        original = np.frombuffer(block, dtype="<u2")
                        bits = original.astype("<u4") << 16
                        if (not np.isfinite(bits.view("<f4")).all()
                                or not np.array_equal(bits >> 16, original)):
                            raise ValueError("nonfinite or inexact BF16 conversion")
                        target.write(bits.tobytes())
                        verified += len(bits)
                    else:
                        if not np.isfinite(np.frombuffer(block, dtype="<f4")).all():
                            raise ValueError("nonfinite FP32 tensor")
                        target.write(block)
                        verified += len(block) // 4
    return {"file": path.name, "source_sha256": digest(path),
            "target_sha256": digest(destination), "target_bytes": destination.stat().st_size,
            "elements_verified": verified}


def refresh_metadata(target, weights):
    """Describe the prepared bytes, preserving source digests in the verification report."""
    records = {weight["file"]: weight for weight in weights}
    index_path = target / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        headers = {}
        for shard in sorted(set(index["weight_map"].values())):
            if shard not in records:
                raise ValueError(f"index references an unprepared shard: {shard}")
            with (target / shard).open("rb") as stream:
                size = struct.unpack("<Q", stream.read(8))[0]
                headers[shard] = json.loads(stream.read(size))
        # Only indexed backbone tensor payload: no auxiliary weights or file headers.
        total = 0
        for name, shard in index["weight_map"].items():
            begin, end = headers[shard][name]["data_offsets"]
            total += end - begin
        index.setdefault("metadata", {})["total_size"] = total
        index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    manifest_path = target / "export_complete.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["shards"] = {
            name: {**manifest.get("shards", {}).get(name, {}),
                   "bytes": weight["target_bytes"], "sha256": weight["target_sha256"]}
            for name, weight in records.items()
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def prepare(source, target):
    source, target = Path(source).expanduser().resolve(), Path(target).expanduser()
    if not source.is_dir() or not (source / "config.json").is_file():
        raise ValueError("source must be a complete local release checkpoint")
    resolved_target = target.resolve()
    if source == resolved_target or source in resolved_target.parents or os.path.lexists(target):
        raise ValueError("target must be a new directory outside the source")
    target = resolved_target
    weights = sorted(source.glob("*.safetensors"))
    if not weights:
        raise ValueError("source contains no safetensors weights")
    target.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=f".{target.name}.tmp-") as directory:
        staging = Path(directory)
        for path in sorted(source.iterdir()):
            if path in weights:
                record = repack(path, staging / path.name)
                results.append(record)
                print(json.dumps(record), flush=True)
            elif path.is_file():
                shutil.copy2(path, staging / path.name)
            elif path.name == "runtime_sources":
                shutil.copytree(path, staging / path.name)
        refresh_metadata(staging, results)
        # The caller must keep this path exclusive through the check and rename.
        if os.path.lexists(target):
            raise FileExistsError(f"target appeared during preparation: {target}")
        staging.rename(target)
    return {"method": "Finite BF16 -> FP32 via uint32(bits) << 16; F32 copied unchanged; "
                      "every element checked, source chunks <= 4 MiB. No model is loaded.",
            "weights": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--verification", required=True, type=Path,
                        help="new JSON report path outside the target checkpoint")
    args = parser.parse_args()
    if args.verification.exists() or args.verification.resolve().is_relative_to(args.target.resolve()):
        parser.error("verification must be a new file outside the target")
    try:
        record = prepare(args.source, args.target)
        args.verification.parent.mkdir(parents=True, exist_ok=True)
        with args.verification.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(record, indent=2) + "\n")
    except (OSError, ValueError, KeyError, struct.error) as error:
        parser.error(str(error))
    print("Prepared an exact FP32 copy; source files are unchanged.")


if __name__ == "__main__":
    main()
