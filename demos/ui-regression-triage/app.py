#!/usr/bin/env python3
"""Command-line entry point for the local UI regression triage demo."""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path
from stat import S_ISDIR

from engine import InputError, RegressionEngine, _files
from report import issue_draft, markdown_report, write_html
from server import make_server
from wepm_backend import BackendError, ImagePreflightError

DEMO_DIR = Path(__file__).resolve().parent


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Local WePocketModel UI regression triage")
    result.add_argument("--baseline", default="sample_screens/baseline", help="baseline screenshot directory")
    result.add_argument("--candidate", default="sample_screens/candidate", help="candidate screenshot directory")
    result.add_argument("--model", help="local WePM checkpoint directory or GGUF file")
    result.add_argument("--backend", choices=("auto", "mlx", "transformers", "gguf"), default="auto")
    result.add_argument("--device", default="cpu")
    result.add_argument("--mlx-quantize-bits", type=int, choices=(4, 8), default=None)
    result.add_argument("--gate-threshold", type=float, default=.15)
    result.add_argument("--output", default="output", help="output directory")
    result.add_argument("--json", dest="json_path", help="write batch JSON to this path")
    result.add_argument("--markdown", dest="markdown_path", help="write Markdown report to this path")
    result.add_argument("--html", dest="html_path", help="write standalone HTML report to this path")
    result.add_argument("--issue", dest="issue_path", help="write local issue draft to this path")
    result.add_argument("--single-roi", action="store_true", help="use only the primary Diff-ROI for ablation (default: up to two)")
    result.add_argument("--no-generate", action="store_true", help="skip generation during the initial run")
    result.add_argument("--check-inputs", action="store_true", help="decode and validate both screenshot directories, then exit")
    result.add_argument("--serve", action="store_true", help="serve the workbench after the run")
    result.add_argument("--host", default="127.0.0.1")
    result.add_argument("--port", type=int, default=8765)
    return result


def _resolve_output(path: Path) -> Path:
    try:
        return path.resolve()
    except RuntimeError as exc:  # Python < 3.13 raises RuntimeError for symlink loops.
        raise ValueError(f"cannot resolve output path: {path}") from exc


def _output_key(path: Path) -> Path:
    """Compare resolved filenames using the containing volume's case behaviour."""
    # Probe an existing directory using a spelling change, without writing a file.
    for parent in path.parents:
        alternate = parent.name.swapcase()
        if alternate == parent.name or not parent.is_dir():
            continue
        alias = parent.with_name(alternate)
        if alias.exists() and alias.samefile(parent):
            return Path(unicodedata.normalize("NFC", str(path)).casefold())
        break
    return path


def _output_directories(output: Path, reports: tuple[Path, ...]) -> tuple[Path, ...]:
    """Check destinations before inference without creating any directories."""
    crop_root = output / "roi_crops"
    if crop_root.is_symlink() or (crop_root.exists() and not crop_root.is_dir()):
        raise ValueError(f"expected a local directory for ROI crops: {crop_root}")
    reserved = _output_key(_resolve_output(crop_root))
    destinations = set()
    existing = set()
    for path in reports:
        resolved = _resolve_output(path)
        target = _output_key(resolved)
        if target == reserved or reserved in target.parents:
            raise ValueError(f"reserved ROI crop directory: {crop_root}")
        # Non-strict resolve() can leave loops unresolved on Python 3.13+.
        try:
            # A missing component in new/../existing can hide a hard link until mkdir.
            stat = resolved.stat()
        except FileNotFoundError:
            pass
        else:
            if S_ISDIR(stat.st_mode):
                raise IsADirectoryError(f"expected a report file, got a directory: {path}")
            identity = stat.st_dev, stat.st_ino
            if identity in existing:
                raise ValueError("use a separate file for each report")
            existing.add(identity)
        if target in destinations:
            raise ValueError("use a separate file for each report")
        destinations.add(target)

    # Check the actual mkdir chain too, including paths containing '..'.
    directories = dict.fromkeys([output] + [path.parent for path in reports])
    for directory in directories:
        for parent in (directory, *directory.parents):
            if parent.exists() or parent.is_symlink():
                if not parent.is_dir():
                    raise NotADirectoryError(f"expected an output directory: {parent}")
                break
            if _output_key(_resolve_output(parent)) in destinations:
                raise ValueError(f"cannot use a report path as a directory: {parent}")
    return tuple(directories)


def _check_report_writes(reports: tuple[Path, ...], batch: dict) -> None:
    """Check actual destinations after mkdir, before writing the first report."""
    existing = set()
    for path in reports:
        try:
            info = path.stat()
        except FileNotFoundError:
            if path.is_symlink() and not _resolve_output(path).parent.is_dir():
                raise ValueError(f"missing target directory for report link: {path}")
            continue
        existing.add((info.st_dev, info.st_ino))
    if not existing:
        return
    sources = {pair[side] for pair in batch["pairs"] for side in ("baseline", "candidate")}
    for group in ("unmatched_baseline", "unmatched_candidate"):
        sources.update(item["path"] for item in batch[group])
    for source in sources:
        info = Path(source).stat()
        if (info.st_dev, info.st_ino) in existing:
            raise ValueError(f"report would overwrite an input screenshot: {source}")


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    baseline = Path(args.baseline).expanduser()
    candidate = Path(args.candidate).expanduser()
    if args.check_inputs:
        try:
            baseline_files, candidate_files = _files(baseline), _files(candidate)
        except (InputError, ImagePreflightError) as exc:
            print(f"input error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"ok": True, "baseline": len(baseline_files), "candidate": len(candidate_files)}, indent=2))
        return 0
    # Fail on conflicting output paths before spending time loading a model.
    output = Path(args.output).expanduser()
    json_path = Path(args.json_path).expanduser() if args.json_path else output / "result.json"
    md_path = Path(args.markdown_path).expanduser() if args.markdown_path else output / "report.md"
    html_path = Path(args.html_path).expanduser() if args.html_path else output / "report.html"
    issue_path = Path(args.issue_path).expanduser() if args.issue_path else output / "issue.md"
    reports = (json_path, md_path, html_path, issue_path)
    try:
        directories = _output_directories(output, reports)
    except (OSError, ValueError) as exc:
        print(f"output error: {exc}", file=sys.stderr)
        return 2
    # run() preflights both directories before the lazy backend loads weights.
    engine = RegressionEngine(model=args.model, backend_name=args.backend, device=args.device, quantize_bits=args.mlx_quantize_bits)
    try:
        try:
            batch = engine.run(str(baseline), str(candidate), gate_threshold=args.gate_threshold, generate=not args.no_generate, single_roi=args.single_roi, progress=lambda stage, detail=None: print(f"[{stage}] {detail or ''}"))
        except (InputError, ImagePreflightError) as exc:
            print(f"input error: {exc}", file=sys.stderr)
            return 2
        except BackendError as exc:
            print(f"backend error: {exc}", file=sys.stderr)
            return 1
        try:
            for directory in directories:
                directory.mkdir(parents=True, exist_ok=True)
            _check_report_writes(reports, batch)
            engine.persist_roi_crops(output, asset_root=DEMO_DIR)
            json_path.write_text(json.dumps(batch, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            md_path.write_text(markdown_report(batch), encoding="utf-8")
            issue_path.write_text(issue_draft(batch), encoding="utf-8")
            write_html(batch, html_path, asset_root=DEMO_DIR, crop_root=output / "roi_crops")
        except (OSError, ValueError) as exc:
            print(f"output error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"ok": True, "pairs": batch["summary"]["total"], "regressions": batch["summary"]["regressions"], "output": str(output)}, ensure_ascii=False))
        if args.serve:
            server = make_server(engine, batch, host=args.host, port=args.port, asset_root=DEMO_DIR, output_dir=output)
            print(f"workbench: http://{args.host}:{server.server_port}/", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
        return 0
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
