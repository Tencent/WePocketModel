#!/usr/bin/env python3
"""Command-line entry point for the local UI regression triage demo."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from engine import InputError, RegressionEngine, _files
from report import issue_draft, markdown_report, write_html
from server import make_server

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


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    baseline = Path(args.baseline).expanduser()
    candidate = Path(args.candidate).expanduser()
    try:
        baseline_files, candidate_files = _files(baseline), _files(candidate)
    except (InputError, ValueError) as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2
    if args.check_inputs:
        print(json.dumps({"ok": True, "baseline": len(baseline_files), "candidate": len(candidate_files)}, indent=2))
        return 0
    engine = RegressionEngine(model=args.model, backend_name=args.backend, device=args.device, quantize_bits=args.mlx_quantize_bits)
    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    try:
        batch = engine.run(str(baseline), str(candidate), gate_threshold=args.gate_threshold, generate=not args.no_generate, single_roi=args.single_roi, progress=lambda stage, detail=None: print(f"[{stage}] {detail or ''}"))
        engine.persist_roi_crops(output, asset_root=DEMO_DIR)
        json_path = Path(args.json_path).expanduser() if args.json_path else output / "result.json"
        md_path = Path(args.markdown_path).expanduser() if args.markdown_path else output / "report.md"
        html_path = Path(args.html_path).expanduser() if args.html_path else output / "report.html"
        issue_path = Path(args.issue_path).expanduser() if args.issue_path else output / "issue.md"
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(batch, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        md_path.write_text(markdown_report(batch), encoding="utf-8")
        issue_path.write_text(issue_draft(batch), encoding="utf-8")
        write_html(batch, html_path, asset_root=DEMO_DIR, crop_root=output / "roi_crops")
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
        if not args.serve:
            engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
