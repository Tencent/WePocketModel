#!/usr/bin/env python3
"""AirGapDocRAG — Single-model air-gapped multimodal document RAG with WePocketModel.

Commands:
  ask    Answer a single question over local slides/PDFs and optionally export HTML/JSON.
  eval   Run the bundled evaluation suite and export an interactive HTML report.
  serve  Launch a zero-dependency local Web workbench with one resident WePM model.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

DEMO_DIR = Path(__file__).resolve().parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from PIL import Image

from engine import IMAGE_EXTENSIONS, OFFICE_EXTENSIONS, PDF_EXTENSION, AirGapDocRAG
from report import render_html_report
from server import run_workbench_server
from wepm_backend import MockWePMBackend, ResidentWePMBackend


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default="tencent/WePocketModel1.0-2B",
        help="Hugging Face WePM model ID, local Transformers export, or CPU GGUF bundle.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Target device for Transformers backend: auto, cuda:0, or cpu.",
    )
    parser.add_argument(
        "--docs",
        type=Path,
        default=DEMO_DIR / "sample_docs",
        help="Directory of slide/document images or a single PDF/image file.",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=1024,
        help="MRL embedding dimension (e.g. 1024 or checkpoint full dimension).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Initial candidate pages inspected by J-slot before adaptive cascade expansion.",
    )
    parser.add_argument(
        "--gate-threshold",
        type=float,
        default=0.50,
        help="Minimum WePM noul relevance probability required to keep a retrieved page.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=220,
        help="Maximum generated tokens for grounded answers (1-512).",
    )
    parser.add_argument(
        "--min-free-gib",
        type=float,
        default=None,
        help="Override CUDA free memory threshold in GiB.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="CPU compute threads for GGUF backend.",
    )
    parser.add_argument(
        "--gguf-variant",
        choices=["q4", "bf16"],
        default="q4",
        help="GGUF language weights variant on CPU.",
    )
    parser.add_argument("--gguf-library", type=Path, default=None)
    parser.add_argument("--context-size", type=int, default=4096)
    parser.add_argument(
        "--mlx-quantize-bits",
        type=int,
        choices=[4, 8],
        default=None,
        help="Optional weight quantization (4 or 8 bits) when using an Apple Silicon -MLX checkpoint.",
    )
    parser.add_argument("--revision", default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--index-cache", type=Path, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-model-code", action="store_true")
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="Ignore cached page vectors and re-encode all document pages.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic mock backend for plumbing/UI smoke tests only.",
    )


def _create_backend(args: argparse.Namespace) -> Any:
    if args.mock:
        return MockWePMBackend(embedding_dim=128)
    return ResidentWePMBackend(
        model=args.model,
        device=args.device,
        embedding_dim=args.embedding_dim,
        min_free_gib=args.min_free_gib,
        threads=args.threads,
        gguf_variant=args.gguf_variant,
        gguf_library=args.gguf_library,
        context_size=args.context_size,
        mlx_quantize_bits=args.mlx_quantize_bits,
        revision=args.revision,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        trust_model_code=args.trust_model_code,
    )


def _print_trace_summary(trace_dict: dict[str, Any], label: str | None = None) -> None:
    header = f"=== {label} ===" if label else "=== Query Result ==="
    print(f"\n{header}")
    print(f"Query:   {trace_dict['query']}")
    print(
        f"Route:   {trace_dict['final_route']} "
        f"(choice={trace_dict['router_probs']}) | "
        f"Sufficiency: L{trace_dict['sufficiency_level']} {trace_dict['sufficiency_label']} "
        f"(E={trace_dict['sufficiency_expected']}/3.0)"
    )
    print("Stage 1+2a Candidates (Coarse -> J-Slot Rerank):")
    for cand in trace_dict["candidates"]:
        status = "KEEP" if cand["gate_kept"] else "DROP"
        c_rk = cand.get("coarse_rank", 1)
        r_rk = cand.get("rerank_rank", 1)
        delta = cand.get("rank_delta", 0)
        promo = f" (+{delta})" if (cand["gate_kept"] and delta > 0) else ""
        print(
            f"  - Page {cand['page']:02d} [{status}] #{c_rk}->#{r_rk}{promo} | "
            f"sim={cand['cosine_score']:.4f} | noul={cand['gate_prob']:.4f} | {cand['title']}"
        )
    mgvb = trace_dict["mgvb_stats"]
    t = trace_dict["timings"]
    print(
        f"MGVB:    {mgvb['native_visual_tokens']} -> {mgvb['compact_visual_tokens']} "
        f"visual tokens (-{mgvb['reduction_pct']}%)"
    )
    print(
        f"Timing:  total={t['total_s']}s "
        f"(embed={t['embed_query_s']}s, gate={t['decide_gate_s']}s, "
        f"route={t['decide_route_s']}s, score={t['decide_score_s']}s, gen={t['generate_s']}s)"
    )
    print(f"Answer:  {trace_dict['answer']}")


def _verify_decodable_image(path: Path, label: str) -> None:
    if not path.is_file():
        raise ValueError(f"{label} does not exist: {path}")
    try:
        with Image.open(path) as img:
            img.load()
    except Exception as exc:
        raise ValueError(f"Failed to decode {label} ({path}): {exc}") from exc


def _preflight_validate(args: argparse.Namespace) -> None:
    """Validate CLI inputs and image readability before loading model weights."""
    if not (1 <= int(args.top_k) <= 8):
        raise ValueError(f"--top-k must be between 1 and 8, got {args.top_k}")
    if not (0.0 <= float(args.gate_threshold) <= 1.0):
        raise ValueError(f"--gate-threshold must be between 0.0 and 1.0, got {args.gate_threshold}")
    if not (1 <= int(args.max_new_tokens) <= 1024):
        raise ValueError(f"--max-new-tokens must be between 1 and 1024, got {args.max_new_tokens}")

    docs_path = Path(args.docs).expanduser()
    if not docs_path.exists():
        raise ValueError(f"--docs path does not exist: {docs_path}")
    supported = IMAGE_EXTENSIONS | OFFICE_EXTENSIONS | {PDF_EXTENSION}
    if docs_path.is_file():
        ext = docs_path.suffix.lower()
        if ext not in supported:
            raise ValueError(f"Unsupported --docs file format: {docs_path.name}")
        if ext in IMAGE_EXTENSIONS:
            _verify_decodable_image(docs_path, "--docs image")
    elif docs_path.is_dir():
        image_files = [p for p in docs_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        if not image_files:
            raise ValueError(f"No supported document images found in --docs directory: {docs_path}")

    if args.command == "ask":
        if not str(args.query or "").strip():
            raise ValueError("--query must not be empty.")
        if args.query_image is not None:
            _verify_decodable_image(Path(args.query_image).expanduser(), "--query-image")
    elif args.command == "eval":
        qpath = Path(args.queries).expanduser()
        if not qpath.is_file():
            raise ValueError(f"--queries file does not exist: {qpath}")
        try:
            suite = json.loads(qpath.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid JSON in --queries ({qpath}): {exc}") from exc
        if not isinstance(suite, list) or not suite or not all(isinstance(x, dict) and str(x.get("query", "")).strip() for x in suite):
            raise ValueError(f"--queries must be a non-empty JSON list of objects with non-empty 'query': {qpath}")
    elif args.command == "serve":
        if not (1 <= int(args.port) <= 65535):
            raise ValueError(f"--port must be between 1 and 65535, got {args.port}")
        if args.queries is not None and Path(args.queries).expanduser().is_file():
            try:
                parsed = json.loads(Path(args.queries).expanduser().read_text(encoding="utf-8"))
                if not isinstance(parsed, list):
                    raise ValueError("must be a JSON list")
            except Exception as exc:
                raise ValueError(f"Invalid --queries JSON ({args.queries}): {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AirGapDocRAG: Single-model air-gapped multimodal document RAG powered by WePocketModel."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="Ask one question over a local slide/PDF/PPTX deck.")
    _add_model_args(p_ask)
    p_ask.add_argument("--query", required=True, help="Question to ask the local documents.")
    p_ask.add_argument("--query-image", type=Path, default=None, help="Optional query image.")
    p_ask.add_argument(
        "--scope",
        default="all",
        choices=["all", "product_cn", "confidential_cn", "benchmark_en", "uploaded"],
        help="Optional deck scope filter.",
    )
    p_ask.add_argument("--json-out", type=Path, default=None, help="Write structured trace JSON.")
    p_ask.add_argument("--html-out", type=Path, default=None, help="Write interactive HTML report.")

    p_eval = sub.add_parser("eval", help="Run a JSON suite of queries and generate a report.")
    _add_model_args(p_eval)
    p_eval.add_argument(
        "--queries",
        type=Path,
        default=DEMO_DIR / "sample_queries.json",
        help="Path to JSON query suite.",
    )
    p_eval.add_argument("--json-out", type=Path, default=None, help="Write full evaluation JSON.")
    p_eval.add_argument("--html-out", type=Path, default=None, help="Write interactive HTML report.")

    p_serve = sub.add_parser("serve", help="Start the local Web workbench with resident WePM.")
    _add_model_args(p_serve)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7860)
    p_serve.add_argument(
        "--queries",
        type=Path,
        default=DEMO_DIR / "sample_queries.json",
        help="Optional sample queries displayed as quick buttons in the UI.",
    )

    args = parser.parse_args(argv)
    try:
        _preflight_validate(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    backend = _create_backend(args)
    try:
        rag = AirGapDocRAG(backend, args.docs, cache_dir=args.index_cache)
        idx_stats = rag.build_index(force=args.force_reindex)
        info = asdict(backend.info)
        print(
            f"[WePM Ready] model={info['model_spec']} backend={info['backend']} "
            f"device={info['device']} precision={info['precision']} "
            f"load={info['load_seconds']:.2f}s | indexed={idx_stats['total_pages']} pages "
            f"(encoded={idx_stats['encoded_pages']}, cached={idx_stats['cache_hits']}, "
            f"{idx_stats['index_seconds']}s)",
            flush=True,
        )

        if args.command == "serve":
            samples = (
                json.loads(args.queries.read_text(encoding="utf-8"))
                if args.queries and args.queries.is_file()
                else []
            )
            run_workbench_server(rag, host=args.host, port=args.port, sample_queries=samples)
            return 0

        traces: list[dict[str, Any]] = []
        if args.command == "ask":
            trace = rag.ask(
                args.query,
                query_image=args.query_image,
                top_k=args.top_k,
                gate_threshold=args.gate_threshold,
                max_new_tokens=args.max_new_tokens,
                source_scope=args.scope,
            )
            d = trace.to_dict()
            traces.append(d)
            _print_trace_summary(d)
        elif args.command == "eval":
            suite = json.loads(args.queries.read_text(encoding="utf-8"))
            for item in suite:
                trace = rag.ask(
                    item["query"],
                    top_k=args.top_k,
                    gate_threshold=args.gate_threshold,
                    max_new_tokens=args.max_new_tokens,
                    source_scope=str(item.get("deck") or "all"),
                )
                d = trace.to_dict()
                d["meta"] = {
                    "id": item.get("id"),
                    "category": item.get("category"),
                    "expected_pages": item.get("expected_pages", []),
                    "expected_route": item.get("expected_route"),
                    "expected_facts": item.get("expected_facts", []),
                }
                traces.append(d)
                _print_trace_summary(d, label=f"{item.get('id')} ({item.get('category')})")

        pages_dict = [asdict(p) for p in rag.pages]
        payload = {
            "deck_title": rag.deck_title,
            "runtime": info,
            "index_stats": idx_stats,
            "pages": [{"page": p["page"], "title": p["title"], "file": p["file"]} for p in pages_dict],
            "traces": traces,
        }
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"\nSaved JSON trace -> {args.json_out}")
        if args.html_out:
            out_html = render_html_report(
                deck_title=rag.deck_title,
                runtime_info=info,
                index_stats=idx_stats,
                pages=pages_dict,
                traces=traces,
                output_path=args.html_out,
            )
            print(f"Saved HTML report -> {out_html}")
        return 0
    finally:
        backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
