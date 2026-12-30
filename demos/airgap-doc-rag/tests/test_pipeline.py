"""Offline unit tests for AirGapDocRAG hybrid recall, J-slot reranking, auto-tagging, and HTTP APIs."""

from __future__ import annotations

import base64
import io
import json
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.request
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

DEMO_DIR = Path(__file__).resolve().parents[1]
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import engine
import server as workbench_server
from engine import AirGapDocRAG, discover_pages
from report import render_html_report
from wepm_backend import MockWePMBackend


class AirGapDocRAGTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.tmp.name) / "cache"
        self.docs_dir = DEMO_DIR / "sample_docs"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_discover_bilingual_decks(self) -> None:
        title, pages = discover_pages(self.docs_dir)
        self.assertIn("StarBook Pro", title)
        self.assertEqual(len(pages), 11)
        self.assertEqual(pages[0].deck, "product_cn")
        self.assertEqual(pages[0].file, "zh_01_product_pricing.png")
        self.assertEqual(pages[1].file, "zh_02_network_topology.png")
        self.assertEqual(pages[5].deck, "benchmark_en")
        self.assertEqual(sum(1 for p in pages if p.deck == "benchmark_en"), 6)
        self.assertEqual(sum(1 for p in pages if p.deck == "product_cn"), 5)
        self.assertTrue(all(p.tags_zh for p in pages))

    def test_repeated_bm25_queries_only_tokenize_changed_pages(self) -> None:
        rag = AirGapDocRAG(MockWePMBackend(embedding_dim=128), self.docs_dir, cache_dir=self.cache_dir)
        page = rag.pages[0]
        page.lexical_text = "路由 10.0.0.1"
        before = asdict(page)
        with patch("engine._tokenize_for_bm25", wraps=engine._tokenize_for_bm25) as tokenize:
            full = rag._bm25_scores("路由 路由", [0, 1])
            self.assertEqual(tokenize.call_count, 3)  # query and two pages
            scoped = rag._bm25_scores("路由 路由", [0])
            self.assertEqual(tokenize.call_count, 4)
            self.assertNotEqual(scoped[0], full[0])
            self.assertEqual(asdict(page), before)

            page.tags.append("specialsku")
            edited = rag._bm25_scores("specialsku", [0, 1])
            self.assertGreater(edited[0], 0.0)
            self.assertEqual(tokenize.call_count, 6)

            page.lexical_text = "替换文本"
            rag.pages.reverse()
            moved = rag._bm25_scores("替换", [len(rag.pages) - 1])
            self.assertGreater(moved[len(rag.pages) - 1], 0.0)
            self.assertEqual(tokenize.call_count, 8)

    def test_upload_before_first_query_keeps_page_indices_aligned(self) -> None:
        rag = AirGapDocRAG(MockWePMBackend(embedding_dim=128), self.docs_dir, cache_dir=self.cache_dir)
        original_count = len(rag.pages)
        upload = rag.add_page_image(Path(rag.pages[0].path), auto_tag=False)

        trace = rag.ask("pricing", source_scope="uploaded", top_k=1)
        self.assertEqual([candidate.page for candidate in trace.candidates], [upload.page])
        self.assertEqual(len(rag.tile_embeddings), original_count + 1)
        self.assertEqual(len(rag.embeddings), original_count + 1)

        rag.remove_page(upload.page)
        self.assertEqual(len(rag.tile_embeddings), original_count)
        self.assertEqual(len(rag.embeddings), original_count)

    def test_incremental_multi_view_index_cache(self) -> None:
        backend = MockWePMBackend(embedding_dim=128)
        rag = AirGapDocRAG(backend, self.docs_dir, cache_dir=self.cache_dir)

        first = rag.build_index()
        self.assertEqual(first["encoded_pages"], 11)
        self.assertEqual(first["cache_hits"], 0)
        self.assertEqual(first["views_per_page"], 5)

        second = rag.build_index()
        self.assertEqual(second["encoded_pages"], 0)
        self.assertEqual(second["cache_hits"], 11)

    def test_stale_page_order_never_relabels_cached_vectors(self) -> None:
        rag = AirGapDocRAG(MockWePMBackend(embedding_dim=128), self.docs_dir, cache_dir=self.cache_dir)
        rag.build_index()
        original = rag.tile_embeddings.copy()
        _, metadata = rag._cache_paths()
        old_metadata = metadata.read_bytes()

        # Simulate interruption between writing a reordered archive and its metadata.
        rag.pages.reverse()
        rag.build_index(force=True)
        metadata.write_bytes(old_metadata)
        rag.pages.reverse()
        rag.build_index()

        np.testing.assert_array_equal(rag.tile_embeddings, original)
        self.assertEqual(rag.build_index()["cache_hits"], len(rag.pages))

    def test_hybrid_recall_rerank_and_abstain(self) -> None:
        backend = MockWePMBackend(embedding_dim=128)
        rag = AirGapDocRAG(backend, self.docs_dir, cache_dir=self.cache_dir)
        rag.build_index()

        hit = rag.ask("10.88.10.10 拓扑", top_k=4, gate_threshold=0.50)
        self.assertFalse(hit.abstained)
        self.assertIn(2, hit.cited_pages)
        self.assertEqual(hit.candidates[0].page, 2)
        self.assertEqual(hit.candidates[0].rerank_rank, 1)

        trace = rag.ask(
            "What is the CEO's residential street address and Q1 2027 stock buyback budget?",
            top_k=4,
            gate_threshold=0.50,
        )
        self.assertTrue(trace.abstained)
        self.assertEqual(trace.final_route, "abstain")
        self.assertEqual(trace.timings["decide_route_s"], 0.0)
        self.assertEqual(trace.timings["decide_score_s"], 0.0)
        self.assertEqual(trace.timings["generate_s"], 0.0)

        forced = rag.ask(
            "What is the CEO's residential street address and Q1 2027 stock buyback budget?",
            top_k=4,
            gate_threshold=0.50,
            force_generate=True,
        )
        self.assertFalse(forced.abstained)
        self.assertEqual(len(forced.cited_pages), 1)

    def test_html_report_renders_compact_and_valid(self) -> None:
        backend = MockWePMBackend(embedding_dim=128)
        rag = AirGapDocRAG(backend, self.docs_dir, cache_dir=self.cache_dir)
        idx = rag.build_index()
        trace = rag.ask("What was Q3 2026 revenue?", top_k=4)

        out_html = Path(self.tmp.name) / "report.html"
        render_html_report(
            deck_title=rag.deck_title,
            runtime_info=asdict(backend.info),
            index_stats=idx,
            pages=[asdict(p) for p in rag.pages],
            traces=[trace.to_dict()],
            output_path=out_html,
        )
        content = out_html.read_text(encoding="utf-8")
        self.assertIn("AirGapDocRAG Inspection Report", content)
        self.assertIn("const PAGE_IMAGES =", content)

    def test_workbench_endpoints_and_auto_tagging(self) -> None:
        backend = MockWePMBackend(embedding_dim=128)
        rag = AirGapDocRAG(backend, self.docs_dir, cache_dir=self.cache_dir)
        rag.build_index()

        started = threading.Event()
        holder: dict[str, object] = {}

        def _serve() -> None:
            orig_cls = workbench_server.ThreadingHTTPServer

            class CapturingServer(orig_cls):
                def __init__(self, addr, handler_cls):
                    super().__init__(addr, handler_cls)
                    holder["port"] = self.server_address[1]
                    holder["server"] = self
                    started.set()

            workbench_server.ThreadingHTTPServer = CapturingServer
            try:
                workbench_server.run_workbench_server(rag, host="127.0.0.1", port=0)
            finally:
                workbench_server.ThreadingHTTPServer = orig_cls

        thread = threading.Thread(target=_serve, daemon=True)
        thread.start()
        self.assertTrue(started.wait(timeout=5))
        port = int(holder["port"])

        def post_json(path: str, payload: dict) -> dict:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                self.assertEqual(r.status, 200)
                return json.loads(r.read().decode("utf-8"))

        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
                html = r.read().decode("utf-8")
                self.assertIn("zh_01_product_pricing.png", html)
                self.assertNotIn("id=\"tab-jev\"", html)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/page/1?thumb=1", timeout=5) as r:
                self.assertEqual(r.headers.get("Content-Type"), "image/jpeg")
                self.assertTrue(r.read().startswith(b"\xff\xd8\xff"))

            rag_resp = post_json("/api/ask", {"query": "拿货底价", "scope": "product_cn"})
            self.assertTrue(all(1 <= c["page"] <= 5 for c in rag_resp["candidates"]))

            sel_resp = post_json("/api/ask", {"query": "拿货底价", "scope": "all", "allowed_pages": [1, 2]})
            self.assertTrue(all(c["page"] in (1, 2) for c in sel_resp["candidates"]))

            png_bytes = (self.docs_dir / "zh_01_product_pricing.png").read_bytes()
            data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
            up = post_json("/api/upload", {"filename": "价格测试页.png", "data_url": data_url})
            self.assertEqual(up["page"], 12)
            self.assertEqual(up["page_count"], 1)
            self.assertGreaterEqual(len(up["auto_labels"]), 1)

            # Verify searching across 'all' finds both built-in Page 2 and uploaded Page 12
            all_resp = post_json("/api/ask", {"query": "拓扑", "scope": "all"})
            self.assertIn(2, [c["page"] for c in all_resp["candidates"]])

            # Verify live NDJSON stage streaming endpoint emits recall -> decide -> done
            stream_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/ask-stream",
                data=json.dumps({"query": "拓扑", "scope": "all"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(stream_req, timeout=10) as resp:
                events = [json.loads(line) for line in resp.read().decode("utf-8").splitlines() if line.strip()]
            self.assertEqual([e["event"] for e in events], ["recall", "decide", "done"])
            self.assertIn(2, events[0]["pages"])
            self.assertEqual(events[2]["trace"]["final_route"], "single_page_qa")

            if shutil.which("pdftoppm"):
                img1 = Image.open(self.docs_dir / "zh_01_product_pricing.png").convert("RGB")
                img2 = Image.open(self.docs_dir / "zh_02_network_topology.png").convert("RGB")
                pdf_buf = io.BytesIO()
                img1.save(pdf_buf, format="PDF", save_all=True, append_images=[img2])
                pdf_url = "data:application/pdf;base64," + base64.b64encode(pdf_buf.getvalue()).decode("ascii")
                pdf_up = post_json("/api/upload", {"filename": "测试文档.pdf", "data_url": pdf_url})
                self.assertEqual(pdf_up["page_count"], 2)
                self.assertEqual(pdf_up["pages"], [13, 14])

            vs = post_json("/api/image-search", {"filename": "crop.png", "data_url": data_url, "scope": "all"})
            self.assertGreaterEqual(len(vs["matches"]), 1)
            self.assertTrue(vs["matches"][0]["doc_name"].endswith((".pptx", ".pdf", ".png")))

            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/sample-office/sample_pricing_v2_promo.pptx?lang=zh",
                timeout=10,
            ) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("attachment", resp.headers.get("Content-Disposition", ""))
                self.assertGreater(len(resp.read()), 30_000)

            if (shutil.which("soffice") or shutil.which("libreoffice")) and shutil.which("pdftoppm"):
                imp = post_json(
                    "/api/import-sample-office",
                    {"file": "sample_pricing_v2_promo.pptx", "lang": "zh"},
                )
                self.assertEqual(imp["page_count"], 2)
                self.assertIn(".pptx", imp["doc_name"])
                self.assertEqual(len(imp["auto_labels"]), 2)

            ana = post_json("/api/analyze", {"page": 1, "mode": "ocr_table", "lang": "zh"})
            self.assertEqual(ana["page"], 1)
            self.assertIn("text", ana)

            cmp_res = post_json("/api/compare", {"page_a": 1, "page_b": 3, "lang": "zh"})
            self.assertEqual(cmp_res["pages"], [1, 3])

            del_one = post_json("/api/delete-page", {"page": 12})
            self.assertEqual(del_one["removed_pages"], [12])
            del_all = post_json("/api/delete-page", {"clear_uploaded": True})
            self.assertEqual(del_all["total_pages"], 11)
        finally:
            holder["server"].shutdown()
            thread.join(timeout=3)

    def test_preflight_rejects_bad_inputs_before_loading_model(self) -> None:
        import app as demo_app
        from unittest.mock import patch

        def fail_if_called(*_args, **_kwargs):
            raise AssertionError("Model backend must not load when preflight validation fails.")

        bad_img = Path(self.tmp.name) / "corrupt.png"
        bad_img.write_bytes(b"not-a-valid-png")
        missing_docs = Path(self.tmp.name) / "missing_dir"

        with patch.object(demo_app, "_create_backend", side_effect=fail_if_called):
            # 1. Corrupt query image rejected before model load
            rc1 = demo_app.main(["ask", "--docs", str(self.docs_dir), "--query", "test", "--query-image", str(bad_img)])
            self.assertEqual(rc1, 2)
            # 2. Missing docs directory rejected before model load
            rc2 = demo_app.main(["serve", "--docs", str(missing_docs)])
            self.assertEqual(rc2, 2)
            # 3. Blank query rejected before model load
            rc3 = demo_app.main(["ask", "--docs", str(self.docs_dir), "--query", "   "])
            self.assertEqual(rc3, 2)

    def test_mlx_backend_auto_detection_without_torch(self) -> None:
        import types
        from unittest.mock import patch
        from wepm_backend import ResidentWePMBackend

        mlx_dir = Path(self.tmp.name) / "WePocketModel1.0-2B-MLX"
        rt_dir = mlx_dir / "runtime" / "wepm_mlx"
        rt_dir.mkdir(parents=True)
        (rt_dir / "__init__.py").write_text("", encoding="utf-8")
        (rt_dir / "runtime.py").write_text(
            "class WePMRuntime:\n"
            "    def __init__(self, model_dir, dtype=None, quantize_bits=None):\n"
            "        self.model_dir = model_dir\n"
            "        self.quantize_bits = quantize_bits\n"
            "        self.config = {'unimodel_embedding_mrl_dims': [128, 1024], 'unimodel_embedding_dim': 1024}\n"
            "    def embed(self, content, dims=None):\n"
            "        d = (dims or [1024])[0]\n"
            "        return {'embeddings': {str(d): [0.1] * d}, 'seconds': 0.01, 'input': {'native_visual_tokens': [], 'compact_visual_tokens': []}}\n"
            "    def decide(self, req, images=()):\n"
            "        return {'answers': {'q': {'noul': 0.9}}, 'candidate_count': 2, 'seconds': 0.01, 'input': {'native_visual_tokens': [], 'compact_visual_tokens': []}}\n"
            "    def generate(self, content, max_new_tokens=64):\n"
            "        return {'text': 'mlx ok', 'seconds': 0.02, 'input': {'native_visual_tokens': [], 'compact_visual_tokens': []}}\n"
            "    def close(self):\n"
            "        pass\n",
            encoding="utf-8",
        )

        fake_mx = types.ModuleType("mlx.core")
        fake_mx.bfloat16 = "bfloat16"
        fake_mlx = types.ModuleType("mlx")
        fake_mlx.core = fake_mx

        with patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.core": fake_mx, "torch": None}):
            backend = ResidentWePMBackend(model=str(mlx_dir), embedding_dim=1024, mlx_quantize_bits=4)
            try:
                self.assertEqual(backend.info.backend, "mlx")
                self.assertEqual(backend.info.device, "apple-silicon")
                self.assertEqual(backend.info.precision, "int4")
                emb = backend.embed([{"type": "text", "text": "hello"}])
                self.assertEqual(len(emb["vector"]), 1024)
                dec = backend.decide({"state": "s", "questions": {"q": {"type": "noul"}}}, images=[self.docs_dir / "zh_01_product_pricing.png"])
                self.assertAlmostEqual(dec["answers"]["q"]["noul"], 0.9)
                gen = backend.generate([{"type": "text", "text": "hi"}], max_new_tokens=16)
                self.assertEqual(gen["text"], "mlx ok")
            finally:
                backend.close()
                sys.modules.pop("wepm_mlx", None)
                sys.modules.pop("wepm_mlx.runtime", None)


if __name__ == "__main__":
    unittest.main()
