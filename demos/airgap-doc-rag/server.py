"""Zero-dependency local HTTP workbench keeping one WePM model resident.

Exposes unified local document endpoints over ONE resident WePM backbone:
  POST /api/ask                  Hybrid Multimodal RAG (Embed + RRF -> J-Slot Rerank/Gate -> Generate)
  POST /api/image-search         Reverse screenshot-to-page lookup (Multi-region Embed)
  POST /api/analyze              Single-page Table-to-Markdown / Rules / Summary (Generate)
  POST /api/compare              Interleaved two-page version diff (Generate)
  POST /api/upload               Offline PDF/PPTX/DOCX/Image ingest + J-Slot auto-tagging
  POST /api/import-sample-office One-click import of bundled sample PPTX/PDF fixtures
"""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import shutil
import tempfile
import threading
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

from PIL import Image, ImageFile, ImageOps

from engine import (
    INGEST_CATEGORY_LABELS,
    OFFICE_EXTENSIONS,
    PDF_EXTENSION,
    AirGapDocRAG,
    extract_native_page_texts,
    rasterize_document,
)

DEMO_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = DEMO_DIR / "templates"
SAMPLE_OFFICE_DIR = DEMO_DIR / "sample_office_docs"

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass


def _decode_data_url_image(data_url: str, raw_name: str, max_bytes: int = 20 * 1024 * 1024) -> Image.Image:
    if "," not in data_url:
        raise ValueError("Invalid image data URL.")
    blob = base64.b64decode(data_url.split(",", 1)[1])
    if len(blob) > max_bytes:
        raise ValueError("Image exceeds 20 MiB limit.")
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    try:
        with Image.open(io.BytesIO(blob)) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Could not decode image ({raw_name}): {exc}") from exc


def run_workbench_server(
    rag: AirGapDocRAG,
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    sample_queries: list[dict[str, Any]] | None = None,
) -> None:
    """Serve the interactive 3-tab AirGapDocRAG workbench on localhost."""
    rag.build_index()
    infer_lock = threading.Lock()
    upload_dir = Path(tempfile.mkdtemp(prefix="wepm_airgap_uploads_"))
    workbench_template = (TEMPLATES_DIR / "workbench.html").read_text(encoding="utf-8")
    samples = sample_queries or []
    thumb_cache: dict[int, bytes] = {}

    def _build_thumb(img_path: Path, max_width: int = 440) -> bytes:
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            if rgb.width > max_width:
                ratio = max_width / float(rgb.width)
                rgb = rgb.resize(
                    (max_width, max(1, int(rgb.height * ratio))),
                    Image.Resampling.LANCZOS,
                )
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=84, optimize=True)
            return buf.getvalue()

    def _get_thumb(page_num: int, img_path: Path) -> bytes:
        cached = thumb_cache.get(page_num)
        if cached is None:
            cached = _build_thumb(img_path)
            thumb_cache[page_num] = cached
        return cached

    for p in rag.pages:
        try:
            _get_thumb(p.page, Path(p.path))
        except Exception:
            pass

    def _load_sample_office_files() -> list[dict[str, Any]]:
        mf = SAMPLE_OFFICE_DIR / "manifest.json"
        if not mf.is_file():
            return []
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            return []
        items = []
        for entry in data.get("files", []):
            fp = SAMPLE_OFFICE_DIR / str(entry.get("file", ""))
            if fp.is_file():
                items.append({**entry, "size_kb": round(fp.stat().st_size / 1024.0, 1)})
        return items

    def _build_state_payload() -> dict[str, Any]:
        rt = asdict(rag.backend.info)
        spec = str(rt.get("model_spec", ""))
        if spec and Path(spec).is_dir():
            rt["model_spec"] = Path(spec).name
        return {
            "deck_title": rag.deck_title,
            "runtime": rt,
            "index_stats": rag.index_stats,
            "pages": [
                {
                    "page": p.page,
                    "title": p.title,
                    "title_zh": p.title_zh or p.title,
                    "file": p.file,
                    "source": p.source,
                    "deck": p.deck,
                    "tags": p.tags,
                    "tags_zh": p.tags_zh or p.tags,
                    "doc_name": p.doc_name or p.file,
                    "doc_name_zh": p.doc_name_zh or p.doc_name or p.file,
                    "doc_page": p.doc_page,
                    "doc_total_pages": p.doc_total_pages,
                    "auto_category": p.auto_category,
                    "auto_category_conf": p.auto_category_conf,
                    "url": f"/api/page/{p.page}",
                    "thumb_url": f"/api/page/{p.page}?thumb=1",
                }
                for p in rag.pages
            ],
            "sample_queries": samples,
            "sample_office_files": _load_sample_office_files(),
        }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[workbench] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/favicon.ico", "/apple-touch-icon.png", "/apple-touch-icon-precomposed.png"):
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return

            if parsed.path == "/":
                state_json = json.dumps(_build_state_payload(), ensure_ascii=False).replace("</", "<\\/")
                rendered = workbench_template.replace("/*__INITIAL_STATE__*/null", state_json, 1)
                body = rendered.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/state":
                self._send_json(_build_state_payload())
                return

            if parsed.path.startswith("/api/page/"):
                try:
                    page_num = int(parsed.path.rsplit("/", 1)[-1])
                except ValueError:
                    self.send_error(HTTPStatus.BAD_REQUEST, "Invalid page number")
                    return
                match = next((p for p in rag.pages if p.page == page_num), None)
                if match is None:
                    self.send_error(HTTPStatus.NOT_FOUND, "Page not found")
                    return
                img_path = Path(match.path)
                is_thumb = "thumb=1" in (parsed.query or "")
                if is_thumb:
                    data = _get_thumb(page_num, img_path)
                    content_type = "image/jpeg"
                else:
                    mime, _ = mimetypes.guess_type(img_path.name)
                    data = img_path.read_bytes()
                    content_type = mime or "image/png"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if parsed.path.startswith("/api/sample-office/"):
                fname = Path(parsed.path.rsplit("/", 1)[-1]).name
                entry = next((x for x in _load_sample_office_files() if x["file"] == fname), None)
                fp = (SAMPLE_OFFICE_DIR / fname).resolve()
                if entry is None or not fp.is_file() or fp.parent != SAMPLE_OFFICE_DIR.resolve():
                    self.send_error(HTTPStatus.NOT_FOUND, "Sample office file not found")
                    return
                qs = parse_qs(parsed.query or "")
                lang = (qs.get("lang") or ["zh"])[0]
                dl_name = str(entry.get("download_name_zh" if lang == "zh" else "download_name_en") or fname)
                data = fp.read_bytes()
                mime, _ = mimetypes.guess_type(fp.name)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime or "application/octet-stream")
                self.send_header(
                    "Content-Disposition",
                    f"attachment; filename=\"{fname}\"; filename*=UTF-8''{quote(dl_name)}",
                )
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/ask":
                try:
                    body = self._read_json()
                    query = str(body.get("query", "")).strip()
                    top_k = max(1, min(8, int(body.get("top_k", 4))))
                    gate_threshold = max(0.0, min(1.0, float(body.get("gate_threshold", 0.50))))
                    max_new_tokens = max(32, min(1024, int(body.get("max_new_tokens", 240))))
                    source_scope = str(body.get("scope", body.get("source_scope", "all"))).strip() or "all"
                    raw_allowed = body.get("allowed_pages")
                    allowed_pages = [int(x) for x in raw_allowed] if isinstance(raw_allowed, list) else None
                    force_generate = bool(body.get("force_generate", False))
                    if not query:
                        self._send_json({"error": "Query must not be empty."}, HTTPStatus.BAD_REQUEST)
                        return
                    if len(query) > 2000:
                        self._send_json({"error": "Query exceeds 2000-character limit."}, HTTPStatus.BAD_REQUEST)
                        return
                    with infer_lock:
                        trace = rag.ask(
                            query,
                            top_k=top_k,
                            gate_threshold=gate_threshold,
                            max_new_tokens=max_new_tokens,
                            source_scope=source_scope,
                            allowed_pages=allowed_pages,
                            force_generate=force_generate,
                        )
                    self._send_json(trace.to_dict())
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if parsed.path == "/api/ask-stream":
                try:
                    body = self._read_json()
                    query = str(body.get("query", "")).strip()
                    top_k = max(1, min(8, int(body.get("top_k", 4))))
                    gate_threshold = max(0.0, min(1.0, float(body.get("gate_threshold", 0.50))))
                    max_new_tokens = max(32, min(1024, int(body.get("max_new_tokens", 240))))
                    source_scope = str(body.get("scope", body.get("source_scope", "all"))).strip() or "all"
                    raw_allowed = body.get("allowed_pages")
                    allowed_pages = [int(x) for x in raw_allowed] if isinstance(raw_allowed, list) else None
                    force_generate = bool(body.get("force_generate", False))
                    if not query:
                        self._send_json({"error": "Query must not be empty."}, HTTPStatus.BAD_REQUEST)
                        return
                    if len(query) > 2000:
                        self._send_json({"error": "Query exceeds 2000-character limit."}, HTTPStatus.BAD_REQUEST)
                        return
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()

                def _emit(event_obj: dict[str, Any]) -> None:
                    line = (json.dumps(event_obj, ensure_ascii=False) + "\n").encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()

                try:
                    with infer_lock:
                        trace = rag.ask(
                            query,
                            top_k=top_k,
                            gate_threshold=gate_threshold,
                            max_new_tokens=max_new_tokens,
                            source_scope=source_scope,
                            allowed_pages=allowed_pages,
                            force_generate=force_generate,
                            progress_cb=_emit,
                        )
                    _emit({"event": "done", "trace": trace.to_dict()})
                except Exception as exc:
                    try:
                        _emit({"event": "error", "error": str(exc)})
                    except Exception:
                        pass
                return

            if parsed.path == "/api/image-search":
                try:
                    body = self._read_json()
                    raw_name = Path(str(body.get("filename", "query.png"))).name
                    hint_text = str(body.get("hint", "")).strip()
                    top_k = max(1, min(8, int(body.get("top_k", 4))))
                    source_scope = str(body.get("scope", "all")).strip() or "all"
                    rgb = _decode_data_url_image(str(body.get("data_url", "")), raw_name)
                    q_path = upload_dir / "_query_image.png"
                    rgb.save(q_path, format="PNG")
                    with infer_lock:
                        result = rag.search_by_image(
                            q_path,
                            hint_text=hint_text,
                            top_k=top_k,
                            source_scope=source_scope,
                        )
                    self._send_json(result)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if parsed.path == "/api/analyze":
                try:
                    body = self._read_json()
                    page_num = int(body.get("page", 1))
                    mode = str(body.get("mode", "summary")).strip()
                    custom_prompt = str(body.get("prompt", "")).strip()
                    lang = str(body.get("lang", "zh")).strip()
                    with infer_lock:
                        result = rag.analyze_page(
                            page_num,
                            mode=mode,
                            custom_prompt=custom_prompt,
                            lang=lang,
                        )
                    self._send_json(result)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if parsed.path == "/api/compare":
                try:
                    body = self._read_json()
                    page_a = int(body.get("page_a", 1))
                    page_b = int(body.get("page_b", 2))
                    focus = str(body.get("focus", "")).strip()
                    lang = str(body.get("lang", "zh")).strip()
                    with infer_lock:
                        result = rag.compare_pages(page_a, page_b, focus=focus, lang=lang)
                    self._send_json(result)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if parsed.path == "/api/import-sample-office":
                try:
                    t0 = time.monotonic()
                    body = self._read_json()
                    fname = Path(str(body.get("file", ""))).name
                    lang = str(body.get("lang", "zh")).strip() or "zh"
                    entry = next((x for x in _load_sample_office_files() if x["file"] == fname), None)
                    fp = (SAMPLE_OFFICE_DIR / fname).resolve()
                    if entry is None or not fp.is_file() or fp.parent != SAMPLE_OFFICE_DIR.resolve():
                        raise ValueError(f"Sample file not found: {fname}")
                    suf = fp.suffix.lower()
                    if suf != PDF_EXTENSION and suf not in OFFICE_EXTENSIONS:
                        raise ValueError("Only PDF / PPTX / DOCX sample files can be auto-imported into the deck.")
                    doc_dir = upload_dir / f"preset_{len(rag.pages) + 1:02d}_{fp.stem}"
                    doc_dir.mkdir(parents=True, exist_ok=True)
                    page_images = rasterize_document(fp, doc_dir / "rendered", dpi=150)
                    if not page_images:
                        raise ValueError(f"No pages rendered from {fname}.")
                    native_texts = extract_native_page_texts(fp, len(page_images))
                    fmt_tag = suf.lstrip(".").upper()
                    display_name_zh = str(entry.get("download_name_zh") or fname)
                    display_name_en = str(entry.get("download_name_en") or fname)
                    doc_label = Path(display_name_zh if lang == "zh" else display_name_en).stem
                    added_records = []
                    with infer_lock:
                        for idx, img_path in enumerate(page_images, start=1):
                            rec = rag.add_page_image(
                                img_path,
                                title=f"{doc_label} · 第 {idx}/{len(page_images)} 页" if lang == "zh" else f"{doc_label} · Slide {idx}/{len(page_images)}",
                                tags=[fmt_tag, f"Page {idx}/{len(page_images)}"],
                                tags_zh=[fmt_tag, f"第 {idx}/{len(page_images)} 页"],
                                doc_name=display_name_en,
                                doc_name_zh=display_name_zh,
                                doc_page=idx,
                                doc_total_pages=len(page_images),
                                lexical_text=native_texts[idx - 1] if idx - 1 < len(native_texts) else "",
                                auto_tag=True,
                            )
                            _get_thumb(rec.page, img_path)
                            added_records.append(rec)
                    first = added_records[0]
                    auto_labels = [
                        INGEST_CATEGORY_LABELS.get(r.auto_category, ("Document", "文档页"))[1 if lang == "zh" else 0]
                        for r in added_records
                        if r.auto_category
                    ]
                    self._send_json(
                        {
                            "page": first.page,
                            "pages": [r.page for r in added_records],
                            "page_count": len(added_records),
                            "doc_name": display_name_zh if lang == "zh" else display_name_en,
                            "auto_labels": auto_labels,
                            "total_pages": len(rag.pages),
                            "seconds": round(time.monotonic() - t0, 2),
                        }
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if parsed.path == "/api/upload":
                try:
                    t0 = time.monotonic()
                    body = self._read_json()
                    raw_name = Path(str(body.get("filename", "slide.png"))).name
                    title = str(body.get("title", "")).strip() or None
                    lang = str(body.get("lang", "zh")).strip() or "zh"
                    data_url = str(body.get("data_url", ""))
                    if "," not in data_url:
                        raise ValueError("Invalid file data URL.")
                    blob = base64.b64decode(data_url.split(",", 1)[1])
                    if len(blob) > 50 * 1024 * 1024:
                        raise ValueError("Uploaded file exceeds 50 MiB limit.")

                    suf = Path(raw_name).suffix.lower()
                    safe_stem = "".join(
                        ch if (ch.isascii() and (ch.isalnum() or ch in ("-", "_"))) else "_"
                        for ch in Path(raw_name).stem
                    ).strip("_") or "doc"

                    added_records = []
                    if suf == PDF_EXTENSION or suf in OFFICE_EXTENSIONS:
                        doc_dir = upload_dir / f"doc_{len(rag.pages) + 1:02d}_{safe_stem}"
                        doc_dir.mkdir(parents=True, exist_ok=True)
                        raw_doc = doc_dir / f"{safe_stem}{suf}"
                        raw_doc.write_bytes(blob)
                        page_images = rasterize_document(raw_doc, doc_dir / "rendered", dpi=150)
                        if not page_images:
                            raise ValueError(f"No pages could be rendered from {raw_name}.")
                        native_texts = extract_native_page_texts(raw_doc, len(page_images))
                        fmt_tag = suf.lstrip(".").upper()
                        doc_label = title or Path(raw_name).stem
                        with infer_lock:
                            for idx, img_path in enumerate(page_images, start=1):
                                rec = rag.add_page_image(
                                    img_path,
                                    title=f"{doc_label} · 第 {idx}/{len(page_images)} 页",
                                    tags=[fmt_tag, f"Page {idx}/{len(page_images)}"],
                                    tags_zh=[fmt_tag, f"第 {idx}/{len(page_images)} 页"],
                                    doc_name=raw_name,
                                    doc_name_zh=raw_name,
                                    doc_page=idx,
                                    doc_total_pages=len(page_images),
                                    lexical_text=native_texts[idx - 1] if idx - 1 < len(native_texts) else "",
                                    auto_tag=True,
                                )
                                _get_thumb(rec.page, img_path)
                                added_records.append(rec)
                    else:
                        rgb = _decode_data_url_image(data_url, raw_name, max_bytes=50 * 1024 * 1024)
                        target = upload_dir / f"{len(rag.pages) + 1:02d}_{safe_stem}.png"
                        rgb.save(target, format="PNG", optimize=True)
                        with infer_lock:
                            rec = rag.add_page_image(
                                target,
                                title=title or Path(raw_name).stem,
                                doc_name=raw_name,
                                doc_name_zh=raw_name,
                                doc_page=1,
                                doc_total_pages=1,
                                auto_tag=True,
                            )
                        _get_thumb(rec.page, target)
                        added_records.append(rec)

                    first = added_records[0]
                    auto_labels = [
                        INGEST_CATEGORY_LABELS.get(r.auto_category, ("Document", "文档页"))[1 if lang == "zh" else 0]
                        for r in added_records
                        if r.auto_category
                    ]
                    self._send_json(
                        {
                            "page": first.page,
                            "pages": [r.page for r in added_records],
                            "page_count": len(added_records),
                            "title": first.title,
                            "title_zh": first.title_zh,
                            "file": raw_name,
                            "source": first.source,
                            "deck": first.deck,
                            "auto_labels": auto_labels,
                            "url": f"/api/page/{first.page}",
                            "thumb_url": f"/api/page/{first.page}?thumb=1",
                            "total_pages": len(rag.pages),
                            "seconds": round(time.monotonic() - t0, 2),
                        }
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if parsed.path == "/api/delete-page":
                try:
                    body = self._read_json()
                    with infer_lock:
                        if bool(body.get("clear_uploaded", False)):
                            removed_pages = rag.clear_uploaded_pages()
                            for pn in removed_pages:
                                thumb_cache.pop(pn, None)
                            self._send_json({"removed_pages": removed_pages, "total_pages": len(rag.pages)})
                        else:
                            page_num = int(body.get("page", 0))
                            rec = rag.remove_page(page_num)
                            thumb_cache.pop(rec.page, None)
                            self._send_json({"removed_pages": [rec.page], "total_pages": len(rag.pages)})
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"\nAirGapDocRAG workbench listening at http://{host}:{port}", flush=True)
    print("Model stays resident in memory across all queries. Press Ctrl+C to stop.\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down AirGapDocRAG workbench.", flush=True)
    finally:
        server.server_close()
        shutil.rmtree(upload_dir, ignore_errors=True)
