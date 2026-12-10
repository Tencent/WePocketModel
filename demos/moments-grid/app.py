#!/usr/bin/env python3
"""Moments Grid HTTP/SSE server and CLI entry point (Python stdlib only)."""

from __future__ import annotations

import argparse
import json
import mimetypes
import signal
import sys
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from email import policy
from email.parser import BytesParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from cache_store import CacheStore, SessionManager
from export_pack import build_export_zip
from pipeline import (
    CATEGORY_ANCHORS,
    curate_session,
    get_slot_candidates,
    regenerate_caption,
)
from wepm_backend import JobCancelled, WePMBackend, create_backend

MAX_UPLOAD_TOTAL_BYTES = 150 * 1024 * 1024
MAX_UPLOAD_FILES = 60
MAX_UPLOAD_SINGLE_BYTES = 20 * 1024 * 1024
MAX_JSON_BODY_BYTES = 8 * 1024 * 1024
SSE_HEARTBEAT_SECONDS = 15.0

mimetypes.add_type("application/javascript; charset=utf-8", ".js")
mimetypes.add_type("text/css; charset=utf-8", ".css")
mimetypes.add_type("image/svg+xml", ".svg")


@dataclass
class JobState:
    """In-memory curation job with replayable SSE event buffer and cancellation event."""

    job_id: str
    session_id: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    cond: threading.Condition = field(default_factory=threading.Condition)
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    done: bool = False
    result: dict[str, Any] | None = None
    error: tuple[str, str] | None = None
    cancelled: bool = False
    created_at: float = field(default_factory=time.monotonic)

    def push(self, event_type: str, data: dict[str, Any], *, final: bool = False) -> None:
        with self.cond:
            self.events.append((event_type, data))
            if final:
                self.done = True
            self.cond.notify_all()


class MomentsApp:
    """Shared server state: WePM backend, cache, sessions, and active curation jobs."""

    def __init__(
        self,
        backend: WePMBackend,
        *,
        sample_dir: Path | None = None,
        web_dir: Path | None = None,
        cache_dir: Path | None = None,
        cache_enabled: bool = True,
        session_ttl: float = 7200.0,
    ) -> None:
        self.backend = backend
        self.web_dir = (web_dir or (APP_DIR / "web")).resolve()
        self.cache = CacheStore(
            cache_dir if cache_dir is not None else (APP_DIR / ".cache"),
            enabled=cache_enabled,
        )
        self.sessions = SessionManager(
            sample_dir or (APP_DIR / "sample_photos"),
            ttl_seconds=session_ttl,
        )
        self._jobs_lock = threading.Lock()
        self._jobs: dict[str, JobState] = {}

    def start_curate_job(self, payload: dict[str, Any]) -> JobState:
        session_id = str(payload.get("sessionId") or "sample")
        session = self.sessions.get_session(session_id)
        if session is None:
            raise KeyError(f"会话不存在: {session_id}")

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        job = JobState(job_id=job_id, session_id=session.session_id)
        with self._jobs_lock:
            self._prune_old_jobs_locked()
            self._jobs[job_id] = job

        def worker() -> None:
            try:
                res = curate_session(
                    self.backend,
                    self.cache,
                    session,
                    payload,
                    on_progress=lambda evt: job.push("progress", evt),
                    cancel_event=job.cancel_event,
                )
                job.result = res
                job.push("result", res, final=True)
            except JobCancelled:
                job.cancelled = True
                job.push(
                    "cancelled",
                    {"jobId": job_id, "message": "已取消当前选片任务"},
                    final=True,
                )
            except ValueError as exc:
                job.error = ("BAD_REQUEST", str(exc))
                job.push("error", {"code": "BAD_REQUEST", "message": str(exc)}, final=True)
            except Exception as exc:
                job.error = ("INFERENCE_ERROR", str(exc))
                job.push("error", {"code": "INFERENCE_ERROR", "message": str(exc)}, final=True)

        thread = threading.Thread(target=worker, name=f"curate-{job_id}", daemon=True)
        thread.start()
        return job

    def get_job(self, job_id: str) -> JobState | None:
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def cancel_job(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        if job is None:
            return False
        job.cancel_event.set()
        return True

    def _prune_old_jobs_locked(self) -> None:
        cutoff = time.monotonic() - 1800.0
        stale = [jid for jid, j in self._jobs.items() if j.done and j.created_at < cutoff]
        for jid in stale:
            self._jobs.pop(jid, None)

    def close(self) -> None:
        self.sessions.cleanup_all()
        try:
            self.backend.close()
        except Exception:
            pass


def parse_multipart_files(content_type: str, body: bytes) -> list[tuple[str, bytes]]:
    """Parse multipart/form-data file parts using email.parser.BytesParser (Python 3.10-3.13)."""
    if "multipart/form-data" not in content_type.lower():
        raise ValueError("Content-Type 必须为 multipart/form-data")
    header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=policy.default).parsebytes(header_block + body)
    if not msg.is_multipart():
        raise ValueError("无效的 multipart 请求体")

    files: list[tuple[str, bytes]] = []
    for part in msg.iter_parts():
        if part.get_content_disposition() != "form-data":
            continue
        field_name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        if not filename and field_name != "files":
            continue
        payload = part.get_payload(decode=True)
        if payload is None:
            continue
        if len(payload) > MAX_UPLOAD_SINGLE_BYTES:
            raise OverflowError(f"单张照片超过 20 MiB 上限: {filename or 'upload'}")
        files.append((filename or f"upload_{len(files) + 1}.jpg", payload))
        if len(files) > MAX_UPLOAD_FILES:
            raise ValueError(f"单次最多上传 {MAX_UPLOAD_FILES} 张照片")
    return files


class MomentsHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], app: MomentsApp) -> None:
        self.app = app
        super().__init__(server_address, MomentsRequestHandler)


class MomentsRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Concise request logging; silence noisy BrokenPipe errors.
        sys.stderr.write(f"[moments-grid] {self.address_string()} - {format % args}\n")

    @property
    def app(self) -> MomentsApp:
        return self.server.app  # type: ignore[attr-defined]

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def _send_error_json(self, status: int, code: str, message: str) -> None:
        self._send_json(status, {"error": {"code": code, "message": message}})

    def _read_body(self, limit: int) -> bytes:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            return b""
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("无效的 Content-Length") from exc
        if length < 0:
            raise ValueError("无效的 Content-Length")
        if length > limit:
            raise OverflowError(f"请求体超过上限 ({limit} 字节)")
        if length == 0:
            return b""
        return self.rfile.read(length)

    def _read_json(self) -> dict[str, Any]:
        raw = self._read_body(MAX_JSON_BODY_BYTES)
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError("请求体不是合法的 JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON 根节点必须是对象")
        return data

    def _serve_file(self, path: Path, *, cache_control: str = "no-cache") -> None:
        data = path.read_bytes()
        ctype, _ = mimetypes.guess_type(str(path))
        if not ctype:
            ctype = "application/octet-stream"
        elif ctype.startswith("text/") and "charset" not in ctype:
            ctype = f"{ctype}; charset=utf-8"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def _handle_static(self, raw_path: str) -> None:
        if "\\" in raw_path or "\x00" in raw_path:
            self._send_error_json(400, "INVALID_PATH", "非法静态资源路径")
            return
        decoded = urllib.parse.unquote(raw_path)
        if "\\" in decoded or "\x00" in decoded or ".." in Path(decoded).parts:
            self._send_error_json(400, "INVALID_PATH", "非法静态资源路径")
            return
        rel = decoded.lstrip("/") or "index.html"
        base = self.app.web_dir.resolve()
        candidate = (base / rel).resolve()
        try:
            candidate.relative_to(base)
        except ValueError:
            self._send_error_json(400, "INVALID_PATH", "非法静态资源路径")
            return
        if candidate.is_dir():
            candidate = (candidate / "index.html").resolve()
        if not candidate.is_file():
            self._send_error_json(404, "NOT_FOUND", "资源不存在")
            return
        self._serve_file(candidate)

    def _handle_sse(self, job_id: str) -> None:
        job = self.app.get_job(job_id)
        if job is None:
            self._send_error_json(404, "JOB_NOT_FOUND", f"任务不存在: {job_id}")
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        cursor = 0
        try:
            while True:
                batch: list[tuple[str, dict[str, Any]]] = []
                done = False
                with job.cond:
                    if cursor >= len(job.events) and not job.done:
                        job.cond.wait(timeout=SSE_HEARTBEAT_SECONDS)
                    if cursor < len(job.events):
                        batch = job.events[cursor:]
                        cursor = len(job.events)
                    done = job.done

                if batch:
                    for etype, edata in batch:
                        frame = (
                            f"event: {etype}\n"
                            f"data: {json.dumps(edata, ensure_ascii=False)}\n\n"
                        ).encode("utf-8")
                        self.wfile.write(frame)
                    self.wfile.flush()
                elif not done:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()

                if done and cursor >= len(job.events):
                    break
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        raw_path = parsed.path

        if raw_path == "/api/status":
            self._send_json(
                200,
                {
                    "mode": self.app.backend.mode,
                    "model": self.app.backend.model_name,
                    "device": self.app.backend.device_label,
                    "resident": True,
                    "cacheEnabled": self.app.cache.enabled,
                    "capabilities": {"sse": True},
                },
            )
            return

        if raw_path == "/api/albums/sample":
            try:
                session = self.app.sessions.get_sample_session()
            except Exception as exc:
                self._send_error_json(500, "SAMPLE_LOAD_ERROR", str(exc))
                return
            photos = [
                session.photos[pid].to_initial_item(session.session_id)
                for pid in session.photo_order
            ]
            self._send_json(
                200,
                {
                    "sessionId": session.session_id,
                    "albumName": session.album_name,
                    "photos": photos,
                },
            )
            return

        if raw_path.startswith("/api/curate/") and raw_path.endswith("/events"):
            parts = raw_path.strip("/").split("/")
            if len(parts) == 4 and parts[0] == "api" and parts[1] == "curate" and parts[3] == "events":
                self._handle_sse(urllib.parse.unquote(parts[2]))
                return

        if raw_path.startswith("/api/sessions/"):
            # Inspect raw segments before unquoting to block encoded path traversal (%2e%2e, %2f).
            parts = raw_path.strip("/").split("/")
            if len(parts) != 5 or parts[3] != "assets":
                self._send_error_json(400, "INVALID_ASSET_PATH", "非法资产路径")
                return
            session_id = urllib.parse.unquote(parts[2])
            asset_name = urllib.parse.unquote(parts[4])
            try:
                asset_path = self.app.sessions.resolve_asset_path(session_id, asset_name)
            except ValueError as exc:
                self._send_error_json(400, "INVALID_ASSET_PATH", str(exc))
                return
            except (KeyError, FileNotFoundError) as exc:
                self._send_error_json(404, "ASSET_NOT_FOUND", str(exc))
                return
            self._serve_file(asset_path, cache_control="public, max-age=3600")
            return

        if raw_path.startswith("/api/"):
            self._send_error_json(404, "NOT_FOUND", f"未知接口: {raw_path}")
            return

        self._handle_static(raw_path)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        raw_path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        try:
            if raw_path == "/api/photos/upload":
                body = self._read_body(MAX_UPLOAD_TOTAL_BYTES)
                content_type = self.headers.get("Content-Type", "")
                files = parse_multipart_files(content_type, body)
                if not files:
                    self._send_error_json(400, "NO_FILES", "请至少选择一张照片")
                    return
                session = self.app.sessions.create_upload_session(files)
                photos = [
                    session.photos[pid].to_initial_item(session.session_id)
                    for pid in session.photo_order
                ]
                self._send_json(200, {"sessionId": session.session_id, "photos": photos})
                return

            if raw_path == "/api/curate":
                payload = self._read_json()
                job = self.app.start_curate_job(payload)
                sync_flag = query.get("sync", ["0"])[0] in {"1", "true", "yes"}
                if not sync_flag:
                    self._send_json(
                        202, {"jobId": job.job_id, "sessionId": job.session_id}
                    )
                    return
                with job.cond:
                    while not job.done:
                        job.cond.wait(timeout=1.0)
                if job.cancelled:
                    self._send_error_json(409, "CANCELLED", "已取消当前选片任务")
                elif job.error is not None:
                    code, msg = job.error
                    status = 400 if code == "BAD_REQUEST" else 500
                    self._send_error_json(status, code, msg)
                elif job.result is not None:
                    self._send_json(200, job.result)
                else:
                    self._send_error_json(500, "INTERNAL_ERROR", "任务异常终止")
                return

            if raw_path.startswith("/api/curate/") and raw_path.endswith("/cancel"):
                parts = raw_path.strip("/").split("/")
                if len(parts) == 4 and parts[1] == "curate" and parts[3] == "cancel":
                    job_id = urllib.parse.unquote(parts[2])
                    if not self.app.cancel_job(job_id):
                        self._send_error_json(404, "JOB_NOT_FOUND", f"任务不存在: {job_id}")
                        return
                    self._send_json(200, {"cancelled": True})
                    return

            if raw_path == "/api/slot/candidates":
                payload = self._read_json()
                session_id = str(payload.get("sessionId") or "sample")
                session = self.app.sessions.get_session(session_id)
                if session is None:
                    self._send_error_json(404, "SESSION_NOT_FOUND", f"会话不存在: {session_id}")
                    return
                res = get_slot_candidates(session, payload)
                self._send_json(200, res)
                return

            if raw_path.startswith("/api/sessions/") and raw_path.endswith("/category"):
                parts = raw_path.strip("/").split("/")
                if len(parts) == 6 and parts[3] == "photos" and parts[5] == "category":
                    session_id = urllib.parse.unquote(parts[2])
                    photo_id = urllib.parse.unquote(parts[4])
                    payload = self._read_json()
                    cat = str(payload.get("category") or "")
                    if cat not in CATEGORY_ANCHORS:
                        self._send_error_json(400, "INVALID_CATEGORY", f"不支持的类别: {cat}")
                        return
                    session = self.app.sessions.get_session(session_id)
                    if session is None or photo_id not in session.photos:
                        self._send_error_json(404, "PHOTO_NOT_FOUND", "会话或照片不存在")
                        return
                    session.manual_categories[photo_id] = cat
                    if session.last_curate and photo_id in session.last_curate["photos"]:
                        session.last_curate["photos"][photo_id]["category"] = cat
                        session.last_curate["photos"][photo_id]["categorySource"] = "manual"
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "photoId": photo_id,
                            "category": cat,
                            "categorySource": "manual",
                        },
                    )
                    return

            if raw_path == "/api/caption/regenerate":
                payload = self._read_json()
                session_id = str(payload.get("sessionId") or "sample")
                session = self.app.sessions.get_session(session_id)
                if session is None:
                    self._send_error_json(404, "SESSION_NOT_FOUND", f"会话不存在: {session_id}")
                    return
                res = regenerate_caption(self.app.backend, session, payload)
                self._send_json(200, res)
                return

            if raw_path == "/api/export":
                payload = self._read_json()
                session_id = str(payload.get("sessionId") or "sample")
                session = self.app.sessions.get_session(session_id)
                if session is None:
                    self._send_error_json(404, "SESSION_NOT_FOUND", f"会话不存在: {session_id}")
                    return
                ordered_ids = [str(pid) for pid in (payload.get("orderedPhotoIds") or [])]
                ordered_photos = [
                    (session.photos[pid].filename, session.photos[pid].read_full_bytes())
                    for pid in ordered_ids
                    if pid in session.photos
                ]
                if not ordered_photos:
                    self._send_error_json(400, "EMPTY_EXPORT", "没有可导出的照片")
                    return
                caption_text = str(payload.get("caption") or "")
                zip_bytes, ref_bytes = build_export_zip(ordered_photos, caption_text)
                _, ref_url = self.app.sessions.save_session_asset(session, "reference", ref_bytes)

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(len(zip_bytes)))
                self.send_header("Content-Disposition", 'attachment; filename="WePM-Moments.zip"')
                self.send_header("X-Reference-Url", ref_url)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(zip_bytes)
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    pass
                return

            self._send_error_json(404, "NOT_FOUND", f"未知接口: {raw_path}")
        except OverflowError as exc:
            self._send_error_json(413, "PAYLOAD_TOO_LARGE", str(exc))
        except KeyError as exc:
            self._send_error_json(404, "NOT_FOUND", str(exc))
        except ValueError as exc:
            self._send_error_json(400, "BAD_REQUEST", str(exc))
        except Exception as exc:
            self._send_error_json(500, "INTERNAL_ERROR", str(exc))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="WePM Moments Grid local web server")
    parser.add_argument(
        "--model",
        default="tencent/WePocketModel1.0-2B",
        help="Hugging Face model repo ID, local WePM checkpoint dir, or CPU GGUF bundle dir",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Inference device for Transformers backend (default: auto)",
    )
    parser.add_argument(
        "--gguf-variant",
        choices=["q4", "bf16"],
        default=None,
        help="GGUF language weights variant when loading a GGUF bundle (default: q4)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="CPU compute threads (default: 8)",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load checkpoints offline without network access",
    )
    parser.add_argument(
        "--trust-model-code",
        action="store_true",
        help="Execute the selected model's runtime_sources/ Python code",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with zero-weight MockBackend for fast UI/API verification",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable in-memory and .cache/ disk inference cache",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1; use 0.0.0.0 for LAN mobile preview)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port (default: 8000)",
    )
    parser.add_argument(
        "--sample-dir",
        type=Path,
        default=APP_DIR / "sample_photos",
        help="Directory containing sample_photos/ and manifest.json",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    start_load = time.monotonic()
    backend = create_backend(
        mock=args.mock,
        model=args.model,
        device=args.device,
        gguf_variant=args.gguf_variant,
        threads=args.threads,
        local_files_only=args.local_files_only,
        trust_model_code=args.trust_model_code,
    )
    load_secs = time.monotonic() - start_load
    app = MomentsApp(
        backend,
        sample_dir=args.sample_dir,
        cache_enabled=not args.no_cache,
    )
    # Warm sample session metadata on startup so first browser load is instant.
    try:
        app.sessions.get_sample_session()
    except Exception as exc:
        print(f"[moments-grid] Warning: failed to preload sample_photos: {exc}", flush=True)

    server = MomentsHTTPServer((args.host, args.port), app)

    def _shutdown_signal(signum: int, _frame: Any) -> None:
        print(f"\n[moments-grid] Received signal {signum}, shutting down...", flush=True)
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _shutdown_signal)
        except (ValueError, OSError):
            pass

    print(
        f"[moments-grid] Ready on http://{args.host}:{args.port} "
        f"(mode={backend.mode}, model={backend.model_name}, device={backend.device_label}, "
        f"cache={'on' if app.cache.enabled else 'off'}, load={load_secs:.2f}s)",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
