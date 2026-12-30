"""Loopback-only, stdlib HTTP workbench for a resident UI-triage engine.

POST /api/run accepts bundled ``samples`` directories or an ``upload_id`` from
POST /api/upload. Upload JSON: {baseline: [{name, data: <base64 or data URL>}],
candidate: [...]}. Runs and on-demand generation are asynchronous (202); follow
GET /api/events (SSE) and GET /api/result. No endpoint accepts arbitrary file reads.
"""
from __future__ import annotations

import base64
import copy
import ipaddress
import json
import logging
import math
import re
import secrets
import tempfile
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from report import issue_draft, markdown_report, write_html

DEMO_DIR = Path(__file__).resolve().parent
LOGGER = logging.getLogger("ui_regression_triage.server")
MAX_BODY = 48 * 1024 * 1024
MAX_IMAGE = 12 * 1024 * 1024
MAX_FILES = 80
RASTER_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def _mime(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    return None


def _under(path: Path, roots: list[Path]) -> bool:
    return any(path.is_relative_to(root) for root in roots)


def _safe_text(value: Any, roots: list[Path]) -> Any:
    """Remove filesystem locations from API metadata, preserving useful labels."""
    if isinstance(value, dict):
        return {str(k): _safe_text(v, roots) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_text(v, roots) for v in value]
    if isinstance(value, Path):
        return value.name
    if isinstance(value, str):
        if value.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[\\/]", value):
            return value.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        for root in sorted(roots, key=lambda p: len(str(p)), reverse=True):
            value = value.replace(str(root), "[local]")
        # Exception strings and trace prose can contain paths within a sentence.
        value = re.sub(r"(?<![\w:])/[A-Za-z0-9_.~%+-]+(?:/[^\s\"'<>;,\]\)]+)+", "[local path]", value)
        return value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


class _State:
    def __init__(self, engine: Any, batch: dict[str, Any] | None, root: Path, output: Path, sample_roots: list[Path]):
        self.engine, self.root, self.output = engine, root, output
        self.batch = copy.deepcopy(batch if batch is not None else getattr(engine, "last_result", None))
        self.roots = list(dict.fromkeys([root, *sample_roots, output / "uploads"]))
        self.roi_roots: list[Path] = []
        self.roi_assets: dict[tuple[str, int, str], Path] = {}
        self.sample_roots = sample_roots
        self.uploads: dict[str, tuple[Path, Path]] = {}
        self.assets: dict[str, Path] = {}
        self.asset_keys: dict[str, str] = {}
        self.lock = threading.RLock()
        self.task_lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.events: deque[dict[str, Any]] = deque(maxlen=300)
        self.sequence = 0
        self.busy = False
        self.job: str | None = None
        self.last_error: str | None = None
        self.closed = False
        self.csrf = secrets.token_urlsafe(24)
        self.register_roi_assets()

    def register_roi_assets(self) -> None:
        """Register only this batch's crops within explicit ROI storage roots."""
        # Successful runs retire the previous temporary crop directory.
        crop_root = self.output / "roi_crops"
        self.roi_roots = [crop_root] if not crop_root.is_symlink() and crop_root.resolve() == crop_root else []
        roi_root = getattr(self.engine, "_roi_root", None)
        if roi_root is not None:
            self.roi_roots.append(Path(roi_root).resolve())
        registered = {}
        for pair in (self.batch or {}).get("pairs", []):
            pair_id = str(pair.get("id", ""))
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", pair_id):
                continue
            for region in pair.get("roi_boxes", []):
                index = region.get("index")
                if type(index) is not int or index not in (0, 1):
                    continue
                for side in ("before", "after"):
                    value = region.get(side + "_crop")
                    if not isinstance(value, (str, Path)) or not str(value):
                        continue
                    try:
                        path = Path(value)
                        if not path.is_absolute():
                            path = self.root / path
                        resolved = path.resolve(strict=True)
                        if path.is_symlink() or not _under(resolved, self.roi_roots):
                            continue
                        if resolved.suffix.lower() != ".png" or not resolved.is_file() or resolved.stat().st_size > MAX_IMAGE:
                            continue
                        registered[(pair_id, index, side)] = resolved
                    except (OSError, RuntimeError, ValueError):
                        continue
        self.roi_assets = registered

    def roi_asset(self, pair_id: str, index: int, side: str) -> Path | None:
        with self.lock:
            path = self.roi_assets.get((pair_id, index, side))
        if path is None:
            return None
        try:
            resolved = path.resolve(strict=True)
            if resolved == path and _under(resolved, self.roi_roots) and resolved.is_file() and resolved.stat().st_size <= MAX_IMAGE:
                return resolved
        except (OSError, RuntimeError, ValueError):
            pass
        return None

    def emit(self, event: str, payload: dict[str, Any]) -> None:
        with self.condition:
            self.sequence += 1
            safe = _safe_text(payload, self.roots)
            self.events.append({"id": self.sequence, "event": event, "data": safe})
            self.condition.notify_all()

    def progress(self, *args: Any, **kwargs: Any) -> None:
        payload: dict[str, Any] = dict(kwargs)
        if args:
            if isinstance(args[0], dict):
                payload.update(args[0])
            else:
                payload["stage"] = str(args[0])
                if len(args) > 1:
                    if isinstance(args[1], dict):
                        payload.update(args[1])
                    else:
                        payload["message"] = str(args[1])
                if len(args) > 2:
                    payload["detail"] = str(args[2])
        payload["job_id"] = self.job
        self.emit("progress", payload)

    def asset(self, value: Any) -> str | None:
        if not isinstance(value, (str, Path)) or not str(value):
            return None
        try:
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = self.root / path
            path = path.resolve(strict=True)
            if not _under(path, self.roots) or not path.is_file() or path.suffix.lower() not in RASTER_SUFFIXES:
                return None
            if path.stat().st_size > MAX_IMAGE:
                return None
            key = str(path)
            with self.lock:
                token = self.asset_keys.get(key)
                if not token:
                    token = secrets.token_urlsafe(24)
                    self.asset_keys[key] = token
                    self.assets[token] = path
            return "/assets?token=" + token
        except (OSError, RuntimeError, ValueError):
            return None

    def public_batch(self) -> dict[str, Any] | None:
        with self.lock:
            if not isinstance(self.batch, dict):
                return None
            source = copy.deepcopy(self.batch)
        result = _safe_text(source, self.roots)
        for raw, public in zip(source.get("pairs", []), result.get("pairs", [])):
            for key in ("baseline", "candidate"):
                public[key] = self.asset(raw.get(key))
            for region in public.get("roi_boxes", []):
                index = region.get("index")
                for side in ("before", "after"):
                    region[side + "_crop"] = (f"/api/roi-image/{public['id']}/{index}/{side}"
                                                     if self.roi_asset(str(public["id"]), index, side) else None)
        for key in ("unmatched_baseline", "unmatched_candidate"):
            items = []
            for raw in source.get(key, []):
                if isinstance(raw, dict):
                    item = _safe_text(raw, self.roots)
                    image = raw.get("path") or raw.get("file") or raw.get("image")
                    item["asset_url"] = self.asset(image)
                    item["name"] = _safe_text(str(raw.get("name") or raw.get("title") or Path(str(image or "Unmatched screenshot")).name), self.roots)
                else:
                    item = {"name": Path(str(raw)).name, "asset_url": self.asset(raw)}
                items.append(item)
            result[key] = items
        return result

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {"ok": True, "mode": "live" if self.engine is not None else "replay", "recorded_run": self.engine is None,
                    "can_run": self.engine is not None and not self.closed, "busy": self.busy, "job_id": self.job,
                    "has_result": isinstance(self.batch, dict), "last_error": self.last_error,
                    "schema_version": 1, "limits": {"upload_body_bytes": MAX_BODY, "image_bytes": MAX_IMAGE, "files_per_side": MAX_FILES}}

    def start(self, operation: str, work: Any) -> str | None:
        job_id = secrets.token_urlsafe(12)
        with self.lock:
            if self.closed or not self.task_lock.acquire(blocking=False):
                return None
            self.busy, self.last_error, self.job = True, None, job_id

        def finish() -> None:
            with self.lock:
                self.busy = False
                self.task_lock.release()
                self.emit("idle", {"job_id": job_id, "busy": False})

        def worker() -> None:
            try:
                result = work()
                if operation == "run" and hasattr(self.engine, "persist_roi_crops"):
                    self.engine.persist_roi_crops(self.output, asset_root=self.root)
                with self.lock:
                    if operation == "generate":
                        if not isinstance(result, dict):
                            raise ValueError("Engine returned an invalid pair result")
                        latest = getattr(self.engine, "last_result", None)
                        if isinstance(latest, dict):
                            self.batch = copy.deepcopy(latest)
                        elif isinstance(self.batch, dict):
                            for index, pair in enumerate(self.batch.get("pairs", [])):
                                if str(pair.get("id")) == str(result.get("id")):
                                    self.batch["pairs"][index] = result
                                    break
                            self.batch.setdefault("summary", {})["generated"] = sum(bool(p.get("report")) for p in self.batch.get("pairs", []))
                    else:
                        if not isinstance(result, dict) or not isinstance(result.get("pairs"), list):
                            raise ValueError("Engine returned an invalid batch result")
                        self.batch = copy.deepcopy(result)
                    self.register_roi_assets()
                self.emit("result", {"job_id": job_id, "message": "Inference complete"})
            except Exception as exc:
                LOGGER.exception("%s failed", operation)
                message = f"{type(exc).__name__}: {exc}"
                with self.lock:
                    self.last_error = _safe_text(message, self.roots)
                self.emit("error", {"job_id": job_id, "message": self.last_error})
            finally:
                finish()

        try:
            self.emit("progress", {"stage": operation, "message": "Starting local inference", "job_id": job_id})
            threading.Thread(target=worker, name="ui-triage-inference", daemon=True).start()
        except Exception:
            finish()
            raise
        return job_id

    def sample_dir(self, value: Any, default: str) -> Path:
        raw = str(value or default)
        if "\x00" in raw or "\\" in raw:
            raise ValueError("Invalid sample directory")
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = self.root / candidate
        path = candidate.resolve(strict=True)
        if not _under(path, self.sample_roots) or not path.is_dir():
            raise ValueError("Only bundled samples or a previous upload_id can be run")
        # A samples directory must not contain links that escape the sample tree.
        for child in path.rglob("*"):
            if child.is_symlink() and not _under(child.resolve(), self.sample_roots):
                raise ValueError("Sample directory contains a symlink outside the allowed root")
        return path

    def export_batch(self) -> dict[str, Any]:
        """Only approved local images reach the report's filesystem reader."""
        with self.lock:
            source = copy.deepcopy(self.batch)
        if not isinstance(source, dict):
            raise ValueError("No result yet")
        exported = _safe_text(source, self.roots)
        for raw, pair in zip(source.get("pairs", []), exported.get("pairs", [])):
            for key in ("baseline", "candidate"):
                url = self.asset(raw.get(key))
                pair[key] = str(self.assets[url.split("=", 1)[1]]) if url else ""
            for region in pair.get("roi_boxes", []):
                for side in ("before", "after"):
                    approved = self.roi_asset(str(pair["id"]), region.get("index"), side)
                    region[side + "_crop"] = str(approved) if approved else ""
        return exported


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def server_close(self) -> None:
        state = getattr(self, "triage_state", None)
        if state is not None:
            with state.condition:
                state.closed = True
                state.condition.notify_all()
                # The inference worker outlives its HTTP request. Drain it before
                # the caller releases the engine and deletes temporary crops.
                state.condition.wait_for(lambda: not state.busy)
        super().server_close()


def make_server(engine: Any = None, batch: dict[str, Any] | None = None, host: str = "127.0.0.1", port: int = 8765,
                asset_root: str | Path | None = None, output_dir: str | Path | None = None) -> ThreadingHTTPServer:
    """Create (but do not start) a local server; the caller owns serve/shutdown.

    The engine object is reused for every request. A missing engine activates
    recorded-run mode: viewing and exports work, inference and upload are disabled.
    Only literal loopback IPs and ``localhost`` are accepted as bind addresses.
    """
    if host != "localhost":
        try:
            if not ipaddress.ip_address(host).is_loopback:
                raise ValueError("The workbench may only bind to a loopback address")
        except ValueError as exc:
            raise ValueError("The workbench may only bind to a loopback address") from exc
    root = Path(asset_root).expanduser().resolve() if asset_root is not None else DEMO_DIR
    output = Path(output_dir).expanduser().resolve() if output_dir is not None else Path(tempfile.mkdtemp(prefix="ui-triage-"))
    output.mkdir(parents=True, exist_ok=True)
    sample_roots = list(dict.fromkeys([(directory / name).resolve() for directory in (DEMO_DIR, root) for name in ("sample_screens", "samples")]))
    state = _State(engine, batch, root, output, sample_roots)
    template = (DEMO_DIR / "templates" / "workbench.html").read_text(encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        server_version = "UITriage/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Queries contain asset tokens; avoid copying them into logs.
            LOGGER.info("%s %s", self.command, urlparse(self.path).path)

        def _headers(self, status: int, mime: str, length: int | None = None, download: str | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
            if length is not None:
                self.send_header("Content-Length", str(length))
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.end_headers()

        def _send(self, body: bytes, mime: str, status: int = 200, download: str | None = None) -> None:
            self._headers(status, mime, len(body), download)
            self.wfile.write(body)

        def _json(self, payload: Any, status: int = 200) -> None:
            self._send(json.dumps(payload, ensure_ascii=False, allow_nan=False, default=str).encode(), "application/json; charset=utf-8", status)

        def _error(self, status: int, message: str) -> None:
            self._json({"ok": False, "error": _safe_text(message, state.roots)}, status)

        def _local_request(self) -> bool:
            parsed_host = urlparse("//" + self.headers.get("Host", "")).hostname
            # Block DNS rebinding; POST also requires same-origin or the page token.
            if parsed_host not in {"127.0.0.1", "localhost", "::1"}:
                self._error(403, "Use the workbench's localhost URL")
                return False
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{self.headers.get('Host')}":
                self._error(403, "Cross-origin requests are not allowed")
                return False
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                self._error(403, "Cross-site requests are not allowed")
                return False
            return True

        def _valid_post_token(self) -> bool:
            # Origin checks are not present on every local client; require the
            # per-page token as an additional guard for state-changing routes.
            supplied = self.headers.get("X-Workbench-Token", "")
            return bool(supplied) and secrets.compare_digest(supplied, state.csrf)

        def _read_json(self) -> dict[str, Any]:
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("Chunked request bodies are not supported")
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip() != "application/json":
                raise ValueError("Content-Type must be application/json")
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("Invalid Content-Length") from exc
            if size <= 0 or size > MAX_BODY:
                raise ValueError("Request body must be between 1 byte and 48 MiB")
            self.connection.settimeout(30)
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("Incomplete request body")
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
            return payload

        def do_GET(self) -> None:
            if not self._local_request():
                return
            route = urlparse(self.path)
            try:
                if route.path == "/":
                    initial = {"health": state.status(), "batch": state.public_batch(), "csrf": state.csrf}
                    encoded = json.dumps(initial, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
                    self._send(template.replace("/*__INITIAL_STATE__*/null", encoded, 1).encode(), "text/html; charset=utf-8")
                elif route.path == "/api/health":
                    self._json(state.status())
                elif route.path == "/api/result":
                    self._json(state.public_batch())
                elif route.path == "/api/events":
                    self._events()
                elif route.path.startswith("/api/roi-image/"):
                    match = re.fullmatch(r"/api/roi-image/([A-Za-z0-9_-]{1,80})/([01])/(before|after)", route.path)
                    path = state.roi_asset(match[1], int(match[2]), match[3]) if match and not route.query else None
                    if path is None:
                        self._error(404, "ROI image not registered in the current batch")
                        return
                    image = path.read_bytes()
                    if _mime(image) != "image/png":
                        self._error(415, "Only registered PNG crops are served")
                        return
                    self._send(image, "image/png")
                elif route.path == "/assets":
                    query = parse_qs(route.query)
                    token = (query.get("token") or [""])[0]
                    path = state.assets.get(token)
                    if not path or set(query) != {"token"}:
                        self._error(404, "Image token not found")
                        return
                    # Re-resolve on each access so replacing a file with a symlink
                    # after token registration cannot escape the approved root.
                    resolved = path.resolve(strict=True)
                    if resolved != path or not _under(resolved, state.roots) or not resolved.is_file() or resolved.stat().st_size > MAX_IMAGE:
                        self._error(403, "Image is outside the approved asset roots")
                        return
                    image = resolved.read_bytes()
                    mime = _mime(image)
                    if not mime:
                        self._error(415, "Only raster screenshot images are served")
                        return
                    self._send(image, mime)
                elif route.path in {"/api/report.md", "/api/issue.md", "/api/report.html"}:
                    if not state.status()["has_result"]:
                        self._error(409, "No result yet. Run a comparison first.")
                        return
                    exported = state.export_batch()
                    if route.path.endswith(".html"):
                        # Unique filenames avoid overlapping export requests.
                        file = output / ("report-" + secrets.token_hex(8) + ".html")
                        try:
                            write_html(exported, file)
                            self._send(file.read_bytes(), "text/html; charset=utf-8", download="ui-regression-report.html")
                        finally:
                            if file.is_file() and file.parent == output:
                                file.unlink()
                    else:
                        issue = route.path == "/api/issue.md"
                        text = issue_draft(exported) if issue else markdown_report(exported)
                        self._send(text.encode(), "text/markdown; charset=utf-8", download="ui-regression-issue.md" if issue else "ui-regression-report.md")
                elif route.path == "/favicon.ico":
                    self._send(b"", "image/x-icon", 204)
                else:
                    self._error(404, "Endpoint not found")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (OSError, ValueError, TypeError) as exc:
                LOGGER.warning("GET %s failed: %s", route.path, exc)
                self._error(400, f"Unable to load this resource: {type(exc).__name__}")

        def _events(self) -> None:
            try:
                last = int(self.headers.get("Last-Event-ID", "0"))
            except ValueError:
                last = 0
            self._headers(200, "text/event-stream; charset=utf-8")
            self.wfile.write(("retry: 1500\nevent: ready\ndata: " + json.dumps(state.status()) + "\n\n").encode())
            self.wfile.flush()
            deadline = time.monotonic() + 24
            while not state.closed and time.monotonic() < deadline:
                with state.condition:
                    pending = [event for event in state.events if event["id"] > last]
                    if not pending:
                        state.condition.wait(timeout=3)
                        pending = [event for event in state.events if event["id"] > last]
                if pending:
                    for event in pending:
                        message = f"id: {event['id']}\nevent: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"
                        self.wfile.write(message.encode())
                        last = event["id"]
                else:
                    self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()

        def do_POST(self) -> None:
            if not self._local_request():
                return
            if not self._valid_post_token():
                self._error(403, "Missing or invalid workbench token")
                return
            route = urlparse(self.path).path
            if route not in {"/api/run", "/api/upload", "/api/generate"}:
                self._error(404, "Endpoint not found")
                return
            if state.engine is None:
                self._error(409, "Recorded run mode: inference and uploads are disabled. Start with a live engine to run new comparisons.")
                return
            try:
                payload = self._read_json()
                if route == "/api/upload":
                    if state.status()["busy"]:
                        self._error(409, "A model task is already running; wait for it to finish")
                        return
                    self._upload(payload)
                    return
                if route == "/api/run":
                    threshold = float(payload.get("gate_threshold", .15))
                    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
                        raise ValueError("gate_threshold must be a number between 0 and 1")
                    generate = payload.get("generate", True)
                    if not isinstance(generate, bool):
                        raise ValueError("generate must be a boolean")
                    if payload.get("upload_id"):
                        upload_id = str(payload["upload_id"])
                        if upload_id not in state.uploads:
                            raise ValueError("Unknown upload_id; upload the screenshots again")
                        baseline, candidate = state.uploads[upload_id]
                    else:
                        baseline = state.sample_dir(payload.get("baseline_dir"), "sample_screens/baseline")
                        candidate = state.sample_dir(payload.get("candidate_dir"), "sample_screens/candidate")
                    single_roi = payload.get("single_roi", False)
                    if not isinstance(single_roi, bool):
                        raise ValueError("single_roi must be a boolean")
                    options = {"single_roi": single_roi} if "single_roi" in payload else {}
                    job = state.start("run", lambda: state.engine.run(str(baseline), str(candidate), gate_threshold=threshold, generate=generate, progress=state.progress, **options))
                else:
                    pair_id = str(payload.get("id", ""))
                    with state.lock:
                        pair = next((p for p in (state.batch or {}).get("pairs", []) if str(p.get("id")) == pair_id), None)
                    if pair is None:
                        raise ValueError("Unknown pair id")
                    job = state.start("generate", lambda: state.engine.generate_report(pair_id))
                if job is None:
                    self._error(409, "A model task is already running; wait for it to finish")
                else:
                    self._json({"ok": True, "accepted": True, "job_id": job}, 202)
            except (ValueError, TypeError, KeyError, OSError) as exc:
                LOGGER.warning("POST %s rejected: %s", route, exc)
                self._error(400, str(exc))
            except Exception:
                LOGGER.exception("POST %s failed", route)
                self._error(500, "The request failed. Check the local server log for details.")

        def _upload(self, payload: dict[str, Any]) -> None:
            prepared: dict[str, list[tuple[str, bytes]]] = {}
            for side in ("baseline", "candidate"):
                files = payload.get(side)
                if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
                    raise ValueError(f"{side} must contain 1–{MAX_FILES} screenshots")
                names: set[str] = set()
                prepared[side] = []
                for entry in files:
                    if not isinstance(entry, dict):
                        raise ValueError("Each upload must be an object with name and data")
                    name = str(entry.get("name", ""))
                    if not name or len(name) > 180 or name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name or any(ord(c) < 32 for c in name):
                        raise ValueError("Screenshot names must be plain filenames without directories")
                    if Path(name).suffix.lower() not in RASTER_SUFFIXES:
                        raise ValueError("Supported screenshots: PNG, JPEG, WebP, GIF, BMP")
                    if name.casefold() in names:
                        raise ValueError("Duplicate screenshot filenames in one side")
                    names.add(name.casefold())
                    encoded = entry.get("data", entry.get("base64"))
                    if not isinstance(encoded, str):
                        raise ValueError("Screenshot data must be base64 text")
                    if encoded.startswith("data:"):
                        if ";base64," not in encoded[:100]:
                            raise ValueError("Image data URL must use base64")
                        encoded = encoded.split(",", 1)[1]
                    if len(encoded) > (MAX_IMAGE * 4 // 3 + 8):
                        raise ValueError("Each screenshot must be at most 12 MiB")
                    try:
                        image = base64.b64decode(encoded, validate=True)
                    except (ValueError, base64.binascii.Error) as exc:
                        raise ValueError("Invalid base64 screenshot data") from exc
                    if not image or len(image) > MAX_IMAGE or not _mime(image):
                        raise ValueError("Invalid raster screenshot or image exceeds 12 MiB")
                    prepared[side].append((name, image))
            upload_id = secrets.token_urlsafe(18)
            directory = output / "uploads" / upload_id
            # Names are validated, storage ids are generated, and storage roots
            # are checked after resolution before writing any bytes.
            uploads_path = output / "uploads"
            uploads_path.mkdir(parents=True, exist_ok=True)
            if uploads_path.is_symlink() or uploads_path.resolve() != uploads_path:
                raise ValueError("Unsafe upload storage directory")
            directory.mkdir(exist_ok=False)
            upload_root = uploads_path.resolve()
            for side, files in prepared.items():
                destination = directory / side
                destination.mkdir()
                if not destination.resolve().is_relative_to(upload_root):
                    raise ValueError("Unsafe upload storage directory")
                for name, image in files:
                    target = destination / name
                    if target.resolve().parent != destination.resolve():
                        raise ValueError("Unsafe screenshot filename")
                    with target.open("xb") as stream:
                        stream.write(image)
            state.uploads[upload_id] = (directory / "baseline", directory / "candidate")
            self._json({"ok": True, "upload_id": upload_id, "baseline_count": len(prepared["baseline"]), "candidate_count": len(prepared["candidate"])}, 201)

    if host == "::1":
        import socket
        class IPv6Server(_Server):
            address_family = socket.AF_INET6
        server = IPv6Server((host, port), Handler)
    else:
        server = _Server((host, port), Handler)
    server.triage_state = state
    return server
