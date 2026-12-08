"""Local chest image classification over preset JEV candidates, with follow-up."""

import argparse
import json
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageOps

from engine import Assistant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--lora")
    parser.add_argument("--output", type=Path, default=Path.home() / "wepm-pneumonia-runs")
    parser.add_argument("--port", type=int, default=8774)
    parser.add_argument("--idle-timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.idle_timeout < 1:
        parser.error("idle-timeout must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    Image.MAX_IMAGE_PIXELS = 20_000_000
    directory = Path(__file__).resolve().parent
    lock = threading.RLock()
    pool = ThreadPoolExecutor(max_workers=1)
    state = {"status": "idle", "message": "Choose an image to begin", "session": None}
    images, sessions = {}, {}
    engine = None
    last_action = time.monotonic()

    def register_image(path, name):
        ident = uuid.uuid4().hex
        with Image.open(path) as source:
            if source.width * source.height > Image.MAX_IMAGE_PIXELS:
                raise ValueError("Upload an image no larger than 20 megapixels.")
            if source.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Upload a JPG, PNG or WebP image.")
            prepared = ImageOps.fit(
                ImageOps.exif_transpose(source).convert("RGB"), (224, 224),
                method=Image.Resampling.BICUBIC,
            )
        target = args.output / f"image-{ident}.png"
        prepared.save(target)
        images[ident] = target
        return {"id": ident, "url": f"/images/{ident}", "name": name}

    examples = []
    sources = json.loads((directory / "assets/sources.json").read_text())
    for sample in sources["images"]:
        examples.append(register_image(
            directory / "assets" / sample["file"], f"Example {len(examples) + 1}"
        ))

    def save_session(session):
        (args.output / f"session-{session['id']}.json").write_text(
            json.dumps(session, ensure_ascii=False, indent=2) + "\n"
        )

    def run_job(kind, payload):
        nonlocal engine, last_action
        try:
            if engine is None:
                with lock:
                    state["message"] = "Preparing assistant…"
                engine = Assistant(args.model, args.lora)
            if kind == "analyze":
                with lock:
                    state["message"] = "Reviewing image…"
                prediction = engine.classify(
                    images[payload["image"]], use_lora=payload["use_lora"]
                )
                session = {
                    "id": uuid.uuid4().hex,
                    "image": payload["image"],
                    "prediction": prediction,
                    "messages": [],
                }
                sessions[session["id"]] = session
                save_session(session)
                with lock:
                    state.update(status="done", message="Image review complete", session=session)
                return
            else:
                session = sessions[payload["session"]]
                prompt = session["messages"] + [{"role": "user", "content": payload["message"]}]
            with lock:
                state["message"] = "Preparing a reply…"
            reply = engine.reply(session["prediction"], prompt)
            session["messages"].append({"role": "user", "content": payload["message"]})
            session["messages"].append({"role": "assistant", "content": reply["text"], "source": reply["source"]})
            sessions[session["id"]] = session
            save_session(session)
            with lock:
                state.update(status="done", message="Ready for your questions", session=session)
        except Exception as exc:
            traceback.print_exc()
            with lock:
                state.update(status="error", message=str(exc))
        finally:
            last_action = time.monotonic()

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, value, status=200):
            raw = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def send_file(self, path, mime):
            raw = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                return self.send_file(directory / "index.html", "text/html; charset=utf-8")
            if path == "/api/config":
                return self.send_json({"model": Path(args.model).name, "has_lora": bool(args.lora),
                                       "examples": examples})
            if path == "/api/status":
                with lock:
                    return self.send_json(state)
            parts = path.strip("/").split("/")
            if len(parts) == 2 and parts[0] == "images" and parts[1] in images:
                return self.send_file(images[parts[1]], "image/png")
            self.send_error(404)

        def do_POST(self):
            nonlocal last_action
            try:
                path = urlsplit(self.path).path
                length = int(self.headers.get("Content-Length", "0"))
                if path == "/api/upload":
                    if not 0 < length <= 20 * 1024**2:
                        raise ValueError("Upload an image no larger than 20 MB.")
                    raw = self.rfile.read(length)
                    if len(raw) != length:
                        raise ValueError("Upload incomplete. Please try again.")
                    uploaded = args.output / f"upload-{uuid.uuid4().hex}"
                    uploaded.write_bytes(raw)
                    last_action = time.monotonic()
                    return self.send_json(register_image(uploaded, "Uploaded image"))
                if path not in {"/api/analyze", "/api/chat"}:
                    return self.send_json({"error": "Unknown endpoint"}, 404)
                if not 0 < length <= 16000:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(length))
                kind = path.rsplit("/", 1)[-1]
                if kind == "analyze":
                    if payload.get("image") not in images:
                        raise ValueError("Choose an image first.")
                    payload["use_lora"] = bool(payload.get("use_lora"))
                    if payload["use_lora"] and not args.lora:
                        raise ValueError("No Decision LoRA is configured.")
                else:
                    if payload.get("session") not in sessions:
                        raise ValueError("Analyze an image before asking questions.")
                    if not isinstance(payload.get("message"), str) or not 0 < len(payload["message"].strip()) <= 1500:
                        raise ValueError("Enter a question of 1–1500 characters.")
                    payload["message"] = payload["message"].strip()
                with lock:
                    if state["status"] == "running":
                        return self.send_json({"error": "Wait for the current response to finish."}, 409)
                    state.update(status="running", message="Preparing…")
                    if kind == "analyze":
                        state["session"] = None
                    last_action = time.monotonic()
                pool.submit(run_job, kind, payload)
                return self.send_json({"status": "running"}, 202)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                return self.send_json({"error": str(exc)}, 400)

        def log_message(self, format, *values):
            if not self.path.startswith("/api/status"):
                super().log_message(format, *values)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)

    def retire_when_idle():
        while True:
            time.sleep(5)
            with lock:
                if state["status"] != "running" and time.monotonic() - last_action > args.idle_timeout:
                    server.shutdown()
                    return

    threading.Thread(target=retire_when_idle, daemon=True).start()
    print(f"WePM medical demo: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
