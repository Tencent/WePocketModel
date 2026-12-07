"""Local browser demo. Uses the training environment; no extra web dependency."""

import argparse
import json
import mimetypes
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from localize import Localizer
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--lora")
    parser.add_argument("--example", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parent / "outputs"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tile-batch-size", type=int, default=8)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument(
        "--idle-timeout",
        type=int,
        default=1800,
        help="exit after idle seconds; active inference is drained",
    )
    args = parser.parse_args()
    if args.idle_timeout < 1:
        parser.error("idle-timeout must be positive")
    if args.tile_batch_size < 1:
        parser.error("tile-batch-size must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    Image.MAX_IMAGE_PIXELS = 120_000_000
    uploads = {}
    result_dirs = {}
    state = {"status": "idle", "progress": 0, "message": "Upload an aerial image to get started"}
    lock = threading.RLock()
    last_action = time.monotonic()
    runner = None
    pool = ThreadPoolExecutor(max_workers=1)

    def register_image(path):
        with Image.open(path) as im:
            width, height = im.size
            if width * height > Image.MAX_IMAGE_PIXELS or min(width, height) < 16:
                raise ValueError("Images must be at least 16 × 16 pixels and no larger than 120 megapixels.")
            if im.format not in {"JPEG", "PNG", "TIFF", "WEBP"}:
                raise ValueError("Upload a JPEG, PNG, TIFF or WebP image.")
            fmt = im.format
        ident = uuid.uuid4().hex
        uploads[ident] = {
            "path": path.resolve(),
            "width": width,
            "height": height,
            "format": fmt,
        }
        return {
            "id": ident,
            "width": width,
            "height": height,
            "url": f"/uploads/{ident}",
        }

    example = register_image(args.example) if args.example else None

    def progress(fraction, message):
        with lock:
            state.update(progress=fraction, message=message)

    def run_job(payload, ident):
        nonlocal runner, last_action
        try:
            if runner is None:
                progress(0, "Loading the WePM base model and Embed adapter")
                runner = Localizer(
                    args.model, args.lora, args.device, args.tile_batch_size
                )
            directory = args.output / ident
            result = runner.run(
                uploads[payload["image"]]["path"],
                payload["instruction"],
                directory,
                use_lora=payload["use_lora"],
                sizes=payload["sizes"],
                overlap=payload["overlap"],
                progress=progress,
            )
            with lock:
                result_dirs[ident] = directory
                state.update(
                    status="done",
                    result={k: v for k, v in result.items() if k != "tiles"},
                    files={
                        name: f"/results/{ident}/{name}"
                        for name in (
                            "original.png",
                            "overlay.png",
                            "heatmap.png",
                            "result.json",
                        )
                    },
                )
        except Exception as exc:
            traceback.print_exc()
            with lock:
                state.update(status="error", message=str(exc))
        finally:
            last_action = time.monotonic()

    class Handler(BaseHTTPRequestHandler):
        def json_response(self, value, status=200):
            data = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def file_response(self, path, mime=None):
            self.send_response(200)
            self.send_header(
                "Content-Type",
                mime
                or mimetypes.guess_type(path.name)[0]
                or "application/octet-stream",
            )
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            with path.open("rb") as stream:
                shutil.copyfileobj(stream, self.wfile)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                return self.file_response(Path(__file__).with_name("index.html"))
            if path == "/api/config":
                return self.json_response(
                    {
                        "example": example,
                        "model": Path(args.model.rstrip("/")).name,
                        "has_lora": bool(args.lora),
                        "idle_minutes": args.idle_timeout / 60,
                    }
                )
            if path == "/api/status":
                with lock:
                    return self.json_response(state)
            parts = path.strip("/").split("/")
            if len(parts) == 2 and parts[0] == "uploads" and parts[1] in uploads:
                item = uploads[parts[1]]
                # Browsers cannot display TIFF; render a preview without changing inference input.
                preview = args.output / f"preview-{parts[1]}.jpg"
                if not preview.exists():
                    from PIL import ImageOps

                    with Image.open(item["path"]) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        im.thumbnail((2048, 2048))
                        im.save(preview, quality=90)
                return self.file_response(preview)
            if (
                len(parts) == 3
                and parts[0] == "results"
                and parts[1] in result_dirs
                and parts[2]
                in {"original.png", "overlay.png", "heatmap.png", "result.json"}
            ):
                return self.file_response(result_dirs[parts[1]] / parts[2])
            self.send_error(404)

        def do_POST(self):
            nonlocal last_action
            try:
                path = urlsplit(self.path).path
                length = int(self.headers.get("Content-Length", "0"))
                if path == "/api/upload":
                    if not 0 < length <= 256 * 1024**2:
                        raise ValueError("Upload a file no larger than 256 MB.")
                    last_action = time.monotonic()
                    file = args.output / f"upload-{uuid.uuid4().hex}"
                    remaining = length
                    with file.open("xb") as stream:
                        while remaining:
                            block = self.rfile.read(min(1024 * 1024, remaining))
                            if not block:
                                raise ValueError("Upload incomplete. Please try again.")
                            stream.write(block)
                            remaining -= len(block)
                    return self.json_response(register_image(file))
                if path != "/api/run":
                    return self.json_response({"error": "Unknown endpoint"}, 404)
                if not 0 < length < 16000:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(length))
                if payload.get("image") not in uploads:
                    raise ValueError("Select an image first.")
                if (
                    not isinstance(payload.get("instruction"), str)
                    or not 0 < len(payload["instruction"].strip()) <= 1000
                ):
                    raise ValueError("Enter a localization instruction of 1–1000 characters.")
                payload["use_lora"] = bool(payload.get("use_lora"))
                if payload["use_lora"] and not args.lora:
                    raise ValueError("No LoRA adapter is configured for this service.")
                payload["sizes"] = tuple(
                    int(n.strip())
                    for n in str(payload.get("sizes", "256,512,768")).split(",")
                )
                payload["overlap"] = float(payload.get("overlap", 0.5))
                if (
                    not 1 <= len(payload["sizes"]) <= 5
                    or not all(128 <= n <= 2048 for n in payload["sizes"])
                    or not 0 <= payload["overlap"] <= 0.75
                ):
                    raise ValueError(
                        "Use up to 5 tile sizes between 128 and 2048 pixels, with overlap from 0 to 0.75."
                    )
                with lock:
                    if state["status"] == "running":
                        return self.json_response(
                            {"error": "A localization request is already running. Wait for it to finish."}, 409
                        )
                    state.clear()
                    selected = uploads[payload["image"]]
                    state.update(
                        status="running",
                        progress=0,
                        message="Preparing localization",
                        image={
                            "id": payload["image"],
                            "width": selected["width"],
                            "height": selected["height"],
                            "url": f"/uploads/{payload['image']}",
                        },
                    )
                    last_action = time.monotonic()
                pool.submit(run_job, payload, uuid.uuid4().hex)
                self.json_response({"status": "running"}, 202)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self.json_response({"error": str(exc)}, 400)

        def log_message(self, format, *values):
            if not self.path.startswith("/api/status"):
                super().log_message(format, *values)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)

    def idle_retirement():
        while True:
            time.sleep(5)
            with lock:
                if (
                    state["status"] != "running"
                    and time.monotonic() - last_action > args.idle_timeout
                ):
                    print("Idle timeout: closing demo and releasing GPU.", flush=True)
                    server.shutdown()
                    return

    threading.Thread(target=idle_retirement, daemon=True).start()
    print(f"WePM localization: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
