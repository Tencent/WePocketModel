"""Local screenshot-to-calendar demo. Run from any directory with --model PATH."""

import argparse
import io
import json
import logging
import math
import secrets
import socket
import sys
import threading
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image, UnidentifiedImageError
from calendar_export import confirmed_event, export_ics
from calendar_store import CalendarStore, Conflict, NotFound, default_data_dir
from extraction import parse_extraction

HERE = Path(__file__).resolve().parent
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 30_000_000
PROMPT = (
    "请读取图片中的具体活动信息。活动名称取完整的实际活动标题，"
    "不要用平台名、栏目名或配图文字。按以下五行格式输出。"
    "日期和钟点按原文，缺失内容写未提供，不要猜测。\n"
    "活动名称：\n开始时间：\n结束时间：\n活动地点：\n报名时间："
)
FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}


class DemoHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def log_message(self, *args):
        pass

    def respond(
        self,
        status,
        data,
        content_type="application/json; charset=utf-8",
        filename=None,
    ):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; style-src 'self'; script-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
            )
            if filename:
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{filename}"'
                )
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass

    def allowed(self, post=False):
        host = self.headers.get("Host", "")
        hosts = {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        }
        origin = self.headers.get("Origin")
        if host not in hosts or (origin and origin != "http://" + host):
            self.respond(403, {"error": "请从本机页面访问此 Demo。"})
            return False
        if post and self.headers.get("X-Demo-Request") != "1":
            self.respond(403, {"error": "请通过 Demo 网页提交请求。"})
            return False
        return True

    def do_GET(self):
        if not self.allowed():
            return
        path = urlsplit(self.path).path
        if path.startswith("/api/"):
            self.calendar_request("GET")
        elif path == "/health":
            self.respond(
                200,
                {
                    "ready": True,
                    "busy": self.server.inference_lock.locked(),
                    "device": getattr(self.server, "device", "unknown"),
                    "inference_ready": self.server.extractor is not None,
                },
            )
        elif path in self.server.static:
            file, content_type = self.server.static[path]
            self.respond(200, file.read_bytes(), content_type)
        else:
            self.respond(404, {"error": "页面不存在。"})

    def read_body(self, limit):
        if self.headers.get("Transfer-Encoding"):
            raise ValueError("不支持分块上传。")
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("请求长度无效。") from exc
        if size > limit:
            self.respond(
                413, {"error": "文件过大，请使用不超过 8 MiB 的图片或缩短导出文字。"}
            )
            return None
        if size <= 0:
            raise ValueError("请上传图片或填写导出信息。")
        data = self.rfile.read(size)
        if len(data) != size:
            raise ValueError("上传不完整，请重试。")
        return data

    def do_POST(self):
        if not self.allowed(post=True):
            return
        if urlsplit(self.path).path.startswith("/api/"):
            self.calendar_request("POST")
            return
        try:
            if self.path == "/extract":
                self.extract()
            elif self.path == "/export":
                self.export()
            else:
                self.respond(404, {"error": "接口不存在。"})
        except (
            ValueError,
            OSError,
            UnidentifiedImageError,
            Image.DecompressionBombError,
            socket.timeout,
        ):
            self.respond(400, {"error": "请求无效，请检查图片格式、大小或导出字段。"})
        except Exception:
            logging.exception("Demo request failed")
            self.respond(503, {"error": "处理失败，请查看终端信息后重试。"})

    def extract(self):
        if self.server.extractor is None:
            self.respond(
                503, {"error": "当前为纯日历模式。图片识别需要用 --model 启动服务。"}
            )
            return
        mime = self.headers.get_content_type()
        if mime not in FORMATS:
            raise ValueError("不支持的图片格式")
        data = self.read_body(MAX_IMAGE_BYTES)
        if data is None:
            return
        with Image.open(io.BytesIO(data)) as image:
            if image.format != FORMATS[mime] or image.width * image.height > MAX_PIXELS:
                raise ValueError("图片格式不匹配或尺寸过大")
            image.load()
        if not self.server.inference_lock.acquire(blocking=False):
            self.respond(503, {"error": "模型正在识别另一张图片，请稍后重试。"})
            return
        try:
            result = self.server.extractor(data)
            text = result["text"]
            if not isinstance(text, str) or len(text) > 16000:
                raise ValueError("invalid model response")
            draft = parse_extraction(text)
            draft["seconds"] = result.get("seconds")
            if result.get("finish_reason") == "length":
                draft["warnings"].insert(
                    0, "模型输出达到长度上限，可能不完整，请核对原图。"
                )
            self.respond(200, draft)
        except Exception:
            logging.exception("WePM inference failed")
            self.respond(
                503, {"error": "图片识别失败，请查看终端信息或换一张清晰图片后重试。"}
            )
        finally:
            self.server.inference_lock.release()

    def export(self):
        if self.headers.get_content_type() != "application/json":
            raise ValueError("expected JSON")
        data = self.read_body(32000)
        if data is None:
            return
        try:
            payload = json.loads(data)
            if not isinstance(payload, dict) or payload.get("format") not in {
                "json",
                "ics",
            }:
                raise ValueError("请选择 JSON 或日历文件")
            event = confirmed_event(payload.get("event"))
        except (ValueError, TypeError) as exc:
            self.respond(400, {"error": str(exc)})
            return
        if payload["format"] == "ics":
            self.respond(
                200, export_ics(event), "text/calendar; charset=utf-8", "event.ics"
            )
        else:
            self.respond(
                200,
                json.dumps(event, ensure_ascii=False, indent=2).encode("utf-8"),
                "application/json; charset=utf-8",
                "event.json",
            )

    def do_PUT(self):
        if self.allowed(post=True):
            self.calendar_request("PUT")

    def do_DELETE(self):
        if self.allowed(post=True):
            self.calendar_request("DELETE")

    def calendar_request(self, method):
        path = urlsplit(self.path).path
        if method == "GET" and path == "/api/session":
            self.respond(200, {"token": self.server.calendar_token})
            return
        token = self.headers.get("X-Calendar-Token", "")
        if not secrets.compare_digest(
            token.encode("utf-8"), self.server.calendar_token.encode("ascii")
        ):
            self.respond(
                403,
                {
                    "error": "日历会话已过期，请刷新页面重试。",
                    "code": "session_expired",
                },
            )
            return
        try:
            store = self.server.calendar
            if method == "GET" and path == "/api/backup":
                self.respond(200, store.backup(), filename="calendar-backup.json")
            elif method == "GET" and path == "/api/events":
                query = parse_qs(
                    urlsplit(self.path).query, max_num_fields=4, strict_parsing=True
                )
                keys = ("start_day", "end_day", "start_utc", "end_utc")
                if set(query) != set(keys) or any(len(query[k]) != 1 for k in keys):
                    raise ValueError("请提供完整的日历查询范围")
                self.respond(200, store.list_range(*(query[k][0] for k in keys)))
            elif method == "GET" and path.startswith("/api/events/"):
                suffix = path.removeprefix("/api/events/")
                if suffix.endswith("/ics"):
                    row = store.get(suffix.removesuffix("/ics"))
                    self.respond(
                        200,
                        export_ics(row["event"], row["id"], row["version"]),
                        "text/calendar; charset=utf-8",
                        "event.ics",
                    )
                else:
                    self.respond(200, store.get(suffix))
            elif method in {"POST", "PUT", "DELETE"}:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("请使用 JSON 格式提交")
                data = self.read_body(32000)
                if data is None:
                    return
                payload = json.loads(data)
                if not isinstance(payload, dict):
                    raise ValueError("日程格式无效")
                if method == "POST" and path == "/api/events":
                    self.respond(
                        201, store.create(payload.get("id"), payload.get("event"))
                    )
                elif method in {"PUT", "DELETE"} and path.startswith("/api/events/"):
                    key = path.removeprefix("/api/events/")
                    if method == "PUT":
                        self.respond(
                            200,
                            store.update(
                                key, payload.get("version"), payload.get("event")
                            ),
                        )
                    else:
                        store.delete(key, payload.get("version"))
                        self.respond(200, {"deleted": True})
                else:
                    self.respond(404, {"error": "日历接口不存在。"})
            else:
                self.respond(404, {"error": "日历接口不存在。"})
        except Conflict as exc:
            self.respond(409, {"error": str(exc)})
        except NotFound as exc:
            self.respond(404, {"error": str(exc)})
        except (ValueError, TypeError, OverflowError, socket.timeout):
            self.respond(
                400, {"error": "日程信息或查询范围无效，请检查日期、时间和必填项。"}
            )
        except Exception:
            logging.exception("Calendar request failed")
            self.respond(
                503, {"error": "日历暂时无法保存或读取，本次输入已保留，请稍后重试。"}
            )


class DemoServer(ThreadingHTTPServer):
    def server_close(self):
        super().server_close()
        temporary = getattr(self, "temporary_data", None)
        if temporary:
            temporary.cleanup()
            self.temporary_data = None


def create_server(extractor, port=0, data_dir=None):
    temporary = tempfile.TemporaryDirectory() if data_dir is None else None
    try:
        calendar = CalendarStore(temporary.name if temporary else data_dir)
        server = DemoServer(("127.0.0.1", port), DemoHandler)
    except Exception:
        if temporary:
            temporary.cleanup()
        raise
    server.temporary_data = temporary
    server.calendar = calendar
    server.calendar_token = secrets.token_urlsafe(32)
    server.extractor = extractor
    server.inference_lock = threading.Lock()
    server.static = {
        "/": (HERE / "web/index.html", "text/html; charset=utf-8"),
        "/app.js": (HERE / "web/app.js", "text/javascript; charset=utf-8"),
        "/style.css": (HERE / "web/style.css", "text/css; charset=utf-8"),
    }
    for name in ("calendar.js", "calendar_model.mjs", "calendar.css"):
        server.static["/" + name] = (
            HERE / "web" / name,
            "text/css; charset=utf-8"
            if name.endswith(".css")
            else "text/javascript; charset=utf-8",
        )
    for file in (HERE / "samples").glob("*.png"):
        server.static["/samples/" + file.name] = (file, "image/png")
    return server


def load_extractor(model_path, device, threads, min_free_gib=None):
    sys.path.insert(0, str(HERE.parents[1] / "inference"))
    import torch
    from runtime import UniModelTransformers

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    options = {} if min_free_gib is None else {"min_free_gib": min_free_gib}
    model = UniModelTransformers(model_path, device=device, **options)

    def extract(data):
        result = model.generate(
            [{"type": "image", "bytes": data}, {"type": "text", "text": PROMPT}], 384
        )
        return {key: result.get(key) for key in ("text", "seconds", "finish_reason")}

    return extract


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, help="Complete local WePM model directory"
    )
    parser.add_argument(
        "--calendar-only",
        action="store_true",
        help="Use the saved calendar without loading a model",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir(),
        help="Private application data directory",
    )
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--port", type=int, default=8094)
    parser.add_argument(
        "--min-free-gib",
        type=float,
        default=None,
        help="Explicit free CUDA memory threshold in GiB; default is the runtime's weights + 2 GiB",
    )
    args = parser.parse_args(argv)
    if (
        (not args.calendar_only and (args.model is None or not args.model.is_dir()))
        or args.threads < 1
        or not 0 < args.port < 65536
    ):
        parser.error(
            "Provide a complete model directory, positive thread count and valid port"
        )
    if args.min_free_gib is not None and (
        not math.isfinite(args.min_free_gib) or args.min_free_gib < 0
    ):
        parser.error("--min-free-gib must be finite and nonnegative")
    return args


def main():
    args = parse_args()
    # Reserve the port before the expensive load, but serve only after the model is ready.
    server = create_server(None, args.port, args.data_dir)
    server.device = "none" if args.calendar_only else args.device
    try:
        if not args.calendar_only:
            print("Loading local WePM model...", flush=True)
            server.extractor = load_extractor(
                args.model.resolve(), args.device, args.threads, args.min_free_gib
            )
        print(f"Calendar data: {server.calendar.path}", flush=True)
        print(
            f"Ready: http://127.0.0.1:{server.server_port} (Ctrl+C to stop)", flush=True
        )
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
