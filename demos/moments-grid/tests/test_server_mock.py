"""End-to-end integration tests against the --mock HTTP + SSE server."""

from __future__ import annotations

import http.client
import io
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from app import MomentsApp, MomentsHTTPServer
from wepm_backend import MockBackend


def _jpeg_bytes(w: int, h: int, color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (w, h), color=color)
    draw = ImageDraw.Draw(img)
    for x in range(0, w, 12):
        draw.line([(x, 0), (x, h)], fill=(255, 255, 255), width=2)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _build_multipart(files: list[tuple[str, bytes]]) -> tuple[str, bytes]:
    boundary = "----WePMTestBoundary7MA4YWxkTrZu0gW"
    parts: list[bytes] = []
    for filename, data in files:
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="files"; filename="{filename}"\r\n'
                f"Content-Type: image/jpeg\r\n\r\n"
            ).encode("utf-8")
            + data
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


class TestMockServerEndToEnd(unittest.TestCase):
    def _start_server(self, *, step_delay: float = 0.0):
        self._tmp_cache = tempfile.TemporaryDirectory()
        app = MomentsApp(
            MockBackend(step_delay=step_delay),
            sample_dir=APP_DIR / "sample_photos",
            cache_dir=Path(self._tmp_cache.name),
            cache_enabled=True,
        )
        server = MomentsHTTPServer(("127.0.0.1", 0), app)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, app, port

    def _stop_server(self, server: MomentsHTTPServer, app: MomentsApp) -> None:
        server.shutdown()
        server.server_close()
        app.close()
        self._tmp_cache.cleanup()

    def _get_json(self, port: int, path: str) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{port}{path}"
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def _post_json(self, port: int, path: str, body: dict) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{port}{path}"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def _read_sse(self, port: int, path: str) -> list[tuple[str, dict]]:
        events: list[tuple[str, dict]] = []
        url = f"http://127.0.0.1:{port}{path}"
        with urllib.request.urlopen(url, timeout=15) as resp:
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            event_type = None
            for raw_line in resp:
                line = raw_line.decode("utf-8").rstrip("\r\n")
                if not line or line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    event_type = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    payload = json.loads(line.split(":", 1)[1].strip())
                    events.append((event_type or "message", payload))
                    if event_type in {"result", "cancelled", "error"}:
                        break
        return events

    def test_full_rest_sse_upload_export_and_traversal_protection(self) -> None:
        server, app, port = self._start_server()
        try:
            # 1. Static index.html
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("WePM Moments Grid", html)

            # 2. GET /api/status
            code, status = self._get_json(port, "/api/status")
            self.assertEqual(code, 200)
            self.assertEqual(status["mode"], "mock")
            self.assertTrue(status["resident"])
            self.assertTrue(status["capabilities"]["sse"])

            # 3. GET /api/albums/sample
            code, sample = self._get_json(port, "/api/albums/sample")
            self.assertEqual(code, 200)
            self.assertEqual(sample["sessionId"], "sample")
            self.assertEqual(len(sample["photos"]), 45)

            # 4. POST /api/curate + SSE progress/result
            photo_ids = [p["id"] for p in sample["photos"]]
            code, job_info = self._post_json(
                port,
                "/api/curate",
                {
                    "sessionId": "sample",
                    "photoIds": photo_ids,
                    "theme": "海边周末，风景为主",
                    "exclude": "日落",
                    "targetCount": 9,
                    "portraitQuota": 2,
                    "lockedSlots": [],
                    "style": "casual",
                    "location": "青岛 · 小麦岛",
                },
            )
            self.assertEqual(code, 202)
            job_id = job_info["jobId"]

            events = self._read_sse(port, f"/api/curate/{job_id}/events")
            event_types = [t for t, _ in events]
            self.assertIn("progress", event_types)
            self.assertEqual(event_types[-1], "result")
            curate_res = events[-1][1]
            self.assertEqual(len(curate_res["slots"]), 9)
            self.assertIn("similarityMatrix", curate_res)
            self.assertEqual(len(curate_res["similarityMatrix"]), len(photo_ids))

            # 5. Category manual update + slot candidates
            target_pid = curate_res["slots"][0]["photoId"]
            code, cat_res = self._post_json(
                port,
                f"/api/sessions/sample/photos/{target_pid}/category",
                {"category": "street"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(cat_res["categorySource"], "manual")

            code, cand_res = self._post_json(
                port,
                "/api/slot/candidates",
                {
                    "sessionId": "sample",
                    "slotIndex": 2,
                    "currentSlots": curate_res["slots"],
                    "portraitQuota": 2,
                },
            )
            self.assertEqual(code, 200)
            self.assertIn("candidates", cand_res)
            self.assertLessEqual(len(cand_res["candidates"]), 3)

            # 6. Caption regenerate with avoidText
            first_text = curate_res["caption"]["text"]
            ordered_ids = [s["photoId"] for s in curate_res["slots"]]
            code, cap_res = self._post_json(
                port,
                "/api/caption/regenerate",
                {
                    "sessionId": "sample",
                    "orderedPhotoIds": ordered_ids,
                    "theme": "海边周末，风景为主",
                    "style": "casual",
                    "location": "青岛 · 小麦岛",
                    "avoidText": first_text,
                },
            )
            self.assertEqual(code, 200)
            self.assertNotEqual(cap_res["text"], first_text)
            self.assertTrue(cap_res["contactSheetUrl"].startswith("/api/sessions/sample/assets/"))

            # 7. POST /api/export + verify ZIP + verify X-Reference-Url
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/export",
                data=json.dumps(
                    {
                        "sessionId": "sample",
                        "orderedPhotoIds": ordered_ids,
                        "caption": cap_res["text"],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("Content-Type"), "application/zip")
                ref_url = resp.headers.get("X-Reference-Url")
                self.assertTrue(ref_url and ref_url.startswith("/api/sessions/sample/assets/"))
                zip_bytes = resp.read()

            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                names = zf.namelist()
                self.assertIn("reference.jpg", names)
                self.assertIn("caption.txt", names)
                self.assertEqual(zf.read("caption.txt").decode("utf-8"), cap_res["text"])
                numbered = [n for n in names if n[:3] in {f"{i:02d}_" for i in range(1, 10)}]
                self.assertEqual(len(numbered), 9)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}{ref_url}", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertGreater(len(resp.read()), 1000)

            # 8. POST /api/photos/upload (multipart/form-data)
            ctype, mp_body = _build_multipart(
                [
                    ("trip_1.jpg", _jpeg_bytes(320, 240, (40, 120, 220))),
                    ("trip_2.jpg", _jpeg_bytes(240, 320, (220, 140, 60))),
                ]
            )
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/photos/upload",
                data=mp_body,
                headers={"Content-Type": ctype},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                uploaded = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(len(uploaded["photos"]), 2)
            self.assertTrue(uploaded["sessionId"].startswith("u_"))

            # 9. Path traversal protection on assets & static routes (raw HTTP to keep .. unnormalized)
            for bad_path in (
                "/api/sessions/sample/assets/..%2fapp.py",
                "/api/sessions/sample/assets/../../app.py",
                "/api/sessions/sample/assets/secret.txt",
                "/..%2fapp.py",
                "/../app.py",
            ):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", bad_path)
                resp = conn.getresponse()
                resp.read()
                conn.close()
                self.assertIn(resp.status, (400, 404), f"Expected 400/404 for {bad_path}, got {resp.status}")
        finally:
            self._stop_server(server, app)

    def test_curate_cancel_terminates_sse_with_cancelled(self) -> None:
        server, app, port = self._start_server(step_delay=0.05)
        try:
            _, sample = self._get_json(port, "/api/albums/sample")
            photo_ids = [p["id"] for p in sample["photos"]]
            code, job_info = self._post_json(
                port,
                "/api/curate",
                {
                    "sessionId": "sample",
                    "photoIds": photo_ids,
                    "theme": "海边周末",
                    "exclude": "",
                    "targetCount": 9,
                    "portraitQuota": 2,
                    "lockedSlots": [],
                    "style": "casual",
                    "location": "",
                },
            )
            self.assertEqual(code, 202)
            job_id = job_info["jobId"]
            time.sleep(0.08)
            cancel_code, cancel_body = self._post_json(port, f"/api/curate/{job_id}/cancel", {})
            self.assertEqual(cancel_code, 200)
            self.assertTrue(cancel_body["cancelled"])

            events = self._read_sse(port, f"/api/curate/{job_id}/events")
            self.assertEqual(events[-1][0], "cancelled")
        finally:
            self._stop_server(server, app)


if __name__ == "__main__":
    unittest.main()
