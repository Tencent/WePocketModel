import io
import json
import threading
import unittest
from http.client import HTTPConnection
from PIL import Image
from app import create_server


def image_bytes():
    out = io.BytesIO()
    Image.new("RGB", (10, 10), "white").save(out, format="PNG")
    return out.getvalue()


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.calls = 0

        def extract(data):
            self.calls += 1
            return {
                "text": "活动名称：交流会\n开始时间：2027-01-09 14:00\n结束时间：2027-01-09 16:00",
                "seconds": 0.1,
                "finish_reason": "eos",
            }

        self.server = create_server(extract, 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_port

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def request(self, method, path, body=None, headers=None):
        client = HTTPConnection("127.0.0.1", self.port, timeout=5)
        all_headers = {"X-Demo-Request": "1", **(headers or {})}
        client.request(method, path, body, all_headers)
        response = client.getresponse()
        result = (response.status, dict(response.getheaders()), response.read())
        client.close()
        return result

    def test_home_health_and_static_paths(self):
        self.assertEqual(self.request("GET", "/")[0], 200)
        self.assertEqual(self.request("GET", "/health")[0], 200)
        self.assertEqual(self.request("GET", "/../../app.py")[0], 404)

    def test_real_upload_decoding_and_draft(self):
        status, _, data = self.request(
            "POST", "/extract", image_bytes(), {"Content-Type": "image/png"}
        )
        self.assertEqual(status, 200)
        draft = json.loads(data)
        self.assertEqual(draft["title"], "交流会")
        self.assertEqual(draft["start"], "2027-01-09T14:00:00")
        self.assertEqual(self.calls, 1)

    def test_invalid_uploads_and_size_rejected_before_inference(self):
        for content, headers, expected in [
            (b"bad", {"Content-Type": "image/png"}, 400),
            (image_bytes(), {"Content-Type": "text/plain"}, 400),
            (
                b"",
                {"Content-Type": "image/png", "Content-Length": str(9 * 1024 * 1024)},
                413,
            ),
        ]:
            with self.subTest(expected=expected):
                self.assertEqual(
                    self.request("POST", "/extract", content, headers)[0], expected
                )
        self.assertEqual(self.calls, 0)

    def test_foreign_origin_host_and_missing_custom_header_rejected(self):
        for headers in [
            {"Origin": "https://example.com"},
            {"Host": "evil.example"},
            {"X-Demo-Request": ""},
        ]:
            with self.subTest(headers=headers):
                self.assertEqual(
                    self.request(
                        "POST",
                        "/extract",
                        image_bytes(),
                        {"Content-Type": "image/png", **headers},
                    )[0],
                    403,
                )

    def test_busy_model_and_model_failure_are_recoverable(self):
        self.server.inference_lock.acquire()
        try:
            self.assertEqual(
                self.request(
                    "POST", "/extract", image_bytes(), {"Content-Type": "image/png"}
                )[0],
                503,
            )
        finally:
            self.server.inference_lock.release()

        def fail(data):
            raise RuntimeError("private implementation detail")

        self.server.extractor = fail
        with self.assertLogs(level="ERROR"):
            status, _, data = self.request(
                "POST", "/extract", image_bytes(), {"Content-Type": "image/png"}
            )
        self.assertEqual(status, 503)
        self.assertNotIn(b"private implementation detail", data)

    def test_json_and_calendar_export_require_confirmation(self):
        event = dict(
            title="交流会",
            location="一楼",
            start="2027-01-09T14:00",
            end="2027-01-09T16:00",
            utc_offset="+08:00",
            confirmed=True,
        )
        for fmt in ["json", "ics"]:
            status, headers, data = self.request(
                "POST",
                "/export",
                json.dumps({"format": fmt, "event": event}),
                {"Content-Type": "application/json"},
            )
            self.assertEqual(status, 200)
            self.assertIn("attachment", headers["Content-Disposition"])
            self.assertIn(
                b"BEGIN:VCALENDAR" if fmt == "ics" else b'"confirmed": true', data
            )
        event["confirmed"] = False
        self.assertEqual(
            self.request(
                "POST",
                "/export",
                json.dumps({"format": "ics", "event": event}),
                {"Content-Type": "application/json"},
            )[0],
            400,
        )

    def test_invalid_export_payloads(self):
        for body in [b"bad", b"[]", b'{"format":"xml","event":{}}']:
            self.assertEqual(
                self.request(
                    "POST", "/export", body, {"Content-Type": "application/json"}
                )[0],
                400,
            )


if __name__ == "__main__":
    unittest.main()
