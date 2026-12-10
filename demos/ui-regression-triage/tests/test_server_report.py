"""Offline HTTP and report contract tests for the local workbench."""
from __future__ import annotations

import base64
import http.client
import json
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

DEMO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEMO_DIR))

import server  # noqa: E402


# Header bytes are sufficient for the server's format sniffing. The demo engine
# performs actual image decoding during its own preflight validation.
PNG = b"\x89PNG\r\n\x1a\n"


class FakeEngine:
    def __init__(self):
        self.last_result = None
        self.run_args = None

    def run(self, baseline, candidate, *, gate_threshold, generate, progress):
        self.run_args = (baseline, candidate, gate_threshold, generate)
        progress(stage="embed", completed=1, total=1)
        baseline_image = next(Path(baseline).iterdir())
        candidate_image = next(Path(candidate).iterdir())
        pair = {
            "id": "case-1",
            "title": "Contract case",
            "baseline": str(baseline_image),
            "candidate": str(candidate_image),
            "noul": 0.82,
            "early_exit": False,
            "category": "layout_overlap_or_clipping",
            "severity": "P1",
            "release": "BLOCK",
            "pixel_diff": 0.2,
            "choice_probs": {"layout_overlap_or_clipping": 0.82},
            "score_probs": {"P1": 0.82},
            "regions": [{"name": "main", "drift": 0.7, "box": [0, 0, 1, 1]}],
            "timings": {"embed_s": 0.01, "gate_noul_s": 0.02, "generate_s": 0.0},
            "match": {"coarse_dim": 256, "fine_dim": 1024},
            "report": None,
        }
        self.last_result = {
            "pairs": [pair],
            "summary": {"total": 1, "regressions": 1, "early_exits": 0, "generated": 0, "wall_s": 0.03},
            "runtime": {"backend": "test", "device": "cpu", "precision": "fp32"},
            "gate_threshold": gate_threshold,
            "unmatched_baseline": [],
            "unmatched_candidate": [],
        }
        return self.last_result

    def generate_report(self, pair_id):
        pair = dict(self.last_result["pairs"][0])
        pair["report"] = {"text": "<script>alert('escaped')</script>", "finish_reason": "stop"}
        self.last_result["pairs"][0] = pair
        return pair


class WorkbenchHTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix="workbench-test-", dir=DEMO_DIR)
        self.root = Path(self.temp.name)
        self.engine = FakeEngine()
        self.httpd = server.make_server(
            engine=self.engine,
            asset_root=self.root,
            output_dir=self.root / "output",
            host="127.0.0.1",
            port=0,
        )
        self.thread = Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.host, self.port = self.httpd.server_address[:2]
        self.token = self.httpd.triage_state.csrf

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def request(self, method, path, payload=None, *, token=True):
        connection = http.client.HTTPConnection(self.host, self.port, timeout=3)
        body = None if payload is None else json.dumps(payload).encode()
        headers = {}
        if body is not None:
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        if token:
            headers["X-Workbench-Token"] = self.token
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        result = response.read()
        status = response.status
        content_type = response.getheader("Content-Type", "")
        connection.close()
        return status, content_type, result

    def wait_for_idle(self):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            status, _, body = self.request("GET", "/api/health", token=False)
            if status == 200 and not json.loads(body).get("busy"):
                return
            time.sleep(0.01)
        self.fail("background job did not become idle")

    def test_post_requires_page_token(self):
        status, _, page = self.request("GET", "/", token=False)
        self.assertEqual(status, 200)
        self.assertIn(b"const INITIAL = {", page)
        self.assertIn(b'"csrf"', page)
        self.assertIn(b"k.startsWith('P')?k.slice(1):k", page)
        self.assertIn(self.token.encode(), page)
        status, _, body = self.request("POST", "/api/run", {}, token=False)
        self.assertEqual(status, 403)
        self.assertIn("token", json.loads(body)["error"].lower())

    def test_upload_run_stream_and_report_contract(self):
        encoded = "data:image/png;base64," + base64.b64encode(PNG).decode("ascii")
        upload = {"baseline": [{"name": "base.png", "data": encoded}],
                  "candidate": [{"name": "candidate.png", "data": encoded}]}
        status, _, body = self.request("POST", "/api/upload", upload)
        self.assertEqual(status, 201, body)
        upload_id = json.loads(body)["upload_id"]

        # The event endpoint begins with a ready event, then supports SSE framing.
        connection = http.client.HTTPConnection(self.host, self.port, timeout=3)
        connection.request("GET", "/api/events")
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        self.assertIn("text/event-stream", response.getheader("Content-Type", ""))
        self.assertEqual(response.readline(), b"retry: 1500\n")
        self.assertEqual(response.readline(), b"event: ready\n")
        self.assertTrue(response.readline().startswith(b"data: "))
        self.assertEqual(response.readline(), b"\n")

        status, _, body = self.request("POST", "/api/run", {"upload_id": upload_id, "gate_threshold": 0.4, "generate": False})
        self.assertEqual(status, 202, body)
        progress_payloads = []
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not any(item.get("stage") == "embed" for item in progress_payloads):
            line = response.readline()
            if line.startswith(b"data: "):
                progress_payloads.append(json.loads(line[6:]))
        connection.close()
        self.assertTrue(any(item.get("stage") == "embed" for item in progress_payloads), progress_payloads)
        self.wait_for_idle()
        self.assertEqual(self.engine.run_args[2:], (0.4, False))

        status, _, body = self.request("GET", "/api/result", token=False)
        self.assertEqual(status, 200)
        batch = json.loads(body)
        pair = batch["pairs"][0]
        self.assertTrue(pair["baseline"].startswith("/assets?token="))
        self.assertTrue(pair["candidate"].startswith("/assets?token="))
        self.assertIn("choice_probs", pair)
        self.assertIn("score_probs", pair)
        self.assertEqual(pair["score_probs"], {"P1": 0.82})
        self.assertIn("regions", pair)
        self.assertIn("match", pair)

        status, mime, body = self.request("GET", "/api/report.md", token=False)
        self.assertEqual(status, 200)
        self.assertIn("text/markdown", mime)
        self.assertIn(b"Contract case", body)
        status, mime, body = self.request("GET", "/api/report.html", token=False)
        self.assertEqual(status, 200)
        self.assertIn("text/html", mime)
        self.assertIn(b"data:image/png;base64,", body)
        self.assertNotIn(str(self.root).encode(), body)

        status, _, body = self.request("POST", "/api/generate", {"id": "case-1"})
        self.assertEqual(status, 202, body)
        self.wait_for_idle()
        status, _, body = self.request("GET", "/api/result", token=False)
        self.assertEqual(json.loads(body)["pairs"][0]["report"]["finish_reason"], "stop")
        status, mime, body = self.request("GET", "/api/report.html", token=False)
        self.assertEqual(status, 200)
        self.assertIn("text/html", mime)
        self.assertIn(b"&lt;script&gt;alert(&#x27;escaped&#x27;)&lt;/script&gt;", body)
        self.assertNotIn(b"<script>alert('escaped')</script>", body)

    def test_upload_rejects_invalid_base64(self):
        payload = {"baseline": [{"name": "base.png", "data": "not base64"}],
                   "candidate": [{"name": "candidate.png", "data": base64.b64encode(PNG).decode()}]}
        status, _, body = self.request("POST", "/api/upload", payload)
        self.assertEqual(status, 400)
        self.assertIn("base64", json.loads(body)["error"].lower())


if __name__ == "__main__":
    unittest.main()
