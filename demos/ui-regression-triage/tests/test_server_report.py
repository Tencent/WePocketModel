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

    def test_roi_images_persist_replay_export_and_reject_unregistered_paths(self):
        from PIL import Image
        from engine import RegressionEngine
        from wepm_backend import MockBackend
        from report import write_html

        baseline, candidate = self.root / "base", self.root / "cand"
        baseline.mkdir(); candidate.mkdir()
        from PIL import ImageDraw
        before = Image.new("RGB", (96, 72), "white")
        ImageDraw.Draw(before).rectangle((8, 8, 88, 24), fill="black")
        after = before.copy()
        ImageDraw.Draw(after).rectangle((60, 40, 80, 55), fill="gray")
        before.save(baseline / "one.png")
        after.save(candidate / "two.png")
        engine = RegressionEngine(backend=MockBackend(noul=.9))
        batch = engine.run(baseline, candidate, generate=False)
        engine.persist_roi_crops(self.root / "output", asset_root=self.root)
        region = batch["pairs"][0]["roi_boxes"][0]
        self.assertTrue(region["before_crop"].startswith("output/roi_crops/"))
        expected = (self.root / region["before_crop"]).read_bytes()
        snapshot = json.loads(json.dumps(batch))
        engine.close()
        # Reopening with no engine must use persisted crops after temporary inputs vanish.
        self.httpd.shutdown(); self.httpd.server_close(); self.thread.join(timeout=2)
        self.httpd = server.make_server(batch=snapshot, asset_root=self.root, output_dir=self.root / "output", port=0)
        self.thread = Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.host, self.port = self.httpd.server_address[:2]
        self.token = self.httpd.triage_state.csrf
        pair_id = batch["pairs"][0]["id"]
        url = f"/api/roi-image/{pair_id}/0/before"
        status, mime, body = self.request("GET", url)
        self.assertEqual((status, mime, body), (200, "image/png", expected))
        status, _, body = self.request("GET", "/api/result")
        self.assertEqual(json.loads(body)["pairs"][0]["roi_boxes"][0]["before_crop"], url)
        for invalid in (f"/api/roi-image/{pair_id}/-1/before", f"/api/roi-image/{pair_id}/2/before",
                        f"/api/roi-image/{pair_id}/1/before", "/api/roi-image/other-pair/0/before",
                        f"/api/roi-image/{pair_id}/0/baseline", f"/api/roi-image/{pair_id}/0/before?path=../secret",
                        "/api/roi-image/%2e%2e/0/before", "/api/roi-image/../0/before"):
            self.assertEqual(self.request("GET", invalid)[0], 404, invalid)
        status, _, body = self.request("GET", "/api/report.html")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(body.count(b"data:image/png;base64,"), 4)
        self.assertIn(b"Actual WePM Model Input Crops", body)
        self.assertIn(b"[0, 0, 96, 72]", body)
        self.assertNotIn(str(self.root).encode(), body)
        destination = self.root / "offline.html"
        write_html(snapshot, destination, asset_root=self.root)
        self.assertGreaterEqual(destination.read_text().count("data:image/png;base64,"), 4)
        # A crop substituted with an escaping symlink is refused on every access.
        target = self.root / region["before_crop"]
        self.assertEqual(target.resolve().parent, (self.root / "output/roi_crops").resolve())
        target.unlink()
        target.symlink_to(baseline / "one.png")
        self.assertEqual(self.request("GET", url)[0], 404)
        # Even a current-batch entry cannot register a file outside ROI storage.
        self.httpd.triage_state.batch["pairs"][0]["roi_boxes"][0]["before_crop"] = str(baseline / "one.png")
        self.httpd.triage_state.register_roi_assets()
        self.assertEqual(self.request("GET", url)[0], 404)
        self.assertEqual(self.request("POST", url, {})[0], 404)

    def test_html_explicit_crop_root_allows_external_output_only(self):
        from PIL import Image
        from report import write_html
        assets = self.root / "assets"
        crops = self.root / "external-output" / "roi_crops"
        assets.mkdir(); crops.mkdir(parents=True)
        image = assets / "screen.png"
        crop = crops / "crop.png"
        forbidden = self.root / "outside.png"
        for path in (image, crop, forbidden):
            Image.new("RGB", (64, 64), "white").save(path)
        import os
        batch = {"pairs": [{"id": "one", "baseline": str(image), "candidate": str(image),
                            "roi_boxes": [{"index": 0, "bbox": [0, 0, 64, 64],
                                           "before_crop": os.path.relpath(crop, assets),
                                           "after_crop": str(forbidden)}]}]}
        destination = self.root / "external-report.html"
        write_html(batch, destination, asset_root=assets, crop_root=crops)
        html = destination.read_text()
        self.assertEqual(html.count("data:image/png;base64,"), 3)
        self.assertIn("Recorded crop unavailable", html)
        self.assertNotIn(str(self.root), html)

    def test_api_single_roi_option_is_strict_and_forwarded(self):
        samples = self.root / "samples"
        for side in ("baseline", "candidate"):
            directory = samples / side
            directory.mkdir(parents=True)
            (directory / "image.png").write_bytes(PNG)
        original_run = self.engine.run
        received = []

        def run(*args, single_roi=False, **kwargs):
            received.append(single_roi)
            return original_run(*args, **kwargs)

        self.engine.run = run
        status, _, _ = self.request("POST", "/api/run", {"baseline_dir": "samples/baseline", "candidate_dir": "samples/candidate", "single_roi": "true"})
        self.assertEqual(status, 400)
        for option in (True, False):
            status, _, body = self.request("POST", "/api/run", {"baseline_dir": "samples/baseline", "candidate_dir": "samples/candidate", "single_roi": option})
            self.assertEqual(status, 202, body)
            self.wait_for_idle()
        self.assertEqual(received, [True, False])

    def test_upload_rejects_invalid_base64(self):
        payload = {"baseline": [{"name": "base.png", "data": "not base64"}],
                   "candidate": [{"name": "candidate.png", "data": base64.b64encode(PNG).decode()}]}
        status, _, body = self.request("POST", "/api/upload", payload)
        self.assertEqual(status, 400)
        self.assertIn("base64", json.loads(body)["error"].lower())


if __name__ == "__main__":
    unittest.main()
