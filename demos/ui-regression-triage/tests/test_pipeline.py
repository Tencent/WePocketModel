from __future__ import annotations

import base64
import http.client
import json
import shutil
import sys
import threading
import unittest
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image, ImageDraw

DEMO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEMO))

from engine import InputError, RegressionEngine, _files  # noqa: E402
from report import markdown_report, write_html  # noqa: E402
from server import make_server  # noqa: E402
from wepm_backend import ImagePreflightError, MockBackend, ResidentWePMBackend, preflight_images  # noqa: E402


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = DEMO / "tests" / ".pipeline-tmp"
        if cls.tmp.exists():
            shutil.rmtree(cls.tmp)
        cls.tmp.mkdir(parents=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.root = self.tmp / self._testMethodName
        self.root.mkdir()

    @staticmethod
    def image(path: Path, variant: int = 0):
        image = Image.new("RGB", (96, 72), (245, 247, 244))
        draw = ImageDraw.Draw(image)
        draw.rectangle((8, 8, 88, 20), fill=(25, 65, 54))
        draw.rectangle((8, 29, 48, 61), fill=(205, 222, 213))
        draw.rectangle((55, 29, 88, 42), fill=(224, 170, 76) if variant else (108, 163, 131))
        draw.line((10, 67, 85, 67), fill=(25, 65, 54), width=2)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)

    def test_input_preflight_bad_and_empty(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(InputError):
            _files(empty)
        bad = self.root / "bad"
        bad.mkdir()
        (bad / "broken.png").write_bytes(b"not-an-image")
        with self.assertRaises((InputError, ImagePreflightError)):
            _files(bad)

    def test_flat_screens_pair_only_when_pixels_match(self):
        baseline, candidate = self.root / "baseline", self.root / "candidate"
        baseline.mkdir()
        candidate.mkdir()
        Image.new("RGB", (96, 72), "white").save(baseline / "blank.png")
        Image.new("RGB", (96, 72), "black").save(candidate / "blank.png")
        Image.new("RGB", (96, 72), "white").save(candidate / "renamed.png")

        for backend, method in [(None, "visual_fallback"), (MockBackend(noul=.05), "mrl_cosine_256_1024")]:
            with self.subTest(method=method):
                engine = RegressionEngine(backend=backend)
                self.addCleanup(engine.close)
                result = engine.run(baseline, candidate, generate=False)
                self.assertEqual(result["summary"]["total"], 1)
                self.assertEqual(result["unmatched_baseline"], [])
                self.assertEqual([item["name"] for item in result["unmatched_candidate"]], ["blank.png"])
                self.assertEqual(result["pairs"][0]["match"]["method"], method)
                self.assertEqual(result["pairs"][0]["match"]["candidate_name"], "renamed.png")
                self.assertEqual(result["pairs"][0]["pixel_diff"], 0.0)

    def test_shuffled_mrl_matching_and_unmatched_pages(self):
        baseline, candidate = self.root / "baseline", self.root / "candidate"
        for index in range(3):
            self.image(baseline / f"base_{index}.png", index)
        self.image(candidate / "z-last.png", 2)
        self.image(candidate / "a-first.png", 0)
        self.image(candidate / "m-middle.png", 1)
        self.image(candidate / "new-page.png", 0)
        result = RegressionEngine(backend=MockBackend(noul=.05)).run(baseline, candidate, generate=False)
        self.assertEqual(result["summary"]["total"], 3)
        self.assertEqual(len(result["unmatched_candidate"]), 1)
        self.assertEqual(len(result["unmatched_baseline"]), 0)
        for pair in result["pairs"]:
            self.assertEqual(pair["match"]["method"], "mrl_cosine_256_1024")
            self.assertIn("similarity_256", pair["match"])
            self.assertIn("similarity_1024", pair["match"])

    def test_region_pixel_and_true_noul_early_exit(self):
        baseline, candidate = self.root / "baseline", self.root / "candidate"
        self.image(baseline / "same.png", 0)
        self.image(candidate / "same-renamed.png", 1)
        backend = MockBackend(noul=.2)
        result = RegressionEngine(backend=backend).run(baseline, candidate, gate_threshold=.5, generate=True)
        pair = result["pairs"][0]
        self.assertGreater(pair["pixel_diff"], 0)
        self.assertEqual(len(pair["regions"]), 9)
        self.assertTrue(pair["early_exit"])
        self.assertEqual(pair["timings"]["generate_s"], 0.0)
        self.assertNotIn("choice", backend.calls)
        self.assertNotIn("score", backend.calls)
        self.assertNotIn("generate", backend.calls)

    def test_choice_score_and_on_demand_generate(self):
        baseline, candidate = self.root / "baseline", self.root / "candidate"
        self.image(baseline / "same.png", 0)
        self.image(candidate / "same-renamed.png", 1)
        backend = MockBackend(noul=.9, category="contrast_or_readability", severity="P1")
        engine = RegressionEngine(backend=backend)
        result = engine.run(baseline, candidate, generate=False)
        pair = result["pairs"][0]
        self.assertFalse(pair["early_exit"])
        self.assertEqual(pair["category"], "contrast_or_readability")
        self.assertEqual(pair["severity"], "P1")
        self.assertIsNone(pair["report"])
        engine.generate_report(pair["id"])
        self.assertTrue(pair["report"]["text"])
        self.assertIn("generate", backend.calls)
        image_items = [item for item in backend.last_generate_content if item.get("type") == "image"]
        self.assertEqual(len(image_items), 2)

    def test_diff_roi_bbox_local_and_global_focus(self):
        from engine import _diff_roi_bbox

        base = Image.new("RGB", (960, 640), (240, 240, 240))
        local_cand = base.copy()
        for y in range(480, 560):
            for x in range(600, 820):
                local_cand.putpixel((x, y), (20, 120, 90))
        lx0, ly0, lx1, ly1 = _diff_roi_bbox(base, local_cand)
        self.assertLess(lx1 - lx0, 960)
        self.assertLess(ly1 - ly0, 640)
        self.assertLessEqual(lx0, 600)
        self.assertGreaterEqual(lx1, 820)

        global_cand = Image.new("RGB", (960, 640), (180, 180, 180))
        gx0, gy0, gx1, gy1 = _diff_roi_bbox(base, global_cand)
        self.assertLessEqual(gx1 - gx0, 520)
        self.assertLessEqual(gy1 - gy0, 340)

    def multi_region_images(self):
        baseline, candidate = self.root / "baseline", self.root / "candidate"
        baseline.mkdir(); candidate.mkdir()
        left = Image.new("RGB", (960, 640), (240, 240, 240))
        draw = ImageDraw.Draw(left)
        draw.rectangle((100, 170, 860, 470), fill=(150, 180, 170))
        right = left.copy()
        draw = ImageDraw.Draw(right)
        draw.rectangle((90, 24, 290, 52), fill=(20, 80, 60))
        draw.rectangle((600, 570, 920, 620), fill=(20, 80, 60))
        left.save(baseline / "base.png"); right.save(candidate / "changed.png")
        return baseline, candidate, left, right

    def test_two_separate_rois_and_single_roi_ablation(self):
        from engine import _diff_roi_boxes
        baseline, candidate, left, right = self.multi_region_images()
        boxes = _diff_roi_boxes(left, right)
        self.assertEqual(len(boxes), 2)
        top, bottom = sorted(boxes, key=lambda box: box[1])
        self.assertLess(top[3], bottom[1])
        for box, defect in ((top, (90, 24, 291, 53)), (bottom, (600, 570, 921, 621))):
            self.assertLessEqual(box[0], defect[0]); self.assertLessEqual(box[1], defect[1])
            self.assertGreaterEqual(box[2], defect[2]); self.assertGreaterEqual(box[3], defect[3])
        self.assertEqual(_diff_roi_boxes(left, right, max_regions=1), [boxes[0]])
        engine = RegressionEngine(backend=MockBackend(noul=.9))
        self.addCleanup(engine.close)
        pair = engine.run(baseline, candidate, single_roi=True)["pairs"][0]
        self.assertEqual(len(pair["roi_boxes"]), 1)
        self.assertEqual(pair["roi_bbox"], pair["roi_boxes"][0]["bbox"])
        self.assertEqual(engine.backend.calls.count("noul"), 1)
        self.assertEqual(engine.backend.calls.count("choice"), 1)
        self.assertEqual(engine.backend.calls.count("score"), 1)
        self.assertEqual(engine.backend.calls.count("generate"), 1)

    def test_multi_roi_gates_aggregation_and_all_flagged_generate_inputs(self):
        baseline, candidate, _, _ = self.multi_region_images()

        class RegionBackend(MockBackend):
            def __init__(self, gates, severities):
                super().__init__()
                self.gates, self.severities = gates, severities
                self.decisions = []

            def decide(self, request, images=()):
                kind = request["questions"]["q"]["type"]
                index = int(Path(images[0]).stem.rsplit("_", 2)[1])
                self.noul = self.gates[index]
                self.severity = self.severities[index]
                self.category = ("layout_overlap_or_clipping", "wrong_state_or_copy")[index]
                self.decisions.append((kind, index, tuple(images)))
                return super().decide(request, images)

        for gates, severities, expected_indices, expected_primary in (
            ((.05, .9), ("P0", "P1"), [1], 1),
            ((.95, .8), ("P1", "P0"), [0, 1], 1),
            ((.8, .95), ("P1", "P1"), [0, 1], 1),
            ((.05, .1), ("P0", "P1"), [], None),
        ):
            with self.subTest(gates=gates, severities=severities):
                backend = RegionBackend(gates, severities)
                engine = RegressionEngine(backend=backend)
                self.addCleanup(engine.close)
                pair = engine.run(baseline, candidate, gate_threshold=.15)["pairs"][0]
                self.assertEqual(pair["noul"], max(gates))
                self.assertEqual(pair["early_exit"], not expected_indices)
                self.assertEqual(backend.calls.count("noul"), 2)
                for kind in ("choice", "score"):
                    self.assertEqual([index for call, index, _ in backend.decisions if call == kind], expected_indices)
                if not expected_indices:
                    self.assertNotIn("generate", backend.calls)
                    self.assertEqual(pair["timings"]["generate_s"], 0.0)
                    continue
                primary = pair["roi_boxes"][expected_primary]
                self.assertEqual((pair["category"], pair["severity"]), (primary["category"], primary["severity"]))
                self.assertEqual(pair["release"], "BLOCK")
                actual = [item["path"] for item in backend.last_generate_content if item["type"] == "image"]
                expected = [region[key] for region in pair["roi_boxes"] if region["flagged"] for key in ("before_crop", "after_crop")]
                self.assertEqual(actual, expected)
                self.assertEqual(len(actual), 2 * len(expected_indices))
                self.assertEqual(backend.calls.count("generate"), 1)
                for region in pair["roi_boxes"]:
                    with Image.open(region["before_crop"]) as crop:
                        self.assertEqual(crop.size, (region["width"], region["height"]))

    def test_all_seven_samples_pass_cli_preflight(self):
        import contextlib
        import io
        from app import main, parser
        manifest = json.loads((DEMO / "sample_screens" / "manifest.json").read_text())
        self.assertEqual(len(manifest["cases"]), 7)
        self.assertTrue(parser().parse_args(["--single-roi"]).single_roi)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["--baseline", str(DEMO / "sample_screens" / "baseline"),
                         "--candidate", str(DEMO / "sample_screens" / "candidate"), "--check-inputs"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue()), {"ok": True, "baseline": 7, "candidate": 7})
        from engine import _diff_roi_boxes
        case = next(case for case in manifest["cases"] if case.get("multi_region"))
        with Image.open(DEMO / "sample_screens" / case["baseline"]) as before, Image.open(DEMO / "sample_screens" / case["candidate"]) as after:
            self.assertEqual(len(_diff_roi_boxes(before.convert("RGB"), after.convert("RGB"))), 2)

    def test_backend_routes_are_lazy_and_named(self):
        model = self.root / "model"
        model.mkdir()
        for name in ("mlx", "transformers", "gguf"):
            backend = ResidentWePMBackend(model, backend=name)
            self.assertEqual(backend.backend, name)
            self.assertIsNone(backend._runtime)
            backend.close()

    def test_http_stream_upload_and_report_exports(self):
        baseline, candidate = self.root / "baseline", self.root / "candidate"
        self.image(baseline / "base.png", 0)
        self.image(candidate / "candidate.png", 1)
        engine = RegressionEngine(backend=MockBackend(noul=.05))
        server = make_server(engine, host="127.0.0.1", port=0, asset_root=self.root, output_dir=self.root / "out")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address[:2]
            connection = http.client.HTTPConnection(host, port, timeout=3)
            connection.request("GET", "/api/health")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            health = json.loads(response.read())
            self.assertTrue(health["can_run"])
            token = server.triage_state.csrf
            encoded_base = base64.b64encode((baseline / "base.png").read_bytes()).decode()
            encoded_cand = base64.b64encode((candidate / "candidate.png").read_bytes()).decode()
            upload_body = json.dumps({"baseline": [{"name": "base.png", "data": encoded_base}], "candidate": [{"name": "candidate.png", "data": encoded_cand}]})
            connection.request("POST", "/api/upload", upload_body, {"Content-Type": "application/json", "X-Workbench-Token": token})
            upload_resp = connection.getresponse()
            self.assertEqual(upload_resp.status, 201)
            upload_id = json.loads(upload_resp.read())["upload_id"]
            body = json.dumps({"upload_id": upload_id, "generate": False})
            connection.request("POST", "/api/run", body=body, headers={"Content-Type": "application/json", "X-Workbench-Token": token})
            self.assertEqual(connection.getresponse().status, 202)
            # The event stream must emit its ready record without requiring a browser.
            stream = http.client.HTTPConnection(host, port, timeout=3)
            stream.request("GET", "/api/events")
            event_response = stream.getresponse()
            self.assertEqual(event_response.status, 200)
            self.assertIn(b"event: ready", event_response.read(128))
            stream.close()
            for _ in range(40):
                connection.request("GET", "/api/health")
                status = json.loads(connection.getresponse().read())
                if not status["busy"]:
                    break
                import time; time.sleep(.02)
            connection.request("GET", "/api/report.md")
            self.assertEqual(connection.getresponse().status, 200)
            connection.request("GET", "/api/report.html")
            html = connection.getresponse()
            self.assertEqual(html.status, 200)
            self.assertIn(b"UI regression triage", html.read())
            connection.close()
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=2); engine.close()

    def test_report_markdown_and_html_are_offline(self):
        baseline, candidate = self.root / "baseline", self.root / "candidate"
        self.image(baseline / "base.png", 0); self.image(candidate / "candidate.png", 1)
        result = RegressionEngine(backend=MockBackend(noul=.05)).run(baseline, candidate, generate=False)
        markdown = markdown_report(result)
        self.assertIn("UI regression triage", markdown)
        destination = self.root / "report.html"
        write_html(result, destination, asset_root=self.root)
        self.assertIn("data:image/png;base64", destination.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
