"""Offline checks for CLI report paths and workbench shutdown."""
from __future__ import annotations

import io
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app
import server


class WorkbenchLifecycleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.output = self.root / "output"
        before, after = self.screenshots("initial", ["initial.png"])
        self.argv = ["--baseline", str(before), "--candidate", str(after),
                     "--output", str(self.output), "--no-generate"]

    def screenshots(self, name, files):
        folders = self.root / name / "before", self.root / name / "after"
        for folder in folders:
            folder.mkdir(parents=True)
            for i, filename in enumerate(files):
                image = Image.new("RGB", (32, 32), "black")
                image.paste("white", (0, 0, 32, 16) if i else (0, 0, 16, 32))
                image.save(folder / filename)
        return folders

    def test_interrupt_drains_live_run_before_engine_cleanup(self):
        live = self.screenshots("live", ["a.png", "b.png"])
        first_pair = Event()
        state = None

        def make_server(engine, batch, **kwargs):
            nonlocal state
            state = server._State(engine, batch, self.root, self.output, [])
            # Use the real worker and server_close without opening a listener.
            httpd = server._Server(("127.0.0.1", 0), server.BaseHTTPRequestHandler, bind_and_activate=False)
            httpd.triage_state = state
            httpd.server_port = 0

            def progress(stage, detail):
                if stage == "decide" and detail["completed"] == 1:
                    first_pair.set()
                    with state.condition:
                        if not state.condition.wait_for(lambda: state.closed, timeout=5):
                            raise TimeoutError("shutdown did not start")

            def interrupt():
                job = state.start("run", lambda: engine.run(*live, generate=False, progress=progress))
                self.assertIsNotNone(job)
                self.assertTrue(first_pair.wait(timeout=5))
                raise KeyboardInterrupt

            httpd.serve_forever = interrupt
            return httpd

        with patch.object(app, "make_server", make_server), redirect_stdout(io.StringIO()):
            self.assertEqual(app.main(self.argv + ["--serve"]), 0)
        self.assertFalse(state.busy)
        self.assertIsNone(state.last_error)
        self.assertIsNone(state.engine._roi_root)
        crops = [self.root / region[key] for pair in state.batch["pairs"]
                 for region in pair["roi_boxes"] for key in ("before_crop", "after_crop")]
        self.assertEqual(len(set(crops)), 4)
        for crop in crops:
            self.assertEqual(crop.parent, self.output / "roi_crops")
            self.assertTrue(crop.is_file())
        self.assertFalse(state.status()["can_run"])
        self.assertIsNone(state.start("generate", lambda: {}))

    def test_failed_worker_start_does_not_block_shutdown(self):
        state = server._State(object(), None, self.root, self.output, [])
        with patch.object(Thread, "start", side_effect=RuntimeError("cannot start worker")):
            with self.assertRaisesRegex(RuntimeError, "cannot start worker"):
                state.start("run", lambda: {})
        self.assertFalse(state.busy)
        self.assertFalse(state.task_lock.locked())

    def test_rerun_retires_the_previous_temporary_crop_directory(self):
        engine = app.RegressionEngine()
        self.addCleanup(engine.close)
        folders = self.screenshots("repeat", ["a.png"])
        batch = engine.run(*folders, generate=False)
        state = server._State(engine, batch, self.root, self.output, [])
        old = engine._roi_root.resolve()
        self.assertIn(old, state.roi_roots)
        state.batch = engine.run(*folders, generate=False)
        state.register_roi_assets()
        self.assertFalse(old.exists())
        self.assertEqual(set(state.roi_roots), {self.output / "roi_crops", engine._roi_root.resolve()})

    def test_nested_report_paths_leave_output_ready_for_retry(self):
        conflicts = [
            ["--markdown", str(self.output / "result.json" / "report.md")],
            ["--json", str(self.output / "issue.md" / "nested" / "result.json")],
            ["--html", str(self.output)],
            ["--markdown", str(self.output / "roi_crops" / "after.png")],
        ]
        if (self.root / "INITIAL").is_dir():
            conflicts.extend([
                ["--markdown", str(self.output / "RESULT.JSON" / "report.md")],
                ["--markdown", str(self.output / "RESULT.JSON")],
                ["--html", str(self.output / "ROI_CROPS")],
            ])
        for options in conflicts:
            with self.subTest(options=options), redirect_stderr(io.StringIO()) as errors:
                with patch.object(app, "RegressionEngine") as engine:
                    self.assertEqual(app.main(self.argv + options), 2)
                    engine.assert_not_called()
                self.assertIn("output error", errors.getvalue())
                self.assertFalse(self.output.exists())
        with redirect_stdout(io.StringIO()):
            self.assertEqual(app.main(self.argv), 0)
        self.assertTrue((self.output / "result.json").is_file())
        self.assertTrue((self.output / "report.md").is_file())

    def test_existing_report_hard_links_cannot_overwrite_each_other(self):
        self.output.mkdir()
        original = self.output / "result.json"
        original.write_text("preserve")
        os.link(original, self.output / "report.md")
        with redirect_stderr(io.StringIO()), patch.object(app, "RegressionEngine") as engine:
            self.assertEqual(app.main(self.argv), 2)
        engine.assert_not_called()
        self.assertEqual(original.read_text(), "preserve")

    def test_symlink_loop_is_an_output_error_before_inference(self):
        loop = self.root / "loop"
        try:
            loop.symlink_to(loop)
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"cannot create a symlink: {exc}")
        for flag, path in (("--output", loop / "out"), ("--json", loop)):
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()) as errors:
                with patch.object(app, "RegressionEngine") as engine:
                    self.assertEqual(app.main(self.argv + [flag, str(path)]), 2)
                    engine.assert_not_called()
                self.assertIn("output error", errors.getvalue())
                self.assertFalse(self.output.exists())

    def test_invalid_inputs_do_not_create_output_or_report_directories(self):
        missing = self.root / "missing"
        broken = self.root / "broken"
        broken.mkdir()
        (broken / "bad.png").write_bytes(b"not an image")
        reports = self.root / "reports"
        argv = self.argv + ["--json", str(reports / "nested" / "result.json")]
        for flag, path in (("--baseline", missing), ("--candidate", missing), ("--candidate", broken)):
            with self.subTest(flag=flag, path=path), redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(app.main(argv + [flag, str(path)]), 2)
                self.assertIn("input error", errors.getvalue())
                self.assertFalse(self.output.exists())
                self.assertFalse(reports.exists())
        with redirect_stdout(io.StringIO()):
            self.assertEqual(app.main(argv), 0)
        self.assertTrue((reports / "nested" / "result.json").is_file())

    def test_missing_parent_cannot_hide_report_hard_links(self):
        original = self.root / "existing.json"
        original.write_text("preserve")
        alias = self.root / "other.md"
        os.link(original, alias)
        via_parent = self.root / "missing" / ".." / original.name
        with redirect_stderr(io.StringIO()), patch.object(app, "RegressionEngine") as engine:
            self.assertEqual(app.main(self.argv + ["--json", str(via_parent), "--markdown", str(alias)]), 2)
            engine.assert_not_called()
        self.assertEqual(original.read_text(), "preserve")
        self.assertFalse((self.root / "missing").exists())

    def test_reports_cannot_overwrite_matched_or_unmatched_screens(self):
        before = self.root / "initial" / "before" / "initial.png"
        extra = self.root / "initial" / "after" / "extra.png"
        Image.new("RGB", (32, 32), "black").save(extra)
        alias = self.root / "report.md"
        os.link(extra, alias)
        for flag, report, source in (("--json", before, before), ("--issue", alias, extra)):
            original = source.read_bytes()
            with self.subTest(flag=flag), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(app.main(self.argv + [flag, str(report)]), 2)
                self.assertIn("output error", errors.getvalue())
                self.assertEqual(source.read_bytes(), original)
                self.assertFalse((self.output / "result.json").exists())

    def test_dangling_report_link_needs_a_destination_directory(self):
        link = self.root / "link.md"
        dest = self.root / "other" / "result.md"
        try:
            link.symlink_to(dest)
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"cannot create a symlink: {exc}")
        argv = self.argv + ["--markdown", str(link)]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(app.main(argv), 2)
            self.assertIn("output error", errors.getvalue())
            self.assertFalse((self.output / "result.json").exists())
        # A second report creates the target directory before any reports are written.
        with redirect_stdout(io.StringIO()):
            self.assertEqual(app.main(argv + ["--json", str(dest.with_suffix(".json"))]), 0)
        self.assertTrue(dest.read_text())
