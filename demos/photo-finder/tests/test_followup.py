"""Check photo references without loading a search index or a model."""

import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


class FollowupTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        engine = Mock()
        self.model = engine.get_engine.return_value
        self.model.generate.return_value = "图片 2"
        modules = {name: Mock() for name in ("faiss", "config", "store", "numpy")}
        modules["engine"] = engine
        with patch.dict(sys.modules, modules):
            self.ask = runpy.run_path(str(root / "search.py"))["ask_about_results"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.results = []
        for i in range(1, 11):
            path = Path(tmp.name) / f"{i}.jpg"
            path.touch()
            self.results.append({"name": path.name, "path": str(path)})

    def test_removed_photo_does_not_renumber_later_results(self):
        Path(self.results[0]["path"]).unlink()
        answer = self.ask("第二张里有什么？", self.results)
        self.assertEqual(answer["images"], [dict(self.results[1], label="图片 2")])
        self.assertEqual(self.model.generate.call_args.args[0][0]["path"], self.results[1]["path"])

    def test_explicit_selection_precedes_the_image_limit(self):
        self.model.generate.return_value = "图片 9"
        answer = self.ask("第9张里有什么？", self.results)
        self.assertEqual(answer["images"], [dict(self.results[8], label="图片 9")])
        self.assertEqual(len(self.model.generate.call_args.args[0]), 2)

    def test_missing_selection_does_not_send_unrelated_images(self):
        Path(self.results[1]["path"]).unlink()
        with self.assertRaises(RuntimeError):
            self.ask("第二张里有什么？", self.results)
        self.model.generate.assert_not_called()

    def test_invalid_or_excessive_selection_does_not_fall_back(self):
        for question in ("第11张", "第0张", "、".join(f"第{i}张" for i in range(1, 10))):
            with self.subTest(question=question), self.assertRaises(RuntimeError):
                self.ask(question, self.results)
        self.model.generate.assert_not_called()

    def test_default_keeps_eight_available_images_with_original_labels(self):
        Path(self.results[0]["path"]).unlink()
        self.model.generate.return_value = "这些图片"
        answer = self.ask("这些图有什么共同点？", self.results)
        self.assertEqual([r["label"] for r in answer["images"]], [f"图片 {i}" for i in range(2, 10)])
