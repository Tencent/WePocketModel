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
            ns = runpy.run_path(str(root / "search.py"))
            self.ask = ns["ask_about_results"]
            self.detect_intent = ns["detect_intent"]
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

    def test_image_label_selects_only_referenced_photo(self):
        Path(self.results[0]["path"]).unlink()
        answer = self.ask("图片 2 里有什么？", self.results)
        self.assertEqual(answer["images"], [dict(self.results[1], label="图片 2")])
        self.assertEqual(len(self.model.generate.call_args.args[0]), 2)
        self.assertEqual(self.model.generate.call_args.args[0][0]["path"], self.results[1]["path"])

    def test_image_label_precedes_the_image_limit(self):
        self.model.generate.return_value = "图片 9"
        answer = self.ask("图片 9 里有什么？", self.results)
        self.assertEqual(answer["images"], [dict(self.results[8], label="图片 9")])
        self.assertEqual(len(self.model.generate.call_args.args[0]), 2)

    def test_missing_or_invalid_image_label_does_not_fall_back(self):
        Path(self.results[1]["path"]).unlink()
        for question in ("图片 2 里有什么？", "图片 11", "图片 0", "、".join(f"图片 {i}" for i in range(1, 10))):
            with self.subTest(question=question), self.assertRaises(RuntimeError):
                self.ask(question, self.results)
        self.model.generate.assert_not_called()

    def test_ordinary_photo_phrases_keep_default_images(self):
        self.model.generate.return_value = "这些图片"
        for question in ("这些图片一样吗？", "这张图片 2 个人是谁？"):
            with self.subTest(question=question):
                answer = self.ask(question, self.results)
                self.assertEqual([r["label"] for r in answer["images"]], [f"图片 {i}" for i in range(1, 9)])

    def test_followup_intent_routes_image_labels_without_blocking_search(self):
        for question in ("图片 2 里有什么？", "图片9是在哪拍的？", "第一张图片里有什么？"):
            with self.subTest(question=question):
                self.assertEqual(self.detect_intent(question, has_results=True), "chat")
        self.model.decide.assert_not_called()

        self.model.decide.return_value = {
            "answers": {"q": {"probabilities": {"search": 0.9, "chat": 0.1}}}
        }
        self.assertEqual(self.detect_intent("找图片 2", has_results=True), "search")
        self.assertEqual(self.detect_intent("图片 2 里有什么？", has_results=False), "search")
