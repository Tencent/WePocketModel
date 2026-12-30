"""Check automatic result counts without loading the model or search index."""

import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


class RequestedCountTest(unittest.TestCase):
    def setUp(self):
        modules = {name: Mock() for name in ("faiss", "config", "store", "engine", "numpy")}
        with patch.dict(sys.modules, modules):
            search = Path(__file__).resolve().parents[1] / "search.py"
            self.count = runpy.run_path(str(search))["parse_requested_top_k"]

    def test_explicit_rank_limit_of_one(self):
        for message in ("top1", "TOP 1 海边照片", "前1张", "前一张"):
            with self.subTest(message=message):
                self.assertEqual(self.count(message), 1)

    def test_ordinary_single_photo_request_keeps_default(self):
        self.assertIsNone(self.count("找一张海边的照片"))
        self.assertEqual(self.count("只找一张海边的照片"), 1)
        self.assertEqual(self.count("仅返回1张"), 1)
        self.assertEqual(self.count("找两张照片"), 2)
        self.assertEqual(self.count("top 10"), 10)
