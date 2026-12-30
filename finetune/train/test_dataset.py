"""Regression tests for the fine-tuning JSONL reader."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from finetune.train.dataset import load_jsonl


class DatasetTests(unittest.TestCase):
    def test_unicode_separators_in_text_stay_in_one_record(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            text = "第一行\u2028second\u2029third\u0085last"
            record = json.dumps({"content": text, "answer": "ok"}, ensure_ascii=False)
            path.write_bytes(f"{record}\r\n\r\n{record}".encode())

            rows = load_jsonl(path, "generation")

            self.assertEqual([row["content"][0]["text"] for row in rows], [text, text])

    def test_invalid_record_reports_physical_line_number(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            record = json.dumps(
                {"content": "a\u2028b", "answer": "ok"}, ensure_ascii=False
            )
            path.write_text(f"{record}\n\n{{}}\n", encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError, r"data\.jsonl:3: generation requires"
            ):
                load_jsonl(path, "generation")
