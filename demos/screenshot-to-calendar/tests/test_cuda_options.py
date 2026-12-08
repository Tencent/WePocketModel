import contextlib
import io
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from app import load_extractor, parse_args


class CudaOptionsTests(unittest.TestCase):
    def test_explicit_cuda_threshold_and_invalid_values(self):
        with tempfile.TemporaryDirectory() as directory:
            args = parse_args(
                ["--model", directory, "--device", "cuda:0", "--min-free-gib", "4.5"]
            )
            self.assertEqual(args.min_free_gib, 4.5)
            for value in ["-1", "nan", "inf"]:
                with (
                    self.subTest(value=value),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    with self.assertRaises(SystemExit):
                        parse_args(
                            [
                                "--model",
                                directory,
                                "--device",
                                "cuda:0",
                                "--min-free-gib",
                                value,
                            ]
                        )

    def test_loader_forwards_threshold_and_preserves_default(self):
        calls = []

        class Model:
            def __init__(self, path, **kwargs):
                calls.append(kwargs)

            def generate(self, content, tokens):
                return dict(text="活动名称：测试", seconds=1, finish_reason="eos")

        torch = types.SimpleNamespace(
            set_num_threads=lambda n: None, set_num_interop_threads=lambda n: None
        )
        runtime = types.SimpleNamespace(UniModelTransformers=Model)
        with patch.dict(sys.modules, {"torch": torch, "runtime": runtime}):
            extract = load_extractor("model", "cuda:0", 8, min_free_gib=4.5)
            self.assertEqual(extract(b"image")["text"], "活动名称：测试")
            load_extractor("model", "cpu", 8)
        self.assertEqual(calls[0], {"device": "cuda:0", "min_free_gib": 4.5})
        self.assertEqual(calls[1], {"device": "cpu"})
