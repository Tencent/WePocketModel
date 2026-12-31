"""Check MLX feature reuse without requiring MLX or a checkpoint."""

import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from threading import Barrier

import numpy as np

DEMO_DIR = Path(__file__).resolve().parents[1]
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from wepm_backend import (
    ResidentWePMBackend,
    _page_runtime,
    _SingleThreadWorker,
    reuse_page_features,
)


class CountingRuntime:
    def __init__(self):
        self.encodes = 0

    def _vision_features(self, pixels, grid):
        self.encodes += 1
        return self.encodes

    def embed(self, pixels, grid):
        return self._vision_features(pixels, grid)


class PageFeatureTests(unittest.TestCase):
    def setUp(self):
        self.runtime = _page_runtime(CountingRuntime)()
        self.pixels = np.arange(8, dtype=np.uint16).reshape(4, 2)
        self.grid = np.array([1, 2, 2])

    def test_only_equal_visual_inputs_hit(self):
        encode = self.runtime._vision_features
        with reuse_page_features():
            first = encode(self.pixels, self.grid)
            self.assertEqual(encode(self.pixels.copy(), self.grid.copy()), first)
            self.assertNotEqual(encode(self.pixels, np.array([1, 1, 4])), first)
            self.assertNotEqual(encode(self.pixels.view(np.int16), self.grid), first)
            self.assertNotEqual(encode(self.pixels.reshape(2, 4), self.grid), first)
            self.pixels[0, 0] += 1
            self.assertNotEqual(encode(self.pixels, self.grid), first)
            # Even with a larger shortlist, keep only four feature tensors.
            self.pixels[0, 0] -= 1
            self.assertNotEqual(encode(self.pixels, self.grid), first)

    def test_cleanup_after_nested_and_failed_requests(self):
        def encode():
            return self.runtime._vision_features(self.pixels, self.grid)

        with self.assertRaisesRegex(RuntimeError, "cancelled"), reuse_page_features():
            first = encode()
            with reuse_page_features():
                self.assertNotEqual(encode(), first)
            self.assertEqual(encode(), first)
            raise RuntimeError("cancelled")
        self.assertNotEqual(encode(), encode())
        with reuse_page_features():
            self.assertNotEqual(encode(), first)

    def test_copied_context_cannot_repopulate_a_finished_request(self):
        with reuse_page_features():
            context = copy_context()
        encode = self.runtime._vision_features
        args = (self.pixels, self.grid)
        self.assertNotEqual(context.run(encode, *args), context.run(encode, *args))

    def test_interleaved_requests_on_one_worker(self):
        backend = ResidentWePMBackend.__new__(ResidentWePMBackend)
        backend._mlx_worker = _SingleThreadWorker()
        backend._runtime = self.runtime
        barrier = Barrier(2, timeout=5)

        @reuse_page_features()
        def request():
            encode = self.runtime._vision_features
            args = (self.pixels, self.grid)
            first = backend._call(encode, *args)
            barrier.wait()
            self.assertEqual(backend._call(encode, *args), first)
            self.assertNotEqual(backend._call(self.runtime.embed, *args), first)
            return first

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [pool.submit(request) for _ in range(2)]
            self.assertNotEqual(*[f.result() for f in results])
        self.assertEqual(self.runtime.encodes, 4)

    def test_unknown_runtime_and_unsupported_buffers_use_original_path(self):
        class OtherRuntime:
            def _vision_features(self, pixels, grid, prompt):
                return prompt

        class KeywordRuntime:
            def _vision_features(self, *, pixels, grid):
                return pixels

        class OptionalRuntime:
            def _vision_features(self, pixels, grid=None):
                return pixels

        for runtime in (OtherRuntime, KeywordRuntime, OptionalRuntime):
            self.assertIs(_page_runtime(runtime), runtime)
        with reuse_page_features():
            encode = self.runtime._vision_features
            self.assertNotEqual(encode(None, self.grid), encode(None, self.grid))
