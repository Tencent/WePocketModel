"""WePM MLX 引擎封装：单线程 worker 常驻模型，规避 MLX 的线程绑定问题。"""

from __future__ import annotations

import queue
import sys
import threading
from pathlib import Path

import numpy as np

import config
from download import is_downloaded


class EngineError(RuntimeError):
    pass


class WePMEngine:
    def __init__(self):
        self._rt = None
        self.loaded = False
        self._queue: queue.Queue = queue.Queue()
        self._counter = 0
        self._results: dict = {}
        self._thread = threading.Thread(target=self._worker, name="wepm-worker", daemon=True)
        self._thread.start()

    # ---------------------------------------------------------- 线程模型
    def _worker(self):
        while True:
            fn, args, kwargs, cid, ev = self._queue.get()
            try:
                result = fn(*args, **kwargs)
                self._results[cid] = ("ok", result)
            except Exception as e:  # noqa: BLE001
                self._results[cid] = ("err", e)
            finally:
                ev.set()

    def _submit(self, fn, *args, **kwargs):
        cid = self._counter
        self._counter += 1
        ev = threading.Event()
        self._queue.put((fn, args, kwargs, cid, ev))
        ev.wait()
        status, payload = self._results.pop(cid, ("err", EngineError("worker 无响应")))
        if status == "err":
            raise payload
        return payload

    def require_model(self):
        if not is_downloaded():
            raise EngineError("模型尚未下载，请先在页面右上角下载模型（约 8.5GB）")

    # ---------------------------------------------------------- 实现
    def _load_impl(self):
        runtime_dir = config.current_runtime_dir()
        model_dir = config.current_model_dir()
        if str(runtime_dir) not in sys.path:
            sys.path.insert(0, str(runtime_dir))
        import mlx.core as mx
        from wepm_mlx.runtime import WePMRuntime

        kwargs = {}
        if config.QUANTIZE_BITS:
            kwargs["quantize_bits"] = config.QUANTIZE_BITS
        self._rt = WePMRuntime(str(model_dir), dtype=mx.bfloat16, **kwargs)

    def load(self):
        if self.loaded:
            return
        self.require_model()
        self._submit(self._load_impl)
        self.loaded = True

    def unload(self):
        if not self.loaded:
            return

        def _impl():
            try:
                self._rt.close()
            except Exception:
                pass
            self._rt = None

        self._submit(_impl)
        self.loaded = False

    def _embed_impl(self, content, dim):
        raw = self._rt.embed(content, dims=[dim])
        return self._extract(raw, dim)

    def embed(self, content, dim=None):
        dim = dim or config.DEFAULT_EMB_DIM
        return self._submit(self._embed_impl, content, dim)

    def embed_image(self, path: str | Path, dim=None):
        content = [
            {"type": "image", "path": str(path)},
            {"type": "text", "text": config.IMG_EMBED_PROMPT},
        ]
        return self.embed(content, dim)

    def embed_text(self, text: str, dim=None):
        return self.embed([{"type": "text", "text": text}], dim)

    def _generate_impl(self, content, max_new_tokens):
        raw = self._rt.generate(content, max_new_tokens=max_new_tokens)
        if isinstance(raw, dict):
            return raw.get("text") or ""
        return str(raw)

    def generate(self, content, max_new_tokens=64):
        return self._submit(self._generate_impl, content, max_new_tokens)

    def _decide_impl(self, request):
        return self._rt.decide(request)

    def decide(self, request):
        """结构化决策（choice/score/noul），返回官方 decide 响应结构。"""
        return self._submit(self._decide_impl, request)

    def generate_text(self, prompt: str, max_new_tokens=128):
        return self.generate([{"type": "text", "text": prompt}], max_new_tokens)

    def extract_keywords(self, query: str):
        prompt = config.KEYWORD_PROMPT_TEMPLATE.format(query=query.strip())
        try:
            return self.generate_text(prompt, max_new_tokens=64).strip()
        except Exception:
            return ""

    @staticmethod
    def _extract(raw, dim):
        """兼容多种返回结构，取出 dim 维向量。"""
        if isinstance(raw, dict):
            emb = raw.get("embeddings")
            if isinstance(emb, dict):
                for key in (str(dim), dim):
                    if key in emb:
                        arr = np.asarray(emb[key], dtype=np.float32).reshape(-1)
                        break
                else:
                    arr = np.asarray(next(iter(emb.values())), dtype=np.float32).reshape(-1)
            else:
                for key in ("embedding", "vector", "vectors"):
                    if key in raw:
                        arr = np.asarray(raw[key], dtype=np.float32).reshape(-1)
                        break
                else:
                    raise EngineError("无法解析模型返回的 embedding 结构")
        else:
            arr = np.asarray(raw, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            raise EngineError("模型返回了空 embedding")
        if arr.size != dim:
            raise EngineError(f"embedding 维度不符：期望 {dim}，实际 {arr.size}")
        return arr


_engine: WePMEngine | None = None


def get_engine() -> WePMEngine:
    global _engine
    if _engine is None:
        _engine = WePMEngine()
    return _engine
