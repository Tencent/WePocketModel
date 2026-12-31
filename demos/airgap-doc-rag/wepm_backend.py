"""Single-resident adapter for WePocketModel Transformers and GGUF runtimes.

Unlike the per-request CLI in ``inference/infer.py``, this module loads one
WePM instance and keeps it resident in memory so ``embed()``, ``decide()``, and
``generate()`` share the exact same vision encoder and language backbone.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import queue
import sys
import threading
import time
from contextlib import contextmanager
from contextvars import Context, ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
INFERENCE_DIR = REPO_ROOT / "inference"


def _ensure_inference_on_path() -> None:
    path_str = str(INFERENCE_DIR)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


@dataclass
class _FeatureScope:
    cache: dict | None


_page_features: ContextVar[_FeatureScope | None] = ContextVar("page_features", default=None)


@contextmanager
def reuse_page_features():
    """Limit MLX feature reuse to the current ask, including nested or concurrent calls."""
    scope = _FeatureScope({})
    token = _page_features.set(scope)
    try:
        yield
    finally:
        _page_features.reset(token)
        # A copied context can outlive ask(). Invalidate its reference too.
        scope.cache = None


def _page_runtime(runtime: type) -> type:
    """Adapt the bundled MLX runtime without changing the shared checkpoint code."""
    method = getattr(runtime, "_vision_features", None)
    if not inspect.isfunction(method):
        return runtime
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return runtime
    if tuple(params) != ("self", "pixels", "grid") or any(
        p.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD or p.default is not inspect.Parameter.empty
        for p in params.values()
    ):
        return runtime

    class PageRuntime(runtime):
        def _vision_features(self, pixels, grid):
            scope = _page_features.get()
            features = scope.cache if scope is not None else None
            if features is None:
                return super()._vision_features(pixels, grid)

            # Only the vision tower is prompt-independent. MGVB must run for every request.
            try:
                digest = hashlib.sha256(memoryview(pixels)).digest()
                key = (
                    id(self), tuple(grid.shape), str(grid.dtype), grid.tobytes(),
                    tuple(pixels.shape), str(pixels.dtype), digest,
                )
            except (AttributeError, BufferError, TypeError, ValueError):
                return super()._vision_features(pixels, grid)
            if key not in features:
                if len(features) == 4:  # Bound retention to the default shortlist size.
                    features.pop(next(iter(features)))
                features[key] = super()._vision_features(pixels, grid)
            return features[key]

    return PageRuntime


class _SingleThreadWorker:
    """Serialize MLX Metal calls onto one dedicated worker thread."""

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any], list[Any], threading.Event]] = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="wepm-mlx-worker", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            fn, args, kwargs, box, ev = self._queue.get()
            try:
                box.append(("ok", fn(*args, **kwargs)))
            except Exception as exc:
                box.append(("err", exc))
            finally:
                ev.set()

    def run(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        ev = threading.Event()
        box: list[Any] = []
        self._queue.put((fn, args, kwargs, box, ev))
        ev.wait()
        status, payload = box[0]
        if status == "err":
            raise payload
        return payload


def _resolve_mlx_model_dir(
    model: str,
    *,
    revision: str | None = None,
    cache_dir: Path | None = None,
    local_files_only: bool = False,
) -> Path | None:
    """Return local MLX checkpoint path if it ships runtime/wepm_mlx/runtime.py."""
    candidate = Path(model).expanduser()
    if candidate.is_dir():
        resolved = candidate.resolve()
        if (resolved / "runtime" / "wepm_mlx" / "runtime.py").is_file():
            return resolved
        return None
    if model.rstrip("/").lower().endswith("-mlx"):
        from huggingface_hub import snapshot_download

        snap = Path(
            snapshot_download(
                repo_id=model,
                revision=revision,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
                local_files_only=local_files_only,
            )
        ).resolve()
        if (snap / "runtime" / "wepm_mlx" / "runtime.py").is_file():
            return snap
        raise ValueError(
            f"MLX checkpoint {model} is missing runtime/wepm_mlx/runtime.py; download the complete repository."
        )
    return None


def _normalize_content_paths(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in content:
        if item.get("type") == "image" and "path" in item:
            normalized.append({**item, "path": str(item["path"])})
        else:
            normalized.append(item)
    return normalized


@dataclass
class RuntimeInfo:
    model_spec: str
    model_dir: str
    backend: str
    device: str
    precision: str
    embedding_dim: int
    load_seconds: float


class ResidentWePMBackend:
    """Keeps one WePM model loaded for embedding, decision, and generation."""

    def __init__(
        self,
        model: str = "tencent/WePocketModel1.0-2B",
        *,
        device: str = "auto",
        embedding_dim: int | None = 1024,
        min_free_gib: float | None = None,
        threads: int = 8,
        gguf_variant: str = "q4",
        gguf_library: Path | None = None,
        context_size: int = 4096,
        mlx_quantize_bits: int | None = None,
        revision: str | None = None,
        cache_dir: Path | None = None,
        local_files_only: bool = False,
        trust_model_code: bool = False,
    ) -> None:
        load_start = time.monotonic()
        self._mlx_worker: _SingleThreadWorker | None = None
        mlx_dir = _resolve_mlx_model_dir(
            model,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

        if mlx_dir is not None:
            model_dir = mlx_dir
            self._mlx_worker = _SingleThreadWorker()

            def _load_mlx() -> Any:
                runtime_dir = str(mlx_dir / "runtime")
                if runtime_dir not in sys.path:
                    sys.path.insert(0, runtime_dir)
                import mlx.core as mx
                from wepm_mlx.runtime import WePMRuntime

                kwargs: dict[str, Any] = {"dtype": mx.bfloat16}
                if mlx_quantize_bits is not None:
                    kwargs["quantize_bits"] = int(mlx_quantize_bits)
                return _page_runtime(WePMRuntime)(str(mlx_dir), **kwargs)

            self._runtime = self._mlx_worker.run(_load_mlx)
            backend_name = "mlx"
            device_name = "apple-silicon"
            precision = f"int{mlx_quantize_bits}" if mlx_quantize_bits else "bf16"
            cfg = getattr(self._runtime, "config", {}) or {}
            task_cfg = getattr(self._runtime, "task", None)
            allowed_dims = list(
                cfg.get("unimodel_embedding_mrl_dims")
                or (getattr(task_cfg, "embedding_mrl_dims", None) or [1024])
            )
            full_dim = int(
                cfg.get("unimodel_embedding_dim")
                or (getattr(task_cfg, "embedding_dim", None) or max(allowed_dims))
            )
        else:
            _ensure_inference_on_path()
            import torch
            from model_source import resolve_model_path

            model_dir = resolve_model_path(
                model,
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
            is_gguf = (model_dir / "bundle.json").is_file()

            if is_gguf:
                from gguf_runtime import UniModelGGUF

                self._runtime = UniModelGGUF(
                    model_dir,
                    variant=gguf_variant,
                    library=gguf_library,
                    context_size=context_size,
                    threads=threads,
                    trust_model_code=trust_model_code,
                )
                backend_name = "gguf"
                device_name = "cpu"
                precision = gguf_variant
            else:
                from runtime import UniModelTransformers

                if device == "auto":
                    resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"
                else:
                    resolved_device = device

                self._runtime = UniModelTransformers(
                    model_dir,
                    device=resolved_device,
                    min_free_gib=None if resolved_device == "cpu" else min_free_gib,
                    trust_model_code=trust_model_code,
                )
                backend_name = "transformers"
                device_name = str(self._runtime.device)
                precision = str(self._runtime.dtype)

            allowed_dims = list(self._runtime.config["unimodel_embedding_mrl_dims"])
            full_dim = int(self._runtime.config["unimodel_embedding_dim"])

        if embedding_dim is None:
            chosen_dim = full_dim
        elif embedding_dim in allowed_dims:
            chosen_dim = int(embedding_dim)
        else:
            chosen_dim = full_dim

        self.embedding_dim = chosen_dim
        self.info = RuntimeInfo(
            model_spec=model,
            model_dir=str(model_dir),
            backend=backend_name,
            device=device_name,
            precision=precision,
            embedding_dim=chosen_dim,
            load_seconds=time.monotonic() - load_start,
        )

    def _call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if self._mlx_worker is not None:
            scope = _page_features.get()
            if scope is not None and scope.cache is not None and fn != self._runtime.embed:
                # Calls from different asks can interleave on this shared worker.
                ctx = Context()
                ctx.run(_page_features.set, scope)
                return self._mlx_worker.run(ctx.run, fn, *args, **kwargs)
            return self._mlx_worker.run(fn, *args, **kwargs)
        return fn(*args, **kwargs)

    def embed(self, content: list[dict[str, Any]]) -> dict[str, Any]:
        norm_content = _normalize_content_paths(content) if self._mlx_worker is not None else content
        result = self._call(self._runtime.embed, norm_content, dims=[self.embedding_dim])
        vec = result["embeddings"][str(self.embedding_dim)]
        return {
            "vector": vec,
            "seconds": float(result["seconds"]),
            "input": result["input"],
        }

    def decide(self, request: dict[str, Any], images: list[Path] | tuple[Path, ...] = ()) -> dict[str, Any]:
        img_list = [str(p) for p in images] if self._mlx_worker is not None else list(images)
        result = self._call(self._runtime.decide, request, img_list)
        return {
            "answers": result["answers"],
            "candidate_count": int(result["candidate_count"]),
            "seconds": float(result["seconds"]),
            "input": result["input"],
        }

    def generate(self, content: list[dict[str, Any]], max_new_tokens: int = 256) -> dict[str, Any]:
        norm_content = _normalize_content_paths(content) if self._mlx_worker is not None else content
        return self._call(self._runtime.generate, norm_content, max_new_tokens=max_new_tokens)

    def close(self) -> None:
        if hasattr(self, "_runtime") and self._runtime is not None:
            if hasattr(self._runtime, "close"):
                self._call(self._runtime.close)
            self._runtime = None


class MockWePMBackend:
    """Deterministic lightweight backend for offline unit tests (never for real benchmarks)."""

    def __init__(self, embedding_dim: int = 128) -> None:
        self.embedding_dim = embedding_dim
        self.info = RuntimeInfo(
            model_spec="mock-wepm-unit-test",
            model_dir="<mock>",
            backend="mock",
            device="cpu",
            precision="fp32",
            embedding_dim=embedding_dim,
            load_seconds=0.001,
        )

    def _hash_vec(self, seed_text: str) -> list[float]:
        digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
        vals = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(self.embedding_dim)]
        norm = math.sqrt(sum(v * v for v in vals)) or 1.0
        return [v / norm for v in vals]

    def embed(self, content: list[dict[str, Any]]) -> dict[str, Any]:
        parts = []
        img_count = 0
        for item in content:
            if item["type"] == "text":
                parts.append(item["text"])
            elif item["type"] == "image":
                img_count += 1
                parts.append(Path(item["path"]).name)
        return {
            "vector": self._hash_vec("|".join(parts)),
            "seconds": 0.002,
            "input": {
                "input_tokens": 64,
                "native_visual_tokens": [1024] * img_count,
                "compact_visual_tokens": [256] * img_count,
            },
        }

    def decide(self, request: dict[str, Any], images: list[Path] | tuple[Path, ...] = ()) -> dict[str, Any]:
        q = request["questions"]["q"]
        kind = q["type"]
        state = str(request.get("state", "")).lower()
        img_names = " ".join(Path(p).name.lower() for p in images)
        if kind == "noul":
            is_oos = "address" in state or "buyback" in state or "银行卡密码" in state or "天气" in state
            relevant = (not is_oos) and (
                ("revenue" in state and "01_" in img_names)
                or ("memory" in state and ("02_" in img_names or "05_" in img_names))
                or ("pipeline" in state and "03_" in img_names)
                or (("底价" in state or "价格" in state or "零售价" in state) and "zh_01" in img_names)
                or (("拓扑" in state or "10.88" in state) and "zh_02" in img_names)
            )
            answer = {"noul": 0.91 if relevant else 0.08}
            count = 2
        elif kind == "choice":
            ids = list(q["criteria"].keys())
            if "address" in state or "buyback" in state:
                picked = "abstain" if "abstain" in ids else ids[-1]
            elif len(images) >= 2 and "compare" in state:
                picked = "cross_page_compare" if "cross_page_compare" in ids else ids[0]
            else:
                picked = "single_page_qa" if "single_page_qa" in ids else ids[0]
            probs = {k: (0.86 if k == picked else round(0.14 / max(1, len(ids) - 1), 4)) for k in ids}
            total = sum(probs.values())
            probs = {k: v / total for k, v in probs.items()}
            answer = {"probabilities": probs}
            count = len(ids)
        else:
            count = len(q["criteria"])
            raw = [0.05, 0.10, 0.25, 0.60][:count]
            s = sum(raw)
            answer = {"probabilities": {str(i): v / s for i, v in enumerate(raw)}}
        return {
            "answers": {"q": answer},
            "candidate_count": count,
            "seconds": 0.003,
            "input": {
                "input_tokens": 128,
                "native_visual_tokens": [1024] * len(images),
                "compact_visual_tokens": [256] * len(images),
            },
        }

    def generate(self, content: list[dict[str, Any]], max_new_tokens: int = 256) -> dict[str, Any]:
        img_count = sum(1 for c in content if c["type"] == "image")
        return {
            "text": "[Mock output] Grounded answer based on verified page evidence.",
            "token_ids": [1, 2, 3],
            "finish_reason": "eos",
            "seconds": 0.005,
            "input": {
                "input_tokens": 180,
                "native_visual_tokens": [1024] * img_count,
                "compact_visual_tokens": [256] * img_count,
            },
        }

    def close(self) -> None:
        return None
