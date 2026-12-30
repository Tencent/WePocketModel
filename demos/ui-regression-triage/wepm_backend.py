"""Lazy adapters for the official local WePM runtimes; no weights are bundled."""
from __future__ import annotations

import concurrent.futures
import importlib
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable

RASTER_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_DECISION_IMAGES = 8
INFERENCE_DIR = Path(__file__).resolve().parents[2] / "inference"


class BackendError(RuntimeError):
    """A model adapter error."""


class ImagePreflightError(BackendError, ValueError):
    """A screenshot failed validation before model loading."""


def _magic(data: bytes) -> bool:
    return bool(data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM"))
                or (len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"))


def preflight_images(paths: Iterable[str | Path], *, max_images: int = MAX_DECISION_IMAGES,
                     on_decoded: Callable[[Path, Any], None] | None = None) -> list[Path]:
    """Validate each raster and lend its decoded pixels to an optional callback."""
    from PIL import Image

    values = list(paths)
    if len(values) > max_images:
        raise ImagePreflightError(f"at most {max_images} images are supported")
    checked = []
    for raw in values:
        path = Path(raw).expanduser()
        if not path.is_file() or path.suffix.lower() not in RASTER_SUFFIXES:
            raise ImagePreflightError(f"not a supported screenshot: {path.name}")
        decoded = None
        try:
            resolved = path.resolve(strict=True)
            if not 0 < resolved.stat().st_size <= MAX_IMAGE_BYTES:
                raise ImagePreflightError(f"screenshot must be 1–{MAX_IMAGE_BYTES} bytes: {path.name}")
            with resolved.open("rb") as stream:
                if not _magic(stream.read(12)):
                    raise ImagePreflightError(f"invalid raster screenshot: {path.name}")
            with Image.open(resolved) as image:
                if image.width < 3 or image.height < 3 or image.width * image.height > MAX_IMAGE_PIXELS:
                    raise ImagePreflightError(f"screenshot dimensions must be at least 3x3 and at most {MAX_IMAGE_PIXELS} pixels: {path.name}")
                image.verify()
            decoded = Image.open(resolved)
            decoded.load()
        except ImagePreflightError:
            raise
        except Exception as exc:
            raise ImagePreflightError(f"unable to decode screenshot: {path.name}") from exc
        else:
            # A failure in downstream feature extraction is not a decode error.
            if on_decoded is not None:
                on_decoded(resolved, decoded)
        finally:
            if decoded is not None:
                decoded.close()
        checked.append(resolved)
    return checked


def _checked_content(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list) or not content:
        raise ValueError("content must be a nonempty list of text/image items")
    paths = []
    normalized = []
    for item in content:
        if not isinstance(item, dict):
            raise ValueError("content items must be text or local images")
        if item.get("type") == "image" and isinstance(item.get("path"), (str, Path)):
            paths.append(item["path"])
            normalized.append({"type": "image", "path": str(Path(item["path"]).expanduser().resolve())})
        elif item.get("type") == "text" and isinstance(item.get("text"), str) and item["text"].strip():
            normalized.append({"type": "text", "text": item["text"]})
        else:
            raise ValueError("content items require text or a local image path")
    preflight_images(paths)
    return normalized


class _SingleThreadWorker:
    """Keep construction, inference and disposal on the same Metal thread."""
    def __init__(self) -> None:
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="wepm-model")
        self._closed = False
        self._lock = threading.Lock()

    def call(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            if self._closed:
                raise BackendError("model backend is closed")
            future = self._executor.submit(function, *args, **kwargs)
        return future.result()

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=True)


def _mlx_runtime_file(model_dir: Path) -> Path | None:
    return next((path for path in (model_dir / "runtime/wepm_mlx/runtime.py", model_dir / "wepm_mlx/runtime.py") if path.is_file()), None)


class ResidentWePMBackend:
    """One lazy resident runtime shared by E-slot, J-slot and generation."""
    def __init__(self, model: str | Path, *, backend: str = "auto", device: str = "cpu",
                 quantize_bits: int | None = None, gguf_variant: str = "q4",
                 gguf_library: str | None = None, trust_model_code: bool = False,
                 min_free_gib: float | None = None, threads: int = 8) -> None:
        self.model = Path(model).expanduser().resolve()
        self.backend = self._select_backend(backend)
        self.device = "apple-silicon" if self.backend == "mlx" else ("cpu" if self.backend == "gguf" else device)
        if quantize_bits not in (None, 4, 8):
            raise ValueError("MLX quantize_bits must be 4 or 8")
        self.quantize_bits = quantize_bits
        self.gguf_variant, self.gguf_library = gguf_variant, gguf_library
        self.trust_model_code, self.min_free_gib, self.threads = trust_model_code, min_free_gib, threads
        self._worker = _SingleThreadWorker()
        self._runtime: Any = None
        self._closed = False
        self.timings: dict[str, Any] = {"cold_load_s": 0.0, "hot_load_s": 0.0, "resident_reuses": 0}

    def _select_backend(self, backend: str) -> str:
        if backend in {"mlx", "transformers", "gguf"}:
            return backend
        if backend != "auto":
            raise ValueError(f"unsupported backend: {backend}")
        if (self.model / "bundle.json").is_file() or self.model.suffix.lower() == ".gguf":
            return "gguf"
        return "mlx" if _mlx_runtime_file(self.model) else "transformers"

    @property
    def runtime_info(self) -> dict[str, Any]:
        precision = (f"int{self.quantize_bits}" if self.quantize_bits else "bf16") if self.backend == "mlx" else (self.gguf_variant if self.backend == "gguf" else ("fp32" if self.device == "cpu" else "bf16"))
        model_label = self.model.name
        if self.model.parent.name == "snapshots" and self.model.parents[1].name.startswith("models--"):
            model_label = self.model.parents[1].name.removeprefix("models--").replace("--", "/")
        return {"backend": self.backend, "device": self.device, "precision": precision,
                "model_spec": model_label, "real_model": True, "loaded": self._runtime is not None, **self.timings}

    def _load(self) -> Any:
        if self._runtime is not None:
            self.timings["resident_reuses"] += 1
            return self._runtime
        if not self.model.is_dir():
            raise BackendError("model must be a complete local checkpoint directory (GGUF requires bundle.json, not a bare .gguf file)")
        started = time.perf_counter()
        if self.backend == "mlx":
            runtime_file = _mlx_runtime_file(self.model)
            if runtime_file is None:
                raise BackendError("MLX checkpoint must contain runtime/wepm_mlx/runtime.py")
            runtime_root = str(runtime_file.parents[1])
            if runtime_root not in sys.path:
                sys.path.insert(0, runtime_root)
            # Import as a package so the checkpoint's relative imports work.
            module = importlib.import_module("wepm_mlx.runtime")
            mx = importlib.import_module("mlx.core")
            kwargs: dict[str, Any] = {"dtype": mx.bfloat16}
            if self.quantize_bits is not None:
                kwargs["quantize_bits"] = self.quantize_bits
            self._runtime = module.WePMRuntime(str(self.model), **kwargs)
        else:
            if str(INFERENCE_DIR) not in sys.path:
                sys.path.insert(0, str(INFERENCE_DIR))
            if self.backend == "gguf":
                module = importlib.import_module("gguf_runtime")
                self._runtime = module.UniModelGGUF(str(self.model), variant=self.gguf_variant, library=self.gguf_library,
                                                   context_size=4096, threads=self.threads, trust_model_code=self.trust_model_code)
            else:
                module = importlib.import_module("runtime")
                self._runtime = module.UniModelTransformers(str(self.model), device=self.device,
                                                          min_free_gib=self.min_free_gib, trust_model_code=self.trust_model_code)
        self.timings["cold_load_s"] = time.perf_counter() - started
        return self._runtime

    def _invoke(self, name: str, *args: Any, **kwargs: Any) -> Any:
        def work() -> Any:
            runtime = self._load()
            started = time.perf_counter()
            result = getattr(runtime, name)(*args, **kwargs)
            elapsed = time.perf_counter() - started
            if self.backend == "mlx":
                try:
                    mx = importlib.import_module("mlx.core")
                    if hasattr(mx, "clear_cache"):
                        mx.clear_cache()
                except Exception:
                    pass
            self.timings[f"{name}_s"] = elapsed
            self.timings[f"{name}_total_s"] = self.timings.get(f"{name}_total_s", 0.0) + elapsed
            self.timings[f"{name}_calls"] = self.timings.get(f"{name}_calls", 0) + 1
            return result
        return self._worker.call(work)

    def embed(self, content: Any, *, dims: Iterable[int] = (256, 1024)) -> Any:
        return self._invoke("embed", _checked_content(content), dims=list(dims))

    def decide(self, request: dict[str, Any], images: Iterable[str | Path] = ()) -> Any:
        checked = preflight_images(images)
        return self._invoke("decide", request, images=[str(path) for path in checked])

    def generate(self, content: Any, max_new_tokens: int = 256) -> Any:
        return self._invoke("generate", _checked_content(content), max_new_tokens=max_new_tokens)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        def dispose() -> None:
            try:
                if self._runtime is not None and hasattr(self._runtime, "close"):
                    self._runtime.close()
            finally:
                self._runtime = None
        try:
            self._worker.call(dispose)
        finally:
            self._worker.close()


WePMBackend = ResidentWePMBackend


def create_backend(model: str | Path | None, **kwargs: Any) -> ResidentWePMBackend | None:
    return None if not model else ResidentWePMBackend(model, **kwargs)


class MockBackend:
    """Offline contract fixture. Never use its output as a model benchmark."""
    def __init__(self, *, noul: float = .8, category: str = "benign_dynamic_change", severity: str = "P1", report: str = "Local mock report") -> None:
        self.noul, self.category, self.severity, self.report = float(noul), category, severity, report
        self.calls: list[str] = []
        self.runtime_info = {"backend": "mock", "device": "cpu", "precision": "fp32", "model_spec": "offline-mock", "real_model": False}

    def embed(self, content: Any, *, dims: Iterable[int] = (256, 1024)) -> dict[str, Any]:
        from PIL import Image
        self.calls.append("embed")
        with Image.open(next(item["path"] for item in content if item["type"] == "image")) as image:
            pixels = list(image.convert("L").resize((16, 16)).tobytes())
        mean = sum(pixels) / len(pixels)
        raw = [value - mean for value in pixels]
        norm = math.sqrt(sum(value * value for value in raw)) or 1.
        base = [value / norm for value in raw]
        values = {str(dim): [base[i % 256] / math.sqrt(dim / 256) for i in range(dim)] for dim in dims}
        return {"embeddings": values, "seconds": 0.0, "input": {"slot_role": "E"}}

    def decide(self, request: dict[str, Any], images: Iterable[str | Path] = ()) -> dict[str, Any]:
        q = request["questions"]["q"]
        kind = q["type"]
        self.calls.append(kind)
        if kind == "noul":
            return {"answers": {"q": {"noul": self.noul}}, "seconds": 0.0, "candidate_count": 2}
        criteria = q["criteria"]
        if kind == "choice":
            keys = list(criteria)
            winner = self.category if self.category in keys else keys[-1]
        else:
            keys = [str(i) for i in range(len(criteria))]
            winner_idx = next(
                (i for i, item in enumerate(criteria) if item == self.severity or str(item).startswith((f"{self.severity}:", f"{self.severity} "))),
                len(criteria) - 1,
            )
            winner = str(winner_idx)
        probs = {key: (.8 if key == winner else .2 / (len(keys) - 1)) for key in keys}
        return {"answers": {"q": {"probabilities": probs}}, "seconds": 0.0, "candidate_count": len(keys)}

    def generate(self, content: Any, max_new_tokens: int = 256) -> dict[str, Any]:
        self.calls.append("generate")
        self.last_generate_content = content
        return {"text": self.report, "seconds": 0.0, "finish_reason": "mock"}

    def close(self) -> None:
        pass
