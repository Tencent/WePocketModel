"""WePM backend protocol and Transformers / GGUF / Mock / MLX(reserved) adapters."""

from __future__ import annotations

import gc
import hashlib
import io
import re
import sys
import threading
import time
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from PIL import Image

from media import estimate_sharpness

INFERENCE_DIR = Path(__file__).resolve().parents[2] / "inference"
if str(INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(INFERENCE_DIR))


class JobCancelled(Exception):
    """Raised when an active curation or caption job is cancelled."""


class WePMBackend(Protocol):
    """Unified inference protocol shared by Transformers, GGUF, Mock, and MLX backends."""

    mode: Literal["wepm", "mock"]
    model_name: str
    device_label: str
    fingerprint: str

    def embed_image(
        self,
        image_bytes: bytes,
        dim: int = 1024,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, float]: ...

    def embed_text(
        self,
        text: str,
        dim: int = 1024,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, float]: ...

    def decide_choice(
        self,
        image_bytes: bytes,
        state: str,
        instructions: str,
        criteria: dict[str, str],
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[dict[str, float], float]: ...

    def decide_score(
        self,
        image_bytes: bytes,
        state: str,
        instructions: str,
        criteria: list[str],
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[list[float], float]: ...

    def generate_caption(
        self,
        contact_sheet_bytes: bytes,
        prompt: str,
        max_new_tokens: int = 96,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, float]: ...

    def close(self) -> None: ...


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelled("job cancelled")


def _clean_caption_text(raw: str) -> str:
    text = (raw or "").strip()
    # Collapse excess whitespace/newlines and strip outer quotes.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    text = " ".join(lines)
    text = text.strip("「」\"'“”")
    # Remove common model prefixes if emitted.
    text = re.sub(r"^(配文|文案|朋友圈配文)\s*[：:]\s*", "", text).strip()
    return text or "把这一刻的美好留进相册。"


class _WePMRuntimeAdapter:
    """Thread-safe serialized wrapper around WePMRuntime subclasses."""

    mode: Literal["wepm", "mock"] = "wepm"

    def __init__(self, runtime, *, model_name: str, device_label: str, fingerprint: str) -> None:
        self._runtime = runtime
        self._lock = threading.Lock()
        self.model_name = model_name
        self.device_label = device_label
        self.fingerprint = fingerprint

    def embed_image(
        self,
        image_bytes: bytes,
        dim: int = 1024,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, float]:
        _check_cancel(cancel_event)
        with self._lock:
            _check_cancel(cancel_event)
            result = self._runtime.embed(
                [{"type": "image", "bytes": image_bytes}], dims=[dim]
            )
        vec = np.asarray(result["embeddings"][str(dim)], dtype=np.float32)
        return vec, float(result.get("seconds", 0.0))

    def embed_text(
        self,
        text: str,
        dim: int = 1024,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, float]:
        _check_cancel(cancel_event)
        with self._lock:
            _check_cancel(cancel_event)
            result = self._runtime.embed([{"type": "text", "text": text}], dims=[dim])
        vec = np.asarray(result["embeddings"][str(dim)], dtype=np.float32)
        return vec, float(result.get("seconds", 0.0))

    def decide_choice(
        self,
        image_bytes: bytes,
        state: str,
        instructions: str,
        criteria: dict[str, str],
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[dict[str, float], float]:
        _check_cancel(cancel_event)
        request = {
            "state": state,
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": criteria,
                }
            },
        }
        with self._lock:
            _check_cancel(cancel_event)
            result = self._runtime.decide(request, images=[image_bytes])
        probs = {
            str(k): float(v)
            for k, v in result["answers"]["q"]["probabilities"].items()
        }
        return probs, float(result.get("seconds", 0.0))

    def decide_score(
        self,
        image_bytes: bytes,
        state: str,
        instructions: str,
        criteria: list[str],
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[list[float], float]:
        _check_cancel(cancel_event)
        request = {
            "state": state,
            "questions": {
                "q": {
                    "type": "score",
                    "instructions": instructions,
                    "criteria": criteria,
                }
            },
        }
        with self._lock:
            _check_cancel(cancel_event)
            result = self._runtime.decide(request, images=[image_bytes])
        prob_map = result["answers"]["q"]["probabilities"]
        ordered = [float(prob_map[str(i)]) for i in range(len(criteria))]
        return ordered, float(result.get("seconds", 0.0))

    def generate_caption(
        self,
        contact_sheet_bytes: bytes,
        prompt: str,
        max_new_tokens: int = 96,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, float]:
        _check_cancel(cancel_event)
        content = [
            {"type": "image", "bytes": contact_sheet_bytes},
            {"type": "text", "text": prompt},
        ]
        with self._lock:
            _check_cancel(cancel_event)
            result = self._runtime.generate(content, max_new_tokens=max_new_tokens)
        return _clean_caption_text(result.get("text", "")), float(result.get("seconds", 0.0))

    def close(self) -> None:
        with self._lock:
            runtime = self._runtime
            self._runtime = None
            if runtime is not None and hasattr(runtime, "close"):
                runtime.close()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class TransformersBackend(_WePMRuntimeAdapter):
    """Hugging Face Transformers WePM backend (CUDA BF16 / CPU FP32)."""

    def __init__(
        self,
        model_dir: Path,
        *,
        device: str = "auto",
        threads: int = 8,
        trust_model_code: bool = False,
    ) -> None:
        import torch
        from runtime import UniModelTransformers

        if device == "auto":
            resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        elif device == "cuda":
            resolved_device = "cuda:0"
        else:
            resolved_device = device

        if resolved_device == "cpu" and threads and threads > 0:
            torch.set_num_threads(threads)

        runtime = UniModelTransformers(
            model_dir,
            device=resolved_device,
            trust_model_code=trust_model_code,
        )
        device_label = "CUDA BF16" if runtime.device.type == "cuda" else "CPU FP32"
        cfg_bytes = (model_dir / "config.json").read_bytes()
        cfg_hash = hashlib.sha256(cfg_bytes).hexdigest()[:12]
        fingerprint = f"hf:{model_dir.name}:{device_label}:{cfg_hash}"
        super().__init__(
            runtime,
            model_name=model_dir.name,
            device_label=device_label,
            fingerprint=fingerprint,
        )


class GGUFBackend(_WePMRuntimeAdapter):
    """CPU GGUF WePM backend (automatically selected when bundle.json is present)."""

    def __init__(
        self,
        model_dir: Path,
        *,
        variant: str = "q4",
        threads: int = 8,
        trust_model_code: bool = False,
    ) -> None:
        import torch
        from gguf_runtime import UniModelGGUF

        if threads and threads > 0:
            torch.set_num_threads(threads)
        chosen_variant = variant or "q4"
        runtime = UniModelGGUF(
            model_dir,
            variant=chosen_variant,
            threads=threads,
            trust_model_code=trust_model_code,
        )
        device_label = f"CPU GGUF {chosen_variant.upper()}"
        bundle_bytes = (model_dir / "bundle.json").read_bytes()
        bundle_hash = hashlib.sha256(bundle_bytes).hexdigest()[:12]
        fingerprint = f"gguf:{model_dir.name}:{chosen_variant}:{bundle_hash}"
        super().__init__(
            runtime,
            model_name=model_dir.name,
            device_label=device_label,
            fingerprint=fingerprint,
        )


class MLXBackend:
    """Reserved extension slot for future Apple Silicon WePM-MLX runtime."""

    mode: Literal["wepm", "mock"] = "wepm"
    model_name: str = "WePM-MLX"
    device_label: str = "Apple MLX"
    fingerprint: str = "mlx:unimplemented"

    def __init__(self, *_args, **_kwargs) -> None:
        raise NotImplementedError(
            "MLXBackend is reserved for future Apple Silicon WePM-MLX integration."
        )


class MockBackend:
    """Deterministic pixel-aware Mock backend for zero-weight local runs and CI tests."""

    mode: Literal["wepm", "mock"] = "mock"
    model_name: str = "Mock"
    device_label: str = "Mock CPU"
    fingerprint: str = "mock-v1"

    # Dedicated semantic tail indices in the 1024-dim vector so pixel-derived
    # image embeddings align with Chinese/English category, theme, and exclude prompts.
    _SEM_PORTRAIT = 960
    _SEM_LANDSCAPE = 961
    _SEM_STREET = 962
    _SEM_FOOD = 963
    _SEM_OTHER = 964
    _SEM_SUNSET = 965
    _SEM_OCEAN = 966
    _SEM_CITY = 967

    _STYLE_LINES = {
        "casual": [
            "随便走走，也收集了好多喜欢的瞬间。",
            "慢下来的一天，把好心情装进相册里。",
            "吹吹风、拍拍照，平凡的一天也很闪亮。",
            "不用赶路的时候，连光影都变得温柔了。",
        ],
        "minimal": [
            "把此刻留下。",
            "日常，自有光。",
            "风很轻，刚刚好。",
            "九格光影，一程心动。",
        ],
        "travel": [
            "一路走，一路拍，记下这段小小的旅程。",
            "翻开相册，又沿着来时的风景走了一遍。",
            "脚步停驻的地方，都成了值得珍藏的画面。",
            "从清晨到黄昏，把沿途的风景整齐收好。",
        ],
        "witty": [
            "今日份相册超重，请大家帮忙分担一下。",
            "走了很多步，但今天最忙的还是快门。",
            "相机先看完了全程，现在轮到朋友圈验收。",
            "选片五分钟，发圈一秒钟，今天效率满分。",
        ],
    }

    def __init__(self, *, step_delay: float = 0.0) -> None:
        self._lock = threading.Lock()
        self._step_delay = float(step_delay)

    def _maybe_sleep(self, cancel_event: threading.Event | None) -> None:
        _check_cancel(cancel_event)
        if self._step_delay > 0:
            end = time.monotonic() + self._step_delay
            while time.monotonic() < end:
                _check_cancel(cancel_event)
                time.sleep(min(0.01, max(0.0, end - time.monotonic())))

    @staticmethod
    def _semantic_profile(image: Image.Image) -> dict[str, float]:
        """Derive deterministic semantic affinities from RGB statistics & sharpness."""
        rgb = image.convert("RGB")
        sharp = estimate_sharpness(rgb)
        small = np.asarray(rgb.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        r, g, b = small[:, :, 0], small[:, :, 1], small[:, :, 2]

        # Color/texture heuristics for deterministic mock clustering & category mix.
        ocean_blue = float(np.mean((b > r + 0.06) & (b > 0.35)))
        # Sunset glow concentrates intense orange/red tones in the upper sky region.
        sky_r, sky_g, sky_b = r[:14, :], g[:14, :], b[:14, :]
        sunset_warm = float(
            np.mean((sky_r > 0.72) & (sky_r > sky_b + 0.28) & (sky_g > 0.30) & (sky_g < 0.75))
        )
        skin_like = float(
            np.mean((r > 0.42) & (g > 0.26) & (b > 0.18) & (r > g) & (g > b) & ((r - b) > 0.08))
        )
        sat = np.max(small, axis=2) - np.min(small, axis=2)
        gray_urban = float(np.mean((sat < 0.16) & (r > 0.20) & (r < 0.82)))
        food_warm = float(np.mean((sat > 0.32) & (r > 0.45) & (g > 0.32)))

        # Center-weighted brightness/saturation contrast
        center_skin = float(
            np.mean(
                (r[8:24, 8:24] > 0.40)
                & (r[8:24, 8:24] > g[8:24, 8:24])
                & (g[8:24, 8:24] > b[8:24, 8:24])
            )
        )

        # Normalize relative signals into clean affinities
        portrait = float(min(1.0, skin_like * 2.2 + center_skin * 1.6))
        landscape = float(min(1.0, ocean_blue * 2.4 + sunset_warm * 1.4 + (1.0 - gray_urban) * 0.3))
        street = float(min(1.0, gray_urban * 1.9 + sharp * 0.35))
        food = float(min(1.0, food_warm * 2.0 + float(np.mean(sat)) * 0.5))
        other = float(max(0.05, 0.9 - sharp * 1.4)) if sharp < 0.25 else 0.15

        return {
            "portrait": portrait,
            "landscape": landscape,
            "street": street,
            "food": food,
            "other": other,
            "sunset": float(min(1.0, sunset_warm * 2.8)),
            "ocean": float(min(1.0, ocean_blue * 2.8)),
            "city": float(min(1.0, gray_urban * 2.4)),
            "sharpness": sharp,
        }

    def embed_image(
        self,
        image_bytes: bytes,
        dim: int = 1024,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, float]:
        start = time.monotonic()
        _check_cancel(cancel_event)
        with self._lock:
            self._maybe_sleep(cancel_event)
            with Image.open(io.BytesIO(image_bytes)) as img:
                rgb = img.convert("RGB")
                grid = np.asarray(
                    rgb.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32
                ) / 255.0
                profile = self._semantic_profile(rgb)

            vec = np.zeros(max(dim, 1024), dtype=np.float32)
            # First 768 dims: zero-centered 16x16x3 spatial layout (high cosine for bursts)
            flat = grid.reshape(-1)
            flat = flat - float(np.mean(flat))
            flat_norm = float(np.linalg.norm(flat))
            if flat_norm > 1e-6:
                vec[:768] = (flat / flat_norm) * 0.88

            # Color histograms in 768..864 (32 bins x 3 channels)
            for ch in range(3):
                hist, _ = np.histogram(grid[:, :, ch], bins=32, range=(0.0, 1.0))
                h = hist.astype(np.float32)
                hn = float(np.linalg.norm(h))
                if hn > 1e-6:
                    vec[768 + ch * 32 : 768 + (ch + 1) * 32] = (h / hn) * 0.25

            # Semantic tail for cross-modal alignment in mock mode
            vec[self._SEM_PORTRAIT] = profile["portrait"] * 0.45
            vec[self._SEM_LANDSCAPE] = profile["landscape"] * 0.45
            vec[self._SEM_STREET] = profile["street"] * 0.45
            vec[self._SEM_FOOD] = profile["food"] * 0.45
            vec[self._SEM_OTHER] = profile["other"] * 0.45
            vec[self._SEM_SUNSET] = profile["sunset"] * 0.55
            vec[self._SEM_OCEAN] = profile["ocean"] * 0.50
            vec[self._SEM_CITY] = profile["city"] * 0.45

            out = vec[:dim]
            norm = float(np.linalg.norm(out))
            if norm > 1e-6:
                out = out / norm
            else:
                out[0] = 1.0
        return out.astype(np.float32), time.monotonic() - start

    def embed_text(
        self,
        text: str,
        dim: int = 1024,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, float]:
        start = time.monotonic()
        _check_cancel(cancel_event)
        with self._lock:
            self._maybe_sleep(cancel_event)
            t = (text or "").lower()
            vec = np.zeros(max(dim, 1024), dtype=np.float32)

            if any(k in t for k in ("人像", "人物", "合照", "自拍", "portrait")):
                vec[self._SEM_PORTRAIT] += 1.0
            if any(k in t for k in ("风景", "自然", "山景", "天空", "landscape")):
                vec[self._SEM_LANDSCAPE] += 1.0
            if any(k in t for k in ("海", "海边", "海岸", "沙滩", "sea", "beach", "ocean")):
                vec[self._SEM_LANDSCAPE] += 0.8
                vec[self._SEM_OCEAN] += 1.0
            if any(k in t for k in ("街", "城市", "建筑", "咖啡", "人文", "street", "city")):
                vec[self._SEM_STREET] += 1.0
                vec[self._SEM_CITY] += 0.8
            if any(k in t for k in ("美食", "餐", "菜", "甜品", "饮品", "food")):
                vec[self._SEM_FOOD] += 1.0
            if any(k in t for k in ("日落", "夕阳", "晚霞", "黄昏", "sunset")):
                vec[self._SEM_SUNSET] += 1.4
            if any(k in t for k in ("杂物", "票据", "截图", "模糊", "无关", "other")):
                vec[self._SEM_OTHER] += 1.0

            # Deterministic fallback hash direction so unknown texts still produce valid unit vectors.
            digest = hashlib.sha256(t.encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            jitter = rng.standard_normal(dim).astype(np.float32) * 0.05
            out = vec[:dim] + jitter
            norm = float(np.linalg.norm(out))
            out = out / norm if norm > 1e-6 else np.eye(1, dim, dtype=np.float32)[0]
        return out.astype(np.float32), time.monotonic() - start

    def decide_choice(
        self,
        image_bytes: bytes,
        state: str,
        instructions: str,
        criteria: dict[str, str],
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[dict[str, float], float]:
        start = time.monotonic()
        _check_cancel(cancel_event)
        with self._lock:
            self._maybe_sleep(cancel_event)
            with Image.open(io.BytesIO(image_bytes)) as img:
                profile = self._semantic_profile(img)
            keys = list(criteria.keys())
            logits = np.array([profile.get(k, 0.25) * 4.0 for k in keys], dtype=np.float64)
            logits -= np.max(logits)
            exp = np.exp(logits)
            probs = exp / np.sum(exp)
            result = {k: float(p) for k, p in zip(keys, probs, strict=True)}
        return result, time.monotonic() - start

    def decide_score(
        self,
        image_bytes: bytes,
        state: str,
        instructions: str,
        criteria: list[str],
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[list[float], float]:
        start = time.monotonic()
        _check_cancel(cancel_event)
        with self._lock:
            self._maybe_sleep(cancel_event)
            with Image.open(io.BytesIO(image_bytes)) as img:
                profile = self._semantic_profile(img)
            sharp = profile["sharpness"]
            if sharp < 0.20:
                probs = [0.76, 0.16, 0.06, 0.015, 0.005]
            else:
                # Score centered around 2.8..3.8 based on sharpness & richness
                richness = max(
                    profile["landscape"],
                    profile["portrait"],
                    profile["street"],
                    profile["food"],
                )
                center = min(3.85, max(2.2, 2.0 + sharp * 1.3 + richness * 0.65))
                idx = np.arange(len(criteria), dtype=np.float64)
                logits = -((idx - center) ** 2) / 0.55
                logits -= np.max(logits)
                exp = np.exp(logits)
                probs = [float(x) for x in (exp / np.sum(exp))]
        return probs, time.monotonic() - start

    def generate_caption(
        self,
        contact_sheet_bytes: bytes,
        prompt: str,
        max_new_tokens: int = 96,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, float]:
        start = time.monotonic()
        _check_cancel(cancel_event)
        with self._lock:
            self._maybe_sleep(cancel_event)
            style = "casual"
            if "极简金句" in prompt:
                style = "minimal"
            elif "旅行记录" in prompt:
                style = "travel"
            elif "幽默俏皮" in prompt:
                style = "witty"

            loc_match = re.search(r"地点：([^\n]+)", prompt)
            location = loc_match.group(1).strip() if loc_match else ""
            if location in {"未提供", "无"}:
                location = ""

            avoid_match = re.search(r"「([^」]+)」", prompt)
            avoid = avoid_match.group(1).strip() if "不要重复或照搬" in prompt and avoid_match else ""

            # Deterministic offset driven by perspective hint if present.
            offset = 0
            for i, hint in enumerate(("光影", "心情", "细节", "节奏")):
                if hint in prompt:
                    offset = i + 1
                    break

            pool = self._STYLE_LINES[style]
            candidates = []
            for i in range(len(pool)):
                line = pool[(i + offset) % len(pool)]
                text = f"{location}，{line}" if location else line
                candidates.append(text)
            chosen = next((c for c in candidates if c != avoid), candidates[0])
        return chosen, time.monotonic() - start

    def close(self) -> None:
        return None


def create_backend(
    *,
    mock: bool = False,
    model: str | Path = "tencent/WePocketModel1.0-2B",
    device: str = "auto",
    gguf_variant: str | None = None,
    threads: int = 8,
    local_files_only: bool = False,
    trust_model_code: bool = False,
) -> WePMBackend:
    """Create the requested WePM backend (Mock, GGUF if bundle.json exists, or Transformers)."""
    if mock:
        return MockBackend()

    from model_source import resolve_model_path

    model_dir = resolve_model_path(model, local_files_only=local_files_only)
    if (model_dir / "bundle.json").is_file():
        return GGUFBackend(
            model_dir,
            variant=gguf_variant or "q4",
            threads=threads,
            trust_model_code=trust_model_code,
        )
    return TransformersBackend(
        model_dir,
        device=device,
        threads=threads,
        trust_model_code=trust_model_code,
    )
