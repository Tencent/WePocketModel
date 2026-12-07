"""Official WePM MLX runtime with switchable PEFT Embed LoRA weights."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np


class LoRALinear(nn.Module):
    """Keep the base projection intact and apply the PEFT delta on demand."""

    def __init__(self, base, a, b, scale):
        super().__init__()
        self.base = base
        self.lora_a = a.T
        self.lora_b = b.T
        self.scale = scale
        self.enabled = False

    def __call__(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        delta = (x.astype(self.lora_a.dtype) @ self.lora_a) @ self.lora_b
        return (y.astype(delta.dtype) + self.scale * delta).astype(y.dtype)


class MLXBackend:
    def __init__(self, model, lora=None):
        model = Path(model).expanduser().resolve()
        runtime_dir = model / "runtime"
        if not (runtime_dir / "wepm_mlx" / "runtime.py").is_file():
            raise ValueError("Download the complete WePM MLX model, including runtime/.")
        sys.path.insert(0, str(runtime_dir))
        from wepm_mlx.runtime import WePMRuntime

        self.native = WePMRuntime(model, dtype=mx.bfloat16)
        self.dim = self.native.task.embedding_dim
        self.adapters = []
        if lora:
            self._load_adapter(Path(lora).expanduser())

    def _load_adapter(self, directory):
        config = json.loads((directory / "adapter_config.json").read_text())
        metadata = directory / "wepm_adapter.json"
        if metadata.is_file():
            task = json.loads(metadata.read_text()).get("task")
            if task not in {"embed", "embedding"}:
                raise ValueError("This demo expects an Embed LoRA adapter.")
        unsupported = (
            "use_dora", "use_qalora", "fan_in_fan_out", "lora_bias",
            "modules_to_save", "rank_pattern", "alpha_pattern",
            "alora_invocation_tokens", "layer_replication", "target_parameters",
            "trainable_token_indices",
        )
        if (config.get("peft_type") != "LORA"
                or config.get("bias", "none") != "none"
                or any(config.get(key) for key in unsupported)):
            raise ValueError("Use a standard linear LoRA exported by WePM fine-tuning.")
        weights = mx.load(str(directory / "adapter_model.safetensors"))
        pairs = {}
        for name, value in weights.items():
            prefix = "base_model.model.model.language_model."
            if not name.startswith(prefix):
                raise ValueError(f"Unsupported adapter weight: {name}")
            path, side = name.rsplit(".lora_", 1)
            if side not in {"A.weight", "B.weight"}:
                raise ValueError(f"Unsupported adapter weight: {name}")
            path = "language_model.model." + path[len(prefix):]
            pairs.setdefault(path, {})[side[0]] = value
        if not pairs:
            raise ValueError("The adapter contains no LoRA matrices.")
        for path, pair in pairs.items():
            if set(pair) != {"A", "B"}:
                raise ValueError(f"Missing LoRA matrix for {path}")
            parent = self.native.model
            *parts, leaf = path.split(".")
            for part in parts:
                parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
            base = getattr(parent, leaf)
            a, b = pair["A"], pair["B"]
            rank = config["r"]
            if (a.shape != (rank, base.weight.shape[1])
                    or b.shape != (base.weight.shape[0], rank)):
                raise ValueError(f"LoRA shape does not match the base model: {path}")
            divisor = rank ** 0.5 if config.get("use_rslora") else rank
            layer = LoRALinear(base, a, b, config["lora_alpha"] / divisor)
            setattr(parent, leaf, layer)
            self.adapters.append(layer)
        mx.eval(self.native.model.parameters())

    @contextmanager
    def selected(self, use_lora):
        if use_lora and not self.adapters:
            raise ValueError("No Embed LoRA was configured.")
        for layer in self.adapters:
            layer.enabled = bool(use_lora)
        try:
            yield
        finally:
            for layer in self.adapters:
                layer.enabled = False

    def generate(self, content, max_new_tokens=128):
        with self.selected(False):
            return self.native.generate(content, max_new_tokens=max_new_tokens)

    def embed(self, content, *, use_lora=False):
        with self.selected(use_lora):
            return self.native.embed(content, dims=[self.dim])

    def embed_images(self, images, *, use_lora=False):
        """Batch equal-length native requests, preserving each image's positions."""
        with self.selected(use_lora):
            groups = {}
            for index, image in enumerate(images):
                ids, embeddings, positions, _ = self.native._prepare_inputs(
                    [{"type": "image", "image": image}], task="embedding"
                )
                mx.eval(embeddings)
                groups.setdefault(len(ids), []).append(
                    (index, ids, embeddings, positions)
                )
            ordered = [None] * len(images)
            for items in groups.values():
                hidden = self.native.language_model.model(
                    mx.array(np.stack([item[1] for item in items]).astype(np.int32)),
                    inputs_embeds=mx.concatenate([item[2] for item in items], axis=0),
                    position_ids=mx.array(
                        np.stack([item[3] for item in items], axis=1).astype(np.int32)
                    ),
                )[:, -1, :]
                projected = (hidden @ self.native.embedding_head.T).astype(mx.float32)
                encoded = np.array(projected)
                norms = np.linalg.norm(encoded, axis=-1, keepdims=True)
                if not np.isfinite(encoded).all() or (norms == 0).any():
                    raise ValueError("WePM returned an invalid tile embedding.")
                for item, vector in zip(items, encoded / norms):
                    ordered[item[0]] = vector
            return np.stack(ordered)
