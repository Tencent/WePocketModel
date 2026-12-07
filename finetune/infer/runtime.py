"""Request-scoped adapter selection on one shared Transformers runtime."""

from contextlib import contextmanager
from pathlib import Path
from threading import RLock

from peft import PeftModel
from peft.tuners.lora import LoraLayer
from safetensors import safe_open
from torch import nn

from finetune.train.adapters import adapter_metadata


class AdapterRuntime:
    """Own all calls through this wrapper; the lock covers the entire request.

    Passing lora=None always uses the unmodified base, even after an adapted call.
    The original runtime creates request-local KV/recurrent caches on every call.
    """

    def __init__(self, runtime):
        self.runtime = runtime
        self.peft = None
        self.adapters = {}
        self._lock = RLock()

    def _validate_weights(self, path, metadata):
        targets, expected = {}, {}
        for name in metadata["target_modules"]:
            try:
                module = self.runtime.model.get_submodule(name)
            except AttributeError as exc:
                raise ValueError(f"adapter target module does not exist: {name}") from exc
            base = module.get_base_layer() if isinstance(module, LoraLayer) else module
            if not isinstance(base, nn.Linear):
                raise ValueError(f"adapter target module is not linear: {name}")
            targets[name] = module
            prefix = f"base_model.model.{name}"
            expected[f"{prefix}.lora_A.weight"] = (metadata["rank"], base.in_features)
            expected[f"{prefix}.lora_B.weight"] = (base.out_features, metadata["rank"])
        with safe_open(
            Path(path) / "adapter_model.safetensors", framework="pt", device="cpu"
        ) as weights:
            keys = set(weights.keys())
            missing, unexpected = set(expected) - keys, keys - set(expected)
            if missing or unexpected:
                raise ValueError(
                    f"adapter weights mismatch: missing={sorted(missing)}, "
                    f"unexpected={sorted(unexpected)}"
                )
            for key, shape in expected.items():
                if tuple(weights.get_slice(key).get_shape()) != shape:
                    raise ValueError(
                        f"adapter weight shape mismatch: {key}, expected {shape}"
                    )
        return targets

    @staticmethod
    def _check_incompatible(result):
        missing = getattr(result, "missing_keys", [])
        unexpected = getattr(result, "unexpected_keys", [])
        if missing or unexpected:
            raise ValueError(
                f"adapter load mismatch: missing={missing}, unexpected={unexpected}"
            )

    def load_adapter(self, path, *, name, task):
        with self._lock:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("adapter name must be a nonempty string")
            if name in self.adapters:
                raise ValueError(f"adapter name already registered: {name}")
            metadata = adapter_metadata(path, task=task)
            targets = self._validate_weights(path, metadata)
            base = self.runtime.model
            # Keep references, not copies of base tensors: PEFT injects modules in place.
            training = [(module, module.training) for module in base.modules()]
            gradients = [
                (parameter, parameter.requires_grad) for parameter in base.parameters()
            ]
            previous_config = getattr(base, "peft_config", None)
            active = self.peft.active_adapter if self.peft is not None else None
            targeted = (
                list(self.peft.base_model.targeted_module_names)
                if self.peft is not None else None
            )
            try:
                if self.peft is None:
                    peft = PeftModel.from_pretrained(
                        base, path, adapter_name=name, is_trainable=False
                    )
                    self._check_incompatible(peft)
                else:
                    peft = self.peft
                    result = peft.load_adapter(path, adapter_name=name, is_trainable=False)
                    self._check_incompatible(result)
                peft.eval()
                peft.requires_grad_(False)
            except Exception:
                if self.peft is not None and name in self.peft.peft_config:
                    self.peft.delete_adapter(name)
                for target, module in targets.items():
                    parent, _, child = target.rpartition(".")
                    setattr(base.get_submodule(parent), child, module)
                if self.peft is None:
                    if previous_config is None:
                        base.__dict__.pop("peft_config", None)
                    else:
                        base.peft_config = previous_config
                else:
                    self.peft.set_adapter(active)
                    self.peft.base_model.targeted_module_names[:] = targeted
                for module, mode in training:
                    module.training = mode
                for parameter, requires_grad in gradients:
                    parameter.requires_grad_(requires_grad)
                raise
            self.peft = peft
            self.runtime.model = peft.get_base_model()
            self.adapters[name] = metadata

    @contextmanager
    def _selected(self, task, name):
        with self._lock:
            if name is not None:
                if name not in self.adapters or self.adapters[name]["task"] != task:
                    raise ValueError(f"no {task} adapter registered as {name!r}")
                self.peft.set_adapter(name)
                self.peft.requires_grad_(False)
                yield
            elif self.peft is None:
                yield
            else:
                with self.peft.disable_adapter():
                    yield

    def generate(self, content, max_new_tokens=64, *, lora=None):
        with self._selected("generation", lora):
            return self.runtime.generate(content, max_new_tokens)

    def embed(self, content, *, dims=None, lora=None):
        with self._selected("embedding", lora):
            return self.runtime.embed(content, dims=dims)

    def decide(self, request, images=(), *, lora=None):
        with self._selected("jev", lora):
            return self.runtime.decide(request, images)
