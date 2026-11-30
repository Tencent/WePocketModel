"""Request-scoped adapter selection on one shared Transformers runtime."""

from contextlib import contextmanager
from threading import RLock

from peft import PeftModel

from finetune.train.adapters import adapter_metadata, fingerprint


class AdapterRuntime:
    """Own all calls through this wrapper; the lock covers the entire request.

    Passing lora=None always uses the unmodified base, even after an adapted call.
    The original runtime creates request-local KV/recurrent caches on every call.
    """

    def __init__(self, runtime):
        self.runtime = runtime
        self.peft = None
        self.adapters = {}
        self._fingerprint = None
        self._lock = RLock()

    def load_adapter(self, path, *, name, task):
        with self._lock:
            if name in self.adapters:
                raise ValueError(f"adapter name already registered: {name}")
            if self._fingerprint is None:
                self._fingerprint = fingerprint(self.runtime.model_dir)
            metadata = adapter_metadata(
                path, task=task, base_fingerprint=self._fingerprint
            )
            if self.peft is None:
                self.peft = PeftModel.from_pretrained(
                    self.runtime.model, path, adapter_name=name, is_trainable=False
                )
                self.runtime.model = self.peft.get_base_model()
            else:
                self.peft.load_adapter(path, adapter_name=name, is_trainable=False)
            self.peft.eval()
            self.peft.requires_grad_(False)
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
