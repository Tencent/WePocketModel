"""Task-specific PEFT adapters; no base weights are exported."""

import json
import os
import tempfile
from fnmatch import fnmatchcase
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from safetensors.torch import save_file

TASKS = ("generation", "embedding", "jev")
TASK_ALIASES = {
    "generate": "generation",
    "embed": "embedding",
    "decision": "jev",
    **{task: task for task in TASKS},
}
PUBLIC_TASK_NAMES = {"generation": "generate", "embedding": "embed", "jev": "decision"}
DEFAULT_TARGET_MODULES = ("model.language_model.layers.*",)
SCHEMA = "wepm-task-lora-v1"


def canonical_task(task):
    try:
        return TASK_ALIASES[task]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"unknown WePM task: {task!r}") from exc


def target_modules(model, patterns=None):
    # Scope to language blocks: vision, MGVB, slots and all output heads stay frozen.
    names = [
        name
        for name, module in model.named_modules()
        if name.startswith("model.language_model.layers.")
        and isinstance(module, torch.nn.Linear)
    ]
    if not names:
        raise ValueError("no Qwen3.5 language-block linear modules found")
    patterns = DEFAULT_TARGET_MODULES if patterns is None else patterns
    if not isinstance(patterns, (list, tuple)) or not patterns:
        raise ValueError("target modules must be a nonempty list of name patterns")
    for pattern in patterns:
        if not isinstance(pattern, str) or not any(
            fnmatchcase(name, pattern) for name in names
        ):
            raise ValueError(
                f"target pattern matches no language-block linear module: {pattern!r}"
            )
    return [
        name
        for name in names
        if any(fnmatchcase(name, pattern) for pattern in patterns)
    ]


def attach_lora(model, *, rank=16, alpha=None, dropout=0.0, targets=None):
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError("LoRA rank must be a positive integer")
    model.requires_grad_(False)
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha if alpha is not None else 2 * rank,
        lora_dropout=dropout,
        bias="none",
        target_modules=target_modules(model, targets),
    )
    return get_peft_model(model, config)


def adapter_metadata(directory, *, task=None):
    if task is not None:
        task = canonical_task(task)
    directory = Path(directory)
    value = json.loads((directory / "wepm_adapter.json").read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("schema") != SCHEMA
        or value.get("task") not in TASKS
    ):
        raise ValueError("not a supported WePM task adapter")
    if task is not None and value["task"] != task:
        raise ValueError(f"adapter task {value['task']} does not match {task}")
    targets = value.get("target_modules")
    if not isinstance(targets, list) or not targets or any(
        not isinstance(name, str) or not name.startswith("model.language_model.layers.")
        for name in targets
    ):
        raise ValueError(
            "adapter target modules must be a nonempty list of language-block names"
        )
    raw_config = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    if not isinstance(raw_config, dict):
        raise ValueError("adapter config must be an object")
    unsupported = (
        "exclude_modules",
        "layers_to_transform",
        "layer_replication",
        "rank_pattern",
        "alpha_pattern",
        "target_parameters",
        "use_dora",
        "use_rslora",
        "use_qalora",
        "loftq_config",
    )
    if any(
        value is not None
        and value is not False
        and value not in ([], {}, "")
        for field in unsupported
        for value in (raw_config.get(field),)
    ):
        raise ValueError("only standard language-layer LoRA modifiers are supported")
    initializer = raw_config.get("init_lora_weights", True)
    if not (initializer is True or initializer is False or initializer == "gaussian"):
        raise ValueError("only non-base-mutating LoRA initializers are supported")
    config = LoraConfig.from_pretrained(directory)
    if config.r != value.get("rank") or config.peft_type != "LORA":
        raise ValueError("adapter rank/config mismatch")
    if (
        not isinstance(config.target_modules, (list, set, tuple))
        or not config.target_modules
        or any(
            not isinstance(name, str)
            or not name.startswith("model.language_model.layers.")
            for name in config.target_modules
        )
    ):
        raise ValueError("adapter config target modules must be language-block names")
    if set(config.target_modules) != set(targets):
        raise ValueError("adapter target modules mismatch")
    if config.bias != "none" or config.modules_to_save:
        raise ValueError("only pure LoRA adapters with a frozen base are supported")
    return value


def export_adapter(peft_model, directory, *, task, base_model):
    """All ranks participate in DTensor gathers; only rank zero writes."""
    from torch.distributed.tensor import DTensor

    directory = Path(directory)
    if os.path.lexists(directory):
        raise FileExistsError(directory)
    task = canonical_task(task)
    state = {}
    for name, parameter in peft_model.named_parameters():
        if "lora_" in name:
            tensor = parameter.detach()
            if isinstance(tensor, DTensor):
                tensor = tensor.full_tensor()
            state[name] = tensor.cpu().contiguous()
        elif parameter.requires_grad:
            raise RuntimeError(f"non-LoRA parameter is trainable: {name}")
    if not state:
        raise ValueError("model has no LoRA parameters")
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return
    config = peft_model.peft_config["default"]
    metadata = {
        "schema": SCHEMA,
        "task": task,
        "base_model": str(base_model),
        "rank": config.r,
        "target_modules": sorted(config.target_modules),
    }
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=directory.parent, prefix=f".{directory.name}.tmp-"
    ) as temporary:
        staging = Path(temporary)
        config.save_pretrained(staging)
        save_file(
            get_peft_model_state_dict(peft_model, state_dict=state),
            staging / "adapter_model.safetensors",
        )
        (staging / "wepm_adapter.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        if os.path.lexists(directory):
            raise FileExistsError(directory)
        staging.rename(directory)
