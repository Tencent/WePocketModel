"""A tiny real Qwen3.5/WePM architecture, using only the public tokenizer assets."""

import json
import os
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

from finetune import _runtime  # noqa: F401

# isort: split

from checkpoint import BUNDLED_RUNTIME
from common import load_runtime_sources


def make_tiny_checkpoint(source, output):
    """Random fixture weights are generated outside git, never released as a model."""
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((source / "config.json").read_text())
    text = config["text_config"]
    text.update(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        partial_rotary_factor=1.0,
    )
    text["rope_parameters"].update(partial_rotary_factor=1.0, mrope_section=[2, 2, 4])
    config["vision_config"].update(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        out_hidden_size=64,
        num_position_embeddings=64,
    )
    config.update(
        unimodel_embedding_dim=64,
        unimodel_embedding_mrl_dims=[16, 32, 64],
        unimodel_mgvb_adapter_dim=16,
        unimodel_mgvb_num_global_heads=4,
        unimodel_mgvb_token_budget=4,
        unimodel_mgvb_global_tokens=1,
        unimodel_mgvb_region_tokens=1,
    )
    model = Qwen3_5ForConditionalGeneration(Qwen3_5Config.from_dict(config))
    model.save_pretrained(output, safe_serialization=True)
    # Preserve the release architecture fields and exact runtime/tokenizer contract.
    config.update(json.loads((output / "config.json").read_text()))
    (output / "config.json").write_text(json.dumps(config))
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
        "chat_template.jinja",
    ):
        shutil.copy2(source / name, output / name)
    cls, _ = load_runtime_sources(BUNDLED_RUNTIME)
    mgvb = cls(
        64,
        adapter_dim=16,
        token_budget=4,
        global_tokens=1,
        region_tokens=1,
        num_global_heads=4,
    )
    auxiliary = {"unimodel.mgvb." + k: v for k, v in mgvb.state_dict().items()}
    auxiliary.update(
        {
            "unimodel.slot_pooler.embedding_slot": torch.randn(64) * 0.02,
            "unimodel.slot_pooler.decision_slot": torch.randn(64) * 0.02,
            "unimodel.embedding_head.weight": torch.randn(64, 64) * 0.02,
            "unimodel.decision_head.output.weight": torch.randn(256, 64) * 0.02,
        }
    )
    save_file(auxiliary, output / "unimodel_aux.safetensors")
    (output / "export_complete.json").write_text(
        '{"schema":"wepm-nvidia-task-slots-v1"}'
    )
    return output


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory):
    source = os.environ.get("WEPM_TEST_BASE")
    if not source:
        pytest.skip(
            "set WEPM_TEST_BASE to a local public WePM checkpoint for model tests"
        )
    torch.set_num_threads(2)
    torch.manual_seed(123)
    return make_tiny_checkpoint(source, tmp_path_factory.mktemp("checkpoint") / "tiny")
