import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from runtime import UniModelTransformers
from safetensors.torch import load_file

from finetune.infer.runtime import AdapterRuntime
from finetune.train.__main__ import dataset_digest, parse_args
from finetune.train.adapters import (
    adapter_metadata,
    export_adapter,
    fingerprint,
    target_modules,
)
from finetune.train.dataset import normalize_record
from finetune.train.model import WePMTrainModel


def test_rank_default_and_validation():
    required = [
        "--task",
        "generation",
        "--model",
        "base",
        "--data",
        "data",
        "--output",
        "out",
    ]
    assert parse_args(required).lora_rank == 16
    assert parse_args(required + ["--lora-rank", "7"]).lora_rank == 7
    with pytest.raises(SystemExit):
        parse_args(required + ["--lora-rank", "0"])


@pytest.mark.parametrize(
    "public,canonical",
    [("generate", "generation"), ("embed", "embedding"), ("decision", "jev")],
)
def test_task_profiles_and_overrides(tmp_path, public, canonical):
    required = [
        "--task",
        public,
        "--model",
        "base",
        "--data",
        "data",
        "--output",
        "out",
    ]
    args = parse_args(required)
    assert args.task == canonical
    assert args.lora_rank == 16 and args.lora_alpha == 32
    profile = json.loads(
        (Path(__file__).parents[1] / "train/configs" / f"{public}.json").read_text()
    )
    profile.update(
        lora_rank=7,
        lr=5e-5,
        epochs=2,
        target_modules=["model.language_model.layers.*.self_attn.q_proj"],
    )
    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps(profile))
    args = parse_args(required + ["--config", str(custom)])
    assert (args.lora_rank, args.lora_alpha, args.lr, args.epochs) == (7, 14, 5e-5, 2)
    assert args.target_modules == profile["target_modules"]
    args = parse_args(
        required
        + [
            "--config",
            str(custom),
            "--lora-rank",
            "3",
            "--lr",
            "0.001",
            "--epochs",
            "1",
        ]
    )
    assert (args.lora_rank, args.lora_alpha, args.lr, args.epochs) == (3, 6, 0.001, 1)


@pytest.mark.parametrize(
    "change",
    [
        {"task": "decision"},
        {"lora_rank": True},
        {"lr": "bad"},
        {"target_modules": []},
        {"unknown": 1},
    ],
)
def test_invalid_task_profile_rejected(tmp_path, change):
    profile = json.loads(
        (Path(__file__).parents[1] / "train/configs/embed.json").read_text()
    )
    profile.update(change)
    custom = tmp_path / "invalid.json"
    custom.write_text(json.dumps(profile))
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--task",
                "embed",
                "--config",
                str(custom),
                "--model",
                "base",
                "--data",
                "data",
                "--output",
                "out",
            ]
        )


def test_configured_targets_train_only_selected_language_modules(
    tiny_checkpoint, tmp_path
):
    model = WePMTrainModel.from_directory(
        tiny_checkpoint,
        dtype=torch.float32,
        rank=3,
        gradient_checkpointing=False,
        target_modules=["model.language_model.layers.*.self_attn.q_proj"],
    )
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(".self_attn.q_proj.lora_" in name for name in trainable)
    model([sample("embedding", tmp_path, False)], "embedding").backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in trainable.values()
    )
    with pytest.raises(ValueError, match="no language-block linear module"):
        target_modules(model.runtime.model, ["model.visual.*"])


def test_positive_conflict_and_jev_labels(tmp_path):
    with pytest.raises(ValueError, match="both positive and negative"):
        normalize_record(
            {"query": "q", "positives": ["same  text"], "negatives": ["same text"]},
            "embedding",
            tmp_path,
        )
    request = {
        "state": "A useful cup",
        "questions": {"q": {"type": "noul", "instructions": "Is it useful?"}},
    }
    one = normalize_record({"request": request, "label": True}, "jev", tmp_path)
    two = normalize_record({"request": request, "label": False}, "jev", tmp_path)
    assert one["content"] == two["content"]
    assert one["target"] == [0.0, 1.0]
    assert two["target"] == [1.0, 0.0]
    with pytest.raises(ValueError, match="sum to one"):
        normalize_record(
            {"request": request, "target": {"false": 0.3, "true": 0.3}}, "jev", tmp_path
        )


def test_resume_digest_binds_actual_image_bytes(tmp_path):
    image = tmp_path / "image.png"
    Image.new("RGB", (16, 16), "red").save(image)
    row = normalize_record(
        {"content": [{"type": "image", "path": "image.png"}], "answer": "red"},
        "generation",
        tmp_path,
    )
    first = dataset_digest([row])
    Image.new("RGB", (16, 16), "blue").save(image)
    assert dataset_digest([row]) != first


def sample(task, root, multimodal):
    content = "Describe the shape."
    if multimodal:
        Image.new("RGB", (64, 64), "red").save(root / "red.png")
        content = [
            {"type": "image", "path": "red.png"},
            {"type": "text", "text": content},
        ]
    if task == "generation":
        row = {"content": content, "answer": "A red square."}
    elif task == "embedding":
        row = {
            "query": content,
            "positives": ["red square"],
            "negatives": ["blue circle"],
        }
    else:
        row = {
            "request": {
                "state": "A red square",
                "questions": {
                    "q": {
                        "type": "choice",
                        "instructions": "Choose the color.",
                        "criteria": {"red": "Red", "blue": "Blue"},
                    }
                },
            },
            "label": "red",
        }
        if multimodal:
            row["images"] = ["red.png"]
    return normalize_record(row, task, root)


@pytest.mark.parametrize("task", ["generation", "embedding", "jev"])
@pytest.mark.parametrize("multimodal", [False, True])
def test_backward_base_frozen_and_adapter_roundtrip(
    tiny_checkpoint, tmp_path, task, multimodal
):
    model = WePMTrainModel.from_directory(
        tiny_checkpoint,
        dtype=torch.float32,
        rank=4,
        gradient_checkpointing=True,
        embedding_dims=[16, 64],
        max_length=512,
    )
    row = sample(task, tmp_path, multimodal)
    model.train()
    frozen = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if not p.requires_grad
    }
    before = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=0.01
    )
    loss = model([row], task)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.parameters()
        if p.requires_grad
    )
    optimizer.step()
    for name, p in model.named_parameters():
        if name in frozen:
            assert p.grad is None
            torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)
    assert any(
        not torch.equal(before[name], p)
        for name, p in model.named_parameters()
        if name in before
    )
    model.eval()
    with torch.no_grad():
        trained_loss = model([row], task)
    base_id = fingerprint(tiny_checkpoint)
    export_adapter(
        model.backbone,
        tmp_path / "adapter",
        task=task,
        base_fingerprint=base_id,
        base_model=tiny_checkpoint,
    )
    weights = load_file(tmp_path / "adapter" / "adapter_model.safetensors")
    assert weights and all("lora_" in key for key in weights)
    assert (
        adapter_metadata(tmp_path / "adapter", task=task, base_fingerprint=base_id)[
            "rank"
        ]
        == 4
    )

    fresh = UniModelTransformers(tiny_checkpoint, device="cpu")
    manager = AdapterRuntime(fresh)
    items = [{"type": "text", "text": "A red square"}]
    original = manager.embed(items, dims=[64])["embeddings"]
    manager.load_adapter(tmp_path / "adapter", name=task, task=task)
    # The task forward uses exactly the exported adapter, with no trained heads/slots omitted.
    from peft import set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights

    reloaded = WePMTrainModel.from_directory(
        tiny_checkpoint,
        dtype=torch.float32,
        rank=4,
        gradient_checkpointing=False,
        embedding_dims=[16, 64],
        max_length=512,
    )
    set_peft_model_state_dict(
        reloaded.backbone, load_peft_weights(str(tmp_path / "adapter"))
    )
    reloaded.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            reloaded([row], task), trained_loss, rtol=1e-5, atol=1e-6
        )
    assert manager.embed(items, dims=[64])["embeddings"] == original
    with pytest.raises(ValueError, match="adapter"):
        manager.embed(items, lora="missing")
    with pytest.raises(ValueError, match="different WePM"):
        adapter_metadata(tmp_path / "adapter", base_fingerprint="wrong")


def test_multitask_adapter_selection(tiny_checkpoint, tmp_path):
    base_id = fingerprint(tiny_checkpoint)
    for task in ("generation", "embedding", "jev"):
        model = WePMTrainModel.from_directory(
            tiny_checkpoint, dtype=torch.float32, rank=2, gradient_checkpointing=False
        )
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_B" in name:
                    p.fill_(0.1)
        export_adapter(
            model.backbone,
            tmp_path / task,
            task=task,
            base_fingerprint=base_id,
            base_model=tiny_checkpoint,
        )
    runtime = UniModelTransformers(tiny_checkpoint, device="cpu")
    manager = AdapterRuntime(runtime)
    text = [{"type": "text", "text": "a cup"}]
    original = manager.embed(text, dims=[64])["embeddings"]
    for task in ("generation", "embedding", "jev"):
        public = {"generation": "generate", "embedding": "embed", "jev": "decision"}[
            task
        ]
        manager.load_adapter(tmp_path / task, name=task, task=public)
    adapted = manager.embed(text, dims=[64], lora="embedding")["embeddings"]
    assert adapted != original
    assert manager.embed(text, dims=[64])["embeddings"] == original
    assert manager.embed(text, dims=[64], lora="embedding")["embeddings"] == adapted
    manager.generate(text, max_new_tokens=2, lora="generation")
    request = {
        "state": "a cup",
        "questions": {"q": {"type": "noul", "instructions": "Is it a cup?"}},
    }
    assert "answers" in manager.decide(request, lora="jev")
    with pytest.raises(ValueError, match="embedding adapter"):
        manager.embed(text, lora="generation")
