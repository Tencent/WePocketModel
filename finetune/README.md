# WePM Fine-tuning

English | [简体中文](README_zh.md)

WePM fine-tuning supports **generation (Generate)**, **retrieval (Embed)**, and
**decision-making (Decision / JEV)**. Sample data, training commands, and inference
examples cover the workflow from data preparation and LoRA fine-tuning to using
trained adapters.

## Overview

WePM supports generation, retrieval, and decision-making with a shared base model.
Updating the base parameters for a single task may degrade performance on other
tasks. LoRA keeps the base weights frozen and trains only task-specific low-rank
update matrices. At inference time, enable the adapter for the requested task as
needed. Other tasks can use the original base model or their own adapters,
preserving the base model's capabilities while allowing each task to be customized
independently.

<p align="center">
  <img src="../assert/wepm_finetune.png" width="1000" alt="WePM fine-tuning: one frozen shared base with optional task-specific LoRA adapters, trained independently and selected per request">
</p>

You do not need adapters for all three tasks. Fine-tune only the task you care
about, or train each one separately; any task without an adapter still runs on
the original base model.

## Layout

```text
finetune/
├── train/
│   ├── configs/      # default task settings
│   ├── data/         # sample data
│   ├── scripts/      # task launch scripts
│   ├── __main__.py    # training entry point
│   ├── dataset.py     # JSONL loading
│   ├── model.py       # native task losses
│   ├── engine.py      # verl FSDP2 training
│   ├── adapters.py    # LoRA setup and export
│   ├── README.md
│   └── README_zh.md
├── infer/
│   ├── runtime.py     # per-request adapter selection
│   ├── README.md
│   └── README_zh.md
├── requirements.txt
├── README.md
└── README_zh.md
```

See [train/README.md](train/README.md) for the detailed training directory layout.

## Training

Use Python 3.10, a BF16-capable NVIDIA GPU, and a complete Transformers-format
WePM 1.0 2B/4B checkpoint. Run all commands from the repository root.

```bash
python3.10 -m venv .venv-finetune
source .venv-finetune/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r finetune/requirements.txt
```

Default task settings are in [train/configs/](train/configs/); command-line
arguments override them. **LoRA rank defaults to 16** and can be customized with
options such as `--lora-rank 8`.

Set `BASE` to your local checkpoint directory and choose an output directory.
Use a new `RUN` for each training run:

```bash
export BASE=/path/to/WePocketModel1.0-4B
export RUN=finetune/outputs/demo
```

**Generate (one GPU):**

```bash
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 \
  bash finetune/train/scripts/generate.sh \
  --model "$BASE" --data finetune/train/data/generate.jsonl \
  --output "$RUN/generate" --epochs 1 --batch-size 1
```

**Embed (retrieval, one GPU):**

```bash
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 \
  bash finetune/train/scripts/embed.sh \
  --model "$BASE" --data finetune/train/data/embed.jsonl \
  --output "$RUN/embed" \
  --epochs 3 --batch-size 4
```

**Decision / JEV (four GPUs):**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash finetune/train/scripts/decision.sh \
  --model "$BASE" --data finetune/train/data/decision.jsonl \
  --output "$RUN/decision" --epochs 1 --batch-size 1
```

See [training parameters](train/README.md#training-parameters) for the full
parameter list and GPU launch settings.

## Inference with adapters

Use `python inference/infer.py` for inference. Pass `--lora` to load the task's
adapter, or omit it to use the original base model. The examples below use the
`BASE` and `RUN` settings above to load the trained adapters. Results are saved
to the JSON file specified by `--output`.

**Generate:**

```bash
python inference/infer.py --model "$BASE" --task generate \
  --lora "$RUN/generate/adapter" \
  --image finetune/train/data/images/boat_467.png \
  --prompt "Describe this aerial image." \
  --max-new-tokens 64 --output "$RUN/generate/result.json"
```

**Embed:**

```bash
python inference/infer.py --model "$BASE" --task embed \
  --lora "$RUN/embed/adapter" --prompt "Two white boats were floating quietly on the water." \
  --output "$RUN/embed/result.json"
```

**Decision / JEV:**

```bash
python inference/infer.py --model "$BASE" --task decision \
  --lora "$RUN/decision/adapter" \
  --decision-json finetune/train/data/decision_request.json \
  --image finetune/train/data/images/boat_467.png \
  --output "$RUN/decision/result.json"
```

Choose a new `--output` filename when repeating an inference command.

See the [inference guide](infer/README.md) for parameters, inputs, outputs, and a
complete example of [sharing one base model and switching adapters per request](infer/README.md#share-one-base-model-and-switch-adapters-per-request).

## Sample data

The remote-sensing demo contains **20 training images
and 20 original captions** for fine-tuning generation, retrieval, and decision tasks.

| Task | Fields | Example |
| --- | --- | --- |
| Generate | `content`, `answer` | [generate.jsonl](train/data/generate.jsonl) |
| Embed | `query`, `positives`, optional `negatives` | [embed.jsonl](train/data/embed.jsonl) |
| Decision / JEV | `request`, `label` or `target`, optional `images` | [decision.jsonl](train/data/decision.jsonl) |

Field-by-field formats, image-path rules, and the RSITMD attribution are documented
in the [data README](train/data/README.md).

## Validation

The following experiment demonstrates the effect of LoRA fine-tuning on
**text-to-image retrieval** using RSITMD remote-sensing data.

- **LoRA training:** Freeze the WePM 1.0 4B base and update only the Embed task's
  LoRA parameters. Use each caption as a query, its paired image as a positive,
  and other non-positive images in the same batch as negatives for contrastive
  learning.
- **Model comparison:** Compare Qwen3.5-4B without fine-tuning, the original
  WePM 1.0 4B, and WePM with the trained LoRA adapter.

| Model | R@1 | R@5 | R@10 |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B | 2.13 | 11.91 | 22.55 |
| WePM 1.0 4B | 28.94 | 70.64 | 83.40 |
| WePM 1.0 4B + LoRA | **42.55** | **83.40** | **95.32** |

On this demo subset, LoRA improves WePM's R@1 from **28.94% to 42.55%**,
a gain of **13.62 percentage points**.
