# WePM Fine-tuning

English | [简体中文](README_zh.md)

Post-training for WePM's **generate**, **embed**, and **decision (JEV)** tasks,
using verl and PEFT. Obtain the base weights separately; training exports only
LoRA adapters.

## Why LoRA

LoRA keeps one frozen base model shared across tasks. Each request can select
its task adapter or use the original base without merging weights.

## Layout

```text
finetune/
├── train/
│   ├── configs/       # generate.json, embed.json, decision.json
│   ├── data/
│   │   ├── generate.jsonl
│   │   ├── embed.jsonl
│   │   ├── decision.jsonl
│   │   └── rsitmd/
│   │       ├── train.jsonl    # 500 training pairs
│   │       ├── test.jsonl     # 100 test images
│   │       └── images/       # remote-sensing images
│   ├── scripts/       # generate.sh, embed.sh, decision.sh
│   ├── __main__.py    # training entry point
│   ├── dataset.py     # JSONL loading
│   ├── model.py       # native task losses
│   ├── engine.py      # verl FSDP2 training
│   └── adapters.py    # LoRA setup and export
├── infer/
│   ├── __main__.py           # inference entry point
│   ├── runtime.py            # per-request adapter selection
│   ├── retrieval.py          # retrieval evaluation
│   └── compare_retrieval.py  # comparison report
├── tests/
├── requirements.txt
├── README.md
└── README_zh.md
```

## Training

Use Python 3.10, a BF16-capable NVIDIA GPU, and a complete Transformers-format
WePM 1.0 2B/4B checkpoint. Run commands from the repository root.

```bash
python3.10 -m venv .venv-finetune
source .venv-finetune/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r finetune/requirements.txt
```

Task settings live in [train/configs/](train/configs/); CLI arguments override
them. **Rank defaults to 16**; use `--lora-rank 8` to change it.

Train the RSITMD embedding demo on four GPUs:

```bash
export BASE=/path/to/WePocketModel1.0-4B
export DATA=finetune/train/data/rsitmd
export RUN=finetune/outputs/rsitmd-demo

CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash finetune/train/scripts/embed.sh \
  --model "$BASE" --data "$DATA/train.jsonl" --output "$RUN/train" \
  --epochs 3 --batch-size 10 --save-every 13
```

For your own data, replace `--data`. Generation and JEV use
`generate.sh` and `decision.sh` in the same scripts directory.
Use a fresh output directory for each run. Embedding without explicit negatives
needs at least two distinct candidate images per GPU microbatch.

The complete training parameters are listed below. Defaults use the bundled
task profiles; the example above overrides epochs, batch size, and save interval.

| Parameter | Default | Description |
| --- | --- | --- |
| `--task` | Required; supplied by the task script | `generate`, `embed`, or `decision`; aliases: `generation`, `embedding`, `jev`. |
| `--config` | `finetune/train/configs/<task>.json` | JSON task profile; explicit CLI values override its settings. |
| `--model` | Required | Public WePM model ID or complete local checkpoint directory. |
| `--revision` | Hub default revision | Pin the Hub model to a branch, tag, or commit. |
| `--local-files-only` | Off | Resolve the model using local files/cache only. |
| `--data` | Required | Training JSONL file for the selected task. |
| `--validation-data` | Unset | Optional JSONL file for loss evaluation after training. |
| `--output` | Required | New run directory; existing directories are rejected. |
| `--lora-rank` | `16` | Positive LoRA rank; when resuming, an omitted rank is read from the saved adapter. |
| `--lora-alpha` | `2 * rank` | Positive LoRA scaling parameter. |
| `--lora-dropout` | `0.0` | LoRA dropout probability in `[0, 1)`. |
| `--target-modules` | `model.language_model.layers.*` | Comma-separated name patterns for language-block linear layers. |
| `--epochs` | `1` | Number of training epochs. |
| `--batch-size` | `1` | Examples per GPU per microbatch. |
| `--gradient-accumulation` | `1` | Microbatches accumulated per optimizer step. |
| `--lr` | `1e-4` | Learning rate. |
| `--warmup-ratio` | `0.03` | Fraction of scheduled optimizer steps used for warmup, in `[0, 1)`. |
| `--max-length` | `2048` | Token limit including image/slot tokens and generation targets; overlong examples are rejected. |
| `--max-steps` | Unset | Total optimizer-step limit; stops early without changing the epoch-based LR schedule. |
| `--save-every` | `100` | Checkpoint interval in optimizer steps; the final step is also saved. |
| `--resume` | Unset | Resume from a completed `checkpoints/step-XXXXXX` directory created by this trainer; requires the same data, base, training configuration, and GPU process count. |
| `--temperature` | `0.05` | Temperature for embedding contrastive loss. |
| `--embedding-dims` | Full checkpoint dimension | Comma-separated supported MRL dimensions for embedding loss. |
| `--seed` | `42` | Random and data-shuffling seed. |
| `--no-gradient-checkpointing` | Off | Disable gradient checkpointing, which is enabled by default. |
| `-h`, `--help` | — | Show command-line help and exit. |

GPU launch settings for the task scripts:

| Environment variable | Default | Description |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES` | All available GPUs | Select visible GPUs, for example `0,1,2,3`. |
| `NPROC_PER_NODE` | `1` | Number of local GPU workers; set to the number of GPUs to use. |

## Inference with adapters

```bash
python -m finetune.infer --model "$BASE" --task embed \
  --lora "$RUN/train/adapter" --prompt "A port with cargo ships." \
  --output "$RUN/example.json"
```

Omit `--lora` to use the base. Select `generate` or `decision` for
other tasks; JEV takes `--decision-json` with an inference request.
For one resident model, [AdapterRuntime](infer/runtime.py) selects a named
adapter per call; `lora=None` uses the base.

## Sample data

Prepare one JSON object per line; image paths are relative to the JSONL file.

| Task | Fields | Example |
| --- | --- | --- |
| Generate | `content`, `answer` | [generate.jsonl](train/data/generate.jsonl) |
| Embed | `query`, `positives`, optional `negatives` | [embed.jsonl](train/data/embed.jsonl) |
| Decision / JEV | `request`, `label` or `target` | [decision.jsonl](train/data/decision.jsonl) |

The ready-to-use [RSITMD demo](train/data/rsitmd/README.md) contains **500 training
image-caption pairs and 100 test images**, with no validation split. Test images
retain five original captions each. Training and test image groups are separate;
images and captions are included under `train/data/rsitmd/`. No generator is needed.

## Validation

The RSITMD demo uses 500 training image-caption pairs. All three setups are
evaluated on the same 100 test images and 472 unique caption queries.
Text-to-image Recall (%):

| Model | R@1 | R@5 | R@10 |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B (generative baseline) | 0.85 | 5.72 | 10.38 |
| WePM 1.0 4B | 19.49 | 51.91 | 69.70 |
| WePM 1.0 4B + LoRA | **43.22** | **80.30** | **88.77** |

On this demo subset, LoRA improves WePM's R@1 from **19.49% to 43.22%**
(**+23.73 percentage points**), demonstrating improved remote-sensing retrieval
with task-specific fine-tuning.
