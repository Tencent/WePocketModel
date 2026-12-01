# WePM Training

English | [简体中文](README_zh.md)

This directory uses verl FSDP2 and PEFT to train separate LoRA adapters for
Generate, Embed, and Decision / JEV. Base weights, including the vision modules
and task heads, remain frozen. By default, LoRA parameters are trained on linear
modules within the language-model layers. Each run trains one task adapter for
use through the original inference entry point.

Follow the [environment setup instructions](../README.md#training) first. Use
Python 3.10, a BF16-capable NVIDIA GPU, and a complete Transformers-format
WePM 1.0 2B/4B checkpoint. Run all commands below from the repository root.

## Layout

```text
train/
├── configs/
│   ├── generate.json         # generation settings
│   ├── embed.json            # retrieval settings
│   └── decision.json         # JEV settings
├── data/
│   ├── generate.jsonl        # 20 RSITMD image-caption generation samples
│   ├── embed.jsonl           # 20 RSITMD text-to-image retrieval samples
│   ├── decision.jsonl        # 20 RSITMD scene classification samples
│   ├── decision_request.json # scene classification request
│   ├── images/              # 20 shared training images
│   ├── README.md            # demo data formats and RSITMD attribution
│   └── README_zh.md
├── scripts/
│   ├── generate.sh          # launch generation training
│   ├── embed.sh             # launch retrieval training
│   └── decision.sh          # launch JEV training
├── __init__.py
├── __main__.py              # training entry point and arguments
├── adapters.py              # LoRA configuration, validation, and export
├── dataset.py               # JSONL loading and sample validation
├── engine.py                # verl FSDP2 training
├── model.py                 # task-specific training losses
├── README.md
└── README_zh.md
```

## Start training

Activate the environment and choose the base checkpoint and output directory:

```bash
source .venv-finetune/bin/activate
export BASE=/path/to/WePocketModel1.0-4B
export RUN=finetune/outputs/demo
```

Replace `BASE` with the actual checkpoint directory. The task directory specified
by `--output` must not already exist. Choose a new `RUN` or task output directory
when repeating a run. Run the tasks below independently as needed, using the same
base checkpoint.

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
  --output "$RUN/embed" --epochs 3 --batch-size 4
```

**Decision / JEV (four GPUs):**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash finetune/train/scripts/decision.sh \
  --model "$BASE" --data finetune/train/data/decision.jsonl \
  --output "$RUN/decision" --epochs 1 --batch-size 1
```

Each task script launches training through `torchrun` and supplies `--task`
automatically. To use your own data, point `--data` to a JSONL file following
the formats below.

## Data formats

Use UTF-8 JSONL, with one complete JSON object per line. The examples below are
expanded for readability; write each record on a single line in the actual JSONL
file. Images may use absolute paths or paths relative to the **JSONL file's
directory**. For example, `images/boat_467.png` in the bundled data resolves to
`finetune/train/data/images/boat_467.png`.

Text content can be a plain string. Multimodal content uses an ordered list with
`{"type": "text", "text": "..."}` for text and
`{"type": "image", "path": "..."}` for images.

### Generate: input and target answer

Each record contains `content` and a nonempty `answer`.
See [generate.jsonl](data/generate.jsonl):

```json
{
  "content": [
    {"type": "image", "path": "images/boat_467.png"},
    {"type": "text", "text": "Describe this aerial image."}
  ],
  "answer": "Two white boats were floating quietly on the water."
}
```

`content` is the input visible at inference time; `answer` is the desired
response. Training uses teacher forcing with cross-entropy loss on answer tokens
and the end token. Prompt tokens do not contribute to the supervised loss.
For text-only tasks, `content` can be a question string.

### Embed: queries, positives, and negatives

Each record contains a `query`, a nonempty `positives` list, and an optional
`negatives` list. See [embed.jsonl](data/embed.jsonl):

```json
{
  "query": "Two white boats were floating quietly on the water.",
  "positives": [
    [{"type": "image", "path": "images/boat_467.png"}]
  ]
}
```

The query and each candidate can be a text string or a multimodal list. In this
example, the outer `positives` list contains candidates, while the inner list
holds the content of one candidate. Add more candidates to the outer list for
multiple positives. Explicit negatives use the same structure in `negatives`.
A candidate cannot be both positive and negative for the same query.

Training applies a contrastive loss to native WePM Embed vectors, pulling
positives closer and pushing non-positive candidates away. Candidates come from
all positive and negative lists in the **current GPU's current microbatch**.
A candidate from another query is treated as negative unless it is also listed
as a positive for the current query, so include all known positives when
preparing your data.

Each query needs at least one non-positive candidate. When relying only on
in-batch negatives, every microbatch, including the final one, must contain
enough distinct candidates. Supply explicit `negatives` with `batch-size=1`.
Adding GPUs or gradient accumulation steps does not enlarge the candidate set
within a microbatch.

### Decision / JEV: requests and decision labels

Each record contains `request` and exactly one of `label` or `target`. Optional
local image paths go in `images`. The request follows the inference structure
with `state` and `questions.q`. This `choice` example is simplified to two
candidates:

```json
{
  "request": {
    "state": "Inspect the aerial image.",
    "questions": {
      "q": {
        "type": "choice",
        "instructions": "Choose the main scene category shown in the image.",
        "criteria": {
          "boat": "Boats or ships on water",
          "bridge": "Bridge"
        }
      }
    }
  },
  "images": ["images/boat_467.png"],
  "label": "boat"
}
```

`label` is a candidate ID, such as `boat`. For soft labels, replace it with
`"target": {"boat": 0.9, "bridge": 0.1}`. The target must cover every candidate,
with probabilities in `[0, 1]` that sum to 1. Labels are used separately to
compute the decision loss and should not appear in model-visible request text.

See [decision.jsonl](data/decision.jsonl) for the full scene-classification demo.
Use at most eight local images. If images are already supplied through
`request.images`, omit the top-level local `images` list.

## LoRA and configuration files

**LoRA rank defaults to 16**. Set `--lora-rank` to choose another rank for a run.
When `lora_alpha` is unspecified or `null` in the configuration, it defaults to
`2 * rank`; for example, rank 8 gives alpha 16.

Each task reads its matching JSON profile from [configs/](configs/) by default.
A profile contains exactly seven fields: `task`, `lora_rank`, `lora_alpha`,
`lora_dropout`, `target_modules`, `lr`, and `epochs`. Set other parameters through
the CLI. For example, create `embed-custom.json` in the repository root:

```json
{
  "task": "embed",
  "lora_rank": 16,
  "lora_alpha": null,
  "lora_dropout": 0.0,
  "target_modules": ["model.language_model.layers.*"],
  "lr": 0.0001,
  "epochs": 3
}
```

Use that profile and override its rank with 8 on the command line:

```bash
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 \
  bash finetune/train/scripts/embed.sh \
  --config embed-custom.json \
  --model "$BASE" --data finetune/train/data/embed.jsonl \
  --output "$RUN/embed-r8" --batch-size 4 --lora-rank 8
```

**Explicit CLI arguments override the selected task profile.** Other parameters
use the CLI defaults listed below. The profile's task must match the launch
script, and module patterns may select only linear modules inside the language
model's layers. `--embedding-dims` selects the dimensions used for the Embed
loss. With multiple dimensions, the losses are averaged; every dimension must
be supported by the base checkpoint.

## Training parameters

Defaults use the bundled [task profiles](configs/); explicit CLI arguments take precedence.

| Parameter | Default | Description |
| --- | --- | --- |
| `--task` | Required; supplied by the task script | `generate`, `embed`, or `decision`; aliases: `generation`, `embedding`, `jev`. |
| `--config` | `finetune/train/configs/<task>.json` | JSON task profile; explicit CLI values override its settings. |
| `--model` | Required | Public WePM model ID or complete local checkpoint directory. |
| `--revision` | Hub default revision | Pin the Hub model to a branch, tag, or commit. |
| `--local-files-only` | Off | Resolve the model using local files/cache only. |
| `--data` | Required | Training JSONL file for the selected task. |
| `--output` | Required | New run directory; existing directories are rejected. |
| `--lora-rank` | `16` | Positive LoRA rank. |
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
| `--temperature` | `0.05` | Temperature for embedding contrastive loss. |
| `--embedding-dims` | Full checkpoint dimension | Comma-separated supported MRL dimensions for embedding loss. |
| `--seed` | `42` | Random and data-shuffling seed. |
| `--no-gradient-checkpointing` | Off | Disable gradient checkpointing, which is enabled by default. |
| `-h`, `--help` | — | Show command-line help and exit. |

## GPU launch settings

GPU launch settings for the task scripts:

| Environment variable | Default | Description |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES` | All available GPUs | Select visible GPUs, for example `0,1,2,3`. |
| `NPROC_PER_NODE` | `1` | Number of local GPU workers; set to the number of GPUs to use. |

The scripts use `torchrun --standalone` on one machine, with one GPU per worker.
Both single-GPU and multi-GPU runs use verl FSDP2. `--batch-size` sets the
microbatch size per GPU; `--gradient-accumulation` sets the number of microbatches
accumulated before an optimizer update.

The global sample count for a complete accumulation step is:

```text
batch-size × NPROC_PER_NODE × gradient-accumulation
```

An incomplete final accumulation step uses its actual sample count for loss
weighting. For the 20-record Embed demo without explicit negatives, a batch size
of 5 on four GPUs gives each GPU one complete five-record microbatch:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash finetune/train/scripts/embed.sh \
  --model "$BASE" --data finetune/train/data/embed.jsonl \
  --output "$RUN/embed-4gpu" --epochs 3 --batch-size 5
```

Training uses BF16 with gradient checkpointing enabled by default.
`--max-length` includes image tokens, task slots, and generation answer tokens.
Overlong inputs raise an error; adjust the data or the length limit accordingly.

## Training outputs and inference

For a run with `--output "$RUN/embed"`, the completed output directory contains:

```text
embed/
├── run_config.json           # resolved training arguments
├── metrics.jsonl             # training metrics for each optimizer step
└── adapter/
    ├── adapter_config.json   # LoRA configuration
    ├── adapter_model.safetensors
    └── wepm_adapter.json     # task, base path, rank, and related metadata
```

The terminal and `metrics.jsonl` report `step`, training `loss`, `grad_norm`, `lr`,
and elapsed `seconds`. The final LoRA adapter is exported when training ends,
including when it stops at `--max-steps`. The `adapter/` directory stores only
the adapter; inference still requires the same base checkpoint used for training.

For example, load the trained Embed adapter:

```bash
python inference/infer.py --model "$BASE" --task embed \
  --lora "$RUN/embed/adapter" \
  --prompt "Two white boats were floating quietly on the water." \
  --output "$RUN/embed/result.json"
```

Choose a new result filename. See the [inference guide](../infer/README.md) for
the other tasks and examples of switching adapters on a shared base.
