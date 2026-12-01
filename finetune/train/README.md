# WePM Training

English | [简体中文](README_zh.md)

See the [training guide](../README.md#training) for setup and commands for all
three tasks. Run all commands from the repository root.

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
│   └── images/              # 20 shared training images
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
