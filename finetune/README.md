# WePM Fine-tuning

This directory holds the post-training code for WePM. Everything here is adapter-only: the released weights in [`checkpoints/`](../checkpoints) stay untouched, and each subtask gets its own LoRA adapter on top of the same base model.

## Why LoRA

Full SFT rewrites the base weights, which makes every downstream task ship its own multi-GB copy and silently changes the behavior of the other task heads. LoRA keeps the base frozen, so `generate`, `embed`, and `decision` can share one checkpoint and switch adapters per request.

## Layout

```
finetune/
├── train/   # data preparation, LoRA configs, launch scripts, adapter export
└── infer/   # adapter loading and per-subtask selection on top of ../inference
```

`train/` owns everything that produces an adapter directory in PEFT format. `infer/` owns everything that consumes one: loading, merging, and deciding whether a request runs with or without the adapter.

## Training

- Adapter targets and rank per task (`generate`, `embed`, `decision`) are declared in `train/configs/`.
- Adapters are exported as standard PEFT directories so they can be loaded by `transformers` and by the runtime in [`inference/`](../inference).
- Launch scripts stay thin: one script per task, arguments for data path, output path, and rank.

Planned:

```
train/
├── configs/        # lora rank, target modules, lr, epochs
├── data/           # sample datasets, see below
└── scripts/        # task-level launch scripts
```

## Inference with adapters

The runtime in [`inference/`](../inference) accepts an optional adapter, so a single process can serve both the base model and any adapted subtask:

- `--lora <path>` (or the equivalent request field) attaches one adapter for the whole session.
- Per-request selection attaches an adapter only for the matching subtask, leaving other requests on the base weights.
- Adapter lookup is driven by a small registry that maps a subtask name to an adapter directory, so adding a task never touches the model code.

Merging an adapter into the base is supported for deployment, but it is not the default: merging gives up the ability to fall back to base weights for the same request.

## Sample data

Small, self-contained datasets are included so the full path (data → LoRA training → adapter inference) runs without downloading anything else. They are deliberately tiny and cover the task types that differ most from plain chat:

- embedding pairs that need a task-specific notion of similarity rather than generic semantic similarity
- generation samples whose expected output follows a strict template
- decision samples with a small enumerated label space

## Validation

Once the sample flow is stable, the comparison that justifies the design is:

| Setup | Embedding model | Adapter |
| --- | --- | --- |
| Baseline | Qwen3.5 | none |
| WePM | WePM 1.0 (2B/4B) | none |
| WePM + LoRA | WePM 1.0 (2B/4B) | task adapter |

All three run on the same small held-out set, scored with task-appropriate metrics (Recall@{1,5,10} and nDCG@10 for retrieval-style tasks, exact/template match for generation, accuracy for decision). The expectation to verify, not assume, is that a LoRA-adapted WePM beats a generic embedding model of comparable or larger size on these tasks, because the adapter is trained on the same task definition the evaluation uses and the base model already shares the vision encoder and task heads.

Results and the exact data split will be recorded under `finetune/validation/` together with the scripts that reproduce them.

## Contributing

Keep changes small and single-purpose, and update this README in the same commit as the code it describes. New tasks belong in `train/configs/` plus one launch script, not as new top-level directories.
