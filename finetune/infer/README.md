# WePM LoRA Inference

English | [简体中文](README_zh.md)

This directory provides [AdapterRuntime](runtime.py) to select task adapters per
request on a shared WePM base model. The command-line entry point is the original
`python inference/infer.py`: pass `--lora` to load an adapter, or omit it to use
the original base. Generation, retrieval, and decision-making each use their
own trained adapters.

## Prepare the model and adapters

Complete [environment setup and task training](../README.md#training) first.
Run all commands from the repository root and use the same Transformers-format
WePM base checkpoint used to train the adapters. LoRA inference uses the
Transformers backend.

```bash
source .venv-finetune/bin/activate
export CUDA_VISIBLE_DEVICES=0
export BASE=/path/to/WePocketModel1.0-4B
export RUN=finetune/outputs/demo
export OUT=finetune/outputs/infer-demo
mkdir -p "$OUT"
```

Set `BASE` to your local base checkpoint directory and `RUN` to the output
directory used for training. Each task exports an `adapter/` directory containing:

```text
adapter/
├── adapter_config.json       # LoRA configuration, including rank and target modules
├── adapter_model.safetensors # LoRA weights
└── wepm_adapter.json         # WePM task metadata
```

Point `--lora` to this directory, such as `$RUN/embed/adapter`. The rank and other
LoRA settings are read automatically from the exported configuration. Use a new
output filename for each command; existing output files are not overwritten.

## Command-line inference

### Generate

Generate a description from an image and a text instruction:

```bash
python inference/infer.py --model "$BASE" --task generate \
  --lora "$RUN/generate/adapter" \
  --image finetune/train/data/images/boat_467.png \
  --prompt "Describe this aerial image." \
  --max-new-tokens 64 --output "$OUT/generate-lora.json"
```

`--prompt` supplies the text input. Repeat `--image` for multiple images, or omit
it for text-only generation. Generated text is saved under `generation.text`
in the output JSON.

### Embed

Encode a text query:

```bash
python inference/infer.py --model "$BASE" --task embed \
  --lora "$RUN/embed/adapter" \
  --prompt "Two white boats were floating quietly on the water." \
  --output "$OUT/embed-text-lora.json"
```

Encode an image:

```bash
python inference/infer.py --model "$BASE" --task embed \
  --lora "$RUN/embed/adapter" \
  --image finetune/train/data/images/boat_467.png \
  --output "$OUT/embed-image-lora.json"
```

For text-to-image retrieval, use the same adapter and embedding dimension for
queries and candidate images. `embedding.embeddings` contains L2-normalized
vectors keyed by dimension as a string. The CLI uses the base model's full
embedding dimension by default. Use `--embedding-dim` to select another
dimension supported by the checkpoint.

### Decision / JEV

Run a scene-classification request with an image:

```bash
python inference/infer.py --model "$BASE" --task decision \
  --lora "$RUN/decision/adapter" \
  --decision-json finetune/train/data/decision_request.json \
  --image finetune/train/data/images/boat_467.png \
  --output "$OUT/decision-lora.json"
```

`--decision-json` takes an inference request containing `state` and `questions.q`;
see [decision_request.json](../train/data/decision_request.json). Supply the
request itself, without the `label` or `target` fields used in training JSONL.
Decision results are saved under `decision.answers` in the output JSON.

### Use the original base model

Omit adapter arguments to use the base model. For example, encode the same text
with the base:

```bash
python inference/infer.py --model "$BASE" --task embed \
  --prompt "Two white boats were floating quietly on the water." \
  --output "$OUT/embed-text-base.json"
```

Generate and Decision also work without `--lora`. Each CLI invocation starts a
separate process and loads the base. Use the Python interface below to keep the
base in one process across requests and switch adapters.

## Common CLI arguments

| Argument | Description |
| --- | --- |
| `--model` | Base checkpoint directory or model ID; use the same base used to train the adapter. |
| `--task` | `generate`, `embed`, `decision`, or `both` to run generation followed by embedding; defaults to `generate`. |
| `--lora` | Adapter directory for the selected single task. |
| `--generation-lora` | Generation adapter directory for `generate` or `both`. |
| `--embedding-lora` | Embedding adapter directory for `embed` or `both`. |
| `--prompt` | Text input; placed after any images supplied through `--image`. |
| `--image` | Local image path; repeat to supply multiple images. |
| `--content-json` | Ordered text/image input for Generate / Embed, with a nonempty `content` array; cannot be combined with `--prompt` or `--image`. |
| `--decision-json` | Request JSON file, required for Decision. |
| `--max-new-tokens` | Maximum generated tokens; defaults to `64` for the GPU entry point, range `1–512`. |
| `--embedding-dim` | Output dimension supported by the checkpoint; the CLI defaults to the full dimension. |
| `--local-files-only` | Use only local files or an existing model cache. |
| `--timeout` | Inference timeout in seconds; defaults to `1200`, range `1–1800`. |
| `--output` | Required path to a new result JSON file. |

With `--task both`, use `--generation-lora` and `--embedding-lora` to select the
adapters independently. A task without an adapter uses the base. Do not combine
`--lora` with `both` or either named adapter argument. Run
`python inference/infer.py --help` for the full argument list.

In `--content-json`, text items use `{"type": "text", "text": "..."}` and image
items use `{"type": "image", "path": "..."}`. Relative image paths are resolved
from the JSON file's directory. Relative paths passed through `--image` are
resolved from the working directory.

## Share one base model and switch adapters per request

After training all three task adapters and setting `BASE` and `RUN` above,
run the following example. [AdapterRuntime](runtime.py) loads the base once and
registers all three adapters on the same object. Each call selects a registered
adapter name through `lora`. Pass `lora=None`, or omit it, to use the original base.

```bash
python - <<'PY'
import json
import os
from pathlib import Path

from finetune.infer.runtime import AdapterRuntime
from runtime import UniModelTransformers

run = Path(os.environ["RUN"])
model = AdapterRuntime(UniModelTransformers(os.environ["BASE"], device="cuda:0"))
for task in ("generate", "embed", "decision"):
    model.load_adapter(run / task / "adapter", name=task, task=task)

prompt = [
    {"type": "image", "path": "finetune/train/data/images/boat_467.png"},
    {"type": "text", "text": "Describe this aerial image."},
]
print(model.generate(prompt, max_new_tokens=64, lora="generate")["text"])

query = [{"type": "text", "text": "Two white boats were floating quietly on the water."}]
adapted_embedding = model.embed(query, lora="embed")
base_embedding = model.embed(query, lora=None)

request = json.loads(
    Path("finetune/train/data/decision_request.json").read_text(encoding="utf-8")
)
print(model.decide(
    request,
    images=["finetune/train/data/images/boat_467.png"],
    lora="decision",
)["answers"])
PY
```

For `load_adapter(path, name=..., task=...)`, `path` is the adapter directory,
`name` is a unique name you choose within the process, and `task` identifies the
adapter's task. Inference calls select this name through `lora`, rather than a
directory path. Load only the adapters you need. Multiple adapters for the same
task can be registered under different names and selected per request.

| Interface | Usage and result |
| --- | --- |
| `load_adapter(path, name=..., task=...)` | Load and register an adapter. Use `generate`, `embed`, or `decision` for `task`; aliases `generation`, `embedding`, and `jev` are also accepted. |
| `generate(content, max_new_tokens=64, lora=None)` | Takes an ordered text/image list; returns generated text in `text`. |
| `embed(content, dims=None, lora=None)` | Takes an ordered text/image list; returns an `embeddings` dictionary. `dims` is a list of supported dimensions; omitting it returns all MRL dimensions supported by the base. |
| `decide(request, images=(), lora=None)` | Takes a decision request and optional local image paths; returns decision results in `answers`. |

Python methods return the task result directly, such as
`model.generate(...)["text"]`. CLI JSON output wraps it in `generation`,
`embedding`, or `decision`, and adds an `adapters` field recording task-to-path
entries when adapters are loaded.

The selected adapter must match the method's task. Even after an adapted request,
the next call with `lora=None` uses the original base without merging or reloading
weights. Requests sharing one object execute sequentially under a lock. Route
all inference calls through that `AdapterRuntime` object when reusing the base.
