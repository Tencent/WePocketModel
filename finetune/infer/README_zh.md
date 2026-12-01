# WePM LoRA 推理

[English](README.md) | 简体中文

本目录提供 [AdapterRuntime](runtime.py)，用于在同一个 WePM 底座上按请求选择任务适配器。
命令行统一使用仓库原有的 `python inference/infer.py`：传入 `--lora` 加载适配器，
不传则使用原始底座。生成、检索和决策分别使用各自训练得到的适配器。

## 准备模型与适配器

先完成[环境安装和任务训练](../README_zh.md#训练)。以下命令均在仓库根目录执行，
使用训练适配器时的同一份 Transformers 格式 WePM 底座；LoRA 推理使用 Transformers 后端。

```bash
source .venv-finetune/bin/activate
export CUDA_VISIBLE_DEVICES=0
export BASE=/path/to/WePocketModel1.0-4B
export RUN=finetune/outputs/demo
export OUT=finetune/outputs/infer-demo
mkdir -p "$OUT"
```

将 `BASE` 替换为本地底座权重目录，`RUN` 替换为训练时使用的输出目录。
每个任务训练完成后，其 `adapter/` 目录包含：

```text
adapter/
├── adapter_config.json       # LoRA 配置，包括 rank 和目标模块
├── adapter_model.safetensors # LoRA 权重
└── wepm_adapter.json         # WePM 任务信息
```

`--lora` 指向这个目录，例如 `$RUN/embed/adapter`。推理时自动读取训练时的 rank 等配置，
无需再次设置。每条命令使用新的输出文件名；已有输出文件不会被覆盖。

## 命令行推理

### Generate：生成

用图像和文本指令生成描述：

```bash
python inference/infer.py --model "$BASE" --task generate \
  --lora "$RUN/generate/adapter" \
  --image finetune/train/data/images/boat_467.png \
  --prompt "Describe this aerial image." \
  --max-new-tokens 64 --output "$OUT/generate-lora.json"
```

`--prompt` 是文本输入，`--image` 可重复传入多张图像。纯文本生成时省略 `--image`。
生成文本位于输出 JSON 的 `generation.text`。

### Embed：向量表示

提取查询文本的向量：

```bash
python inference/infer.py --model "$BASE" --task embed \
  --lora "$RUN/embed/adapter" \
  --prompt "Two white boats were floating quietly on the water." \
  --output "$OUT/embed-text-lora.json"
```

提取图像的向量：

```bash
python inference/infer.py --model "$BASE" --task embed \
  --lora "$RUN/embed/adapter" \
  --image finetune/train/data/images/boat_467.png \
  --output "$OUT/embed-image-lora.json"
```

文本检索图像时，查询文本和候选图像使用同一个适配器、相同的向量维度。
输出的 `embedding.embeddings` 按维度保存已做 L2 归一化的向量，维度键是字符串。
命令行默认使用底座的完整向量维度，也可通过 `--embedding-dim` 指定底座支持的维度。

### Decision / JEV：决策

使用场景分类请求和图像进行决策：

```bash
python inference/infer.py --model "$BASE" --task decision \
  --lora "$RUN/decision/adapter" \
  --decision-json finetune/train/data/decision_request.json \
  --image finetune/train/data/images/boat_467.png \
  --output "$OUT/decision-lora.json"
```

`--decision-json` 接收一个推理请求 JSON，包含 `state` 和 `questions.q`；
示例见 [decision_request.json](../train/data/decision_request.json)。
这里传入的是请求本身，训练 JSONL 中的 `label` 或 `target` 不作为推理输入。
决策结果位于输出 JSON 的 `decision.answers`。

### 使用原始底座

省略适配器参数即可，例如使用底座提取同一文本的向量：

```bash
python inference/infer.py --model "$BASE" --task embed \
  --prompt "Two white boats were floating quietly on the water." \
  --output "$OUT/embed-text-base.json"
```

Generate 和 Decision 同样可以省略 `--lora`。每次运行命令行都会创建独立进程并加载底座；
在同一进程中重复请求、共享底座和切换适配器时，使用下方的 Python 接口。

## 常用命令行参数

| 参数 | 说明 |
| --- | --- |
| `--model` | 底座模型目录或模型 ID；适配器应搭配训练时使用的同一底座。 |
| `--task` | `generate`、`embed`、`decision`，或依次执行生成和向量提取的 `both`；默认 `generate`。 |
| `--lora` | 当前单一任务的适配器目录。 |
| `--generation-lora` | 生成适配器目录，用于 `generate` 或 `both`。 |
| `--embedding-lora` | 向量适配器目录，用于 `embed` 或 `both`。 |
| `--prompt` | 文本输入；与 `--image` 一起使用时，文本放在图像之后。 |
| `--image` | 本地图像路径，可重复指定。 |
| `--content-json` | 为 Generate / Embed 提供有序图文输入；文件包含非空 `content` 数组，与 `--prompt`、`--image` 互斥。 |
| `--decision-json` | Decision 的请求 JSON 文件，使用该任务时必填。 |
| `--max-new-tokens` | 最多生成的 token 数，GPU 入口默认 `64`，范围 `1–512`。 |
| `--embedding-dim` | 输出向量维度，必须是底座支持的维度；命令行默认完整维度。 |
| `--local-files-only` | 仅使用本地文件或已有模型缓存。 |
| `--timeout` | 推理超时秒数，默认 `1200`，范围 `1–1800`。 |
| `--output` | 必填，结果 JSON 文件路径，必须是新文件。 |

使用 `--task both` 时，通过 `--generation-lora` 和 `--embedding-lora` 分别选择适配器，
未指定适配器的任务使用底座。`--lora` 不与 `both` 或这两个按任务命名的参数混用。
完整参数可通过 `python inference/infer.py --help` 查看。

`--content-json` 中，文本项格式为 `{"type": "text", "text": "..."}`，
图像项格式为 `{"type": "image", "path": "..."}`。图像相对路径以该 JSON 文件所在目录为基准；
`--image` 的相对路径则以当前工作目录为基准。

## 共享底座，按请求切换适配器

完成三类任务的训练，并设置上面的 `BASE`、`RUN` 后，可直接运行以下示例。
[AdapterRuntime](runtime.py) 只加载一次底座，将三个适配器注册到同一个对象中。
每次调用通过 `lora` 选择已注册的适配器名称；`lora=None` 或省略该参数时使用原始底座。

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

`load_adapter(path, name=..., task=...)` 的 `path` 是适配器目录，`name` 是当前进程内自定义的唯一名称，
`task` 是适配器对应的任务。推理调用中的 `lora` 使用这个名称，而不是目录路径。
只使用部分任务时，可以只加载相应的适配器；同一任务的多个适配器也可以用不同名称注册，再按请求选择。

| 接口 | 用法与返回值 |
| --- | --- |
| `load_adapter(path, name=..., task=...)` | 加载并注册适配器；`task` 使用 `generate`、`embed` 或 `decision`，也支持 `generation`、`embedding`、`jev` 别名。 |
| `generate(content, max_new_tokens=64, lora=None)` | 输入有序图文列表；返回字典中的 `text` 是生成文本。 |
| `embed(content, dims=None, lora=None)` | 输入有序图文列表；返回 `embeddings` 字典。`dims` 接收支持的维度列表，省略时返回底座支持的全部 MRL 维度。 |
| `decide(request, images=(), lora=None)` | 输入决策请求和可选本地图像路径列表；返回字典中的 `answers` 是决策结果。 |

Python 返回值直接是任务结果，例如 `model.generate(...)["text"]`；
命令行输出 JSON 则在外层增加 `generation`、`embedding` 或 `decision` 键，
加载适配器时另含记录任务与适配器路径的 `adapters` 字段。

适配器的任务必须与调用的方法一致。即使前一个请求启用了 LoRA，下一次传入 `lora=None`
仍会使用原始底座，无需合并或重新加载权重。共享同一对象的请求会在锁内依次执行；
复用底座时，所有推理调用都通过该 `AdapterRuntime` 对象完成。
