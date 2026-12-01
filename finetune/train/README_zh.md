# WePM 训练

[English](README.md) | 简体中文

本目录使用 verl FSDP2 和 PEFT，为 Generate、Embed 和 Decision / JEV 分别训练 LoRA 适配器。
底座权重保持冻结，包括视觉模块和任务头；默认在语言模型各层的线性模块上训练 LoRA 参数。
每次训练选择一个任务，产物可通过原始推理入口按需加载。

先按[环境安装说明](../README_zh.md#训练)准备 Python 3.10、支持 BF16 的 NVIDIA GPU 和
完整的 Transformers 格式 WePM 1.0 2B/4B 权重。以下所有命令均在仓库根目录执行。

## 目录结构

```text
train/
├── configs/
│   ├── generate.json         # 生成任务配置
│   ├── embed.json            # 检索任务配置
│   └── decision.json         # JEV 任务配置
├── data/
│   ├── generate.jsonl        # 20 条 RSITMD 图像描述生成样例
│   ├── embed.jsonl           # 20 条 RSITMD 文搜图样例
│   ├── decision.jsonl        # 20 条 RSITMD 场景分类样例
│   ├── decision_request.json # 场景分类推理请求
│   ├── images/              # 20 张共用训练图像
│   ├── README.md            # 示例数据格式与 RSITMD 引用说明
│   └── README_zh.md
├── scripts/
│   ├── generate.sh          # 启动生成任务训练
│   ├── embed.sh             # 启动检索任务训练
│   └── decision.sh          # 启动 JEV 任务训练
├── __init__.py
├── __main__.py              # 训练入口与参数解析
├── adapters.py              # LoRA 配置、校验与导出
├── dataset.py               # JSONL 加载与样本校验
├── engine.py                # verl FSDP2 训练
├── model.py                 # 各任务的训练损失
├── README.md
└── README_zh.md
```

## 开始训练

激活训练环境，指定底座和输出目录：

```bash
source .venv-finetune/bin/activate
export BASE=/path/to/WePocketModel1.0-4B
export RUN=finetune/outputs/demo
```

将 `BASE` 替换为实际模型目录。`--output` 指向的任务目录必须尚不存在；重复训练时更换 `RUN`
或任务输出目录。下面三个任务可以按需分别运行，共用同一份底座权重。

**Generate（生成，单卡）：**

```bash
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 \
  bash finetune/train/scripts/generate.sh \
  --model "$BASE" --data finetune/train/data/generate.jsonl \
  --output "$RUN/generate" --epochs 1 --batch-size 1
```

**Embed（检索，单卡）：**

```bash
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 \
  bash finetune/train/scripts/embed.sh \
  --model "$BASE" --data finetune/train/data/embed.jsonl \
  --output "$RUN/embed" --epochs 3 --batch-size 4
```

**Decision / JEV（决策，四卡）：**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash finetune/train/scripts/decision.sh \
  --model "$BASE" --data finetune/train/data/decision.jsonl \
  --output "$RUN/decision" --epochs 1 --batch-size 1
```

任务脚本会通过 `torchrun` 启动训练，并自动传入对应的 `--task`。
使用自己的数据时，将 `--data` 替换为符合下方格式的 JSONL 文件。

## 数据格式

训练文件使用 UTF-8 编码的 JSONL，每行是一个完整 JSON 对象。
以下 JSON 为便于阅读展开显示，保存为 JSONL 时需将每条样本写在一行。
图像可以使用绝对路径，也可以使用相对于 **JSONL 文件所在目录** 的路径。
例如，示例数据中的 `images/boat_467.png` 指向 `finetune/train/data/images/boat_467.png`。

文本内容可以直接写为字符串；图文内容使用有序列表，文本项为
`{"type": "text", "text": "..."}`，图像项为 `{"type": "image", "path": "..."}`。

### Generate：输入与目标回答

每条样本包含 `content` 和非空的 `answer`。示例见 [generate.jsonl](data/generate.jsonl)：

```json
{
  "content": [
    {"type": "image", "path": "images/boat_467.png"},
    {"type": "text", "text": "Describe this aerial image."}
  ],
  "answer": "Two white boats were floating quietly on the water."
}
```

`content` 是推理时可见的输入，`answer` 是希望模型学习的回答。
训练通过 teacher forcing 计算回答 token 和结束 token 的交叉熵损失，输入提示词不计入监督损失。
纯文本任务可直接将 `content` 写为问题字符串。

### Embed：查询与正负样本

每条样本包含 `query` 和非空的 `positives` 列表，也可以提供 `negatives` 列表。
示例见 [embed.jsonl](data/embed.jsonl)：

```json
{
  "query": "Two white boats were floating quietly on the water.",
  "positives": [
    [{"type": "image", "path": "images/boat_467.png"}]
  ]
}
```

`query` 和每个候选都可以是文本字符串或图文列表。
上例的 `positives` 外层是候选列表，内层是单个候选的图文内容；多个正样本作为多个候选加入外层列表。
显式负样本使用相同结构放入 `negatives`，同一个候选不能同时作为该查询的正样本和负样本。

训练使用 WePM 原生 Embed 向量计算对比损失：正样本拉近，候选中的非正样本拉远。
候选来自**当前 GPU、当前微批次**内所有样本的正负样本列表；其他查询的候选若未标为当前查询的正样本，
也会成为其负样本，因此准备数据时应完整标注已知正样本。

每条查询都需要至少一个非正样本候选。仅使用批内负样本时，每个微批次（包括末尾批次）都要有足够的不同候选；
`batch-size=1` 时应提供显式 `negatives`。增加 GPU 数量或梯度累积步数不会扩大当前微批次的候选集合。

### Decision / JEV：请求与决策标签

每条样本包含 `request`，以及 `label`、`target` 二者之一；图像路径放在可选的 `images` 列表中。
`request` 沿用推理时的 `state` 和 `questions.q` 结构。下面是简化为两个候选的 `choice` 示例：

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

`label` 是候选 ID，例如上面的 `boat`。若使用软标签，可将 `label` 替换为
`"target": {"boat": 0.9, "bridge": 0.1}`；`target` 必须覆盖全部候选，每个概率在 `[0, 1]` 内且总和为 1。
标签单独用于计算决策损失，不应放进模型可见的请求文本中。

完整场景分类 demo 见 [decision.jsonl](data/decision.jsonl)。本地图像最多 8 张；
若请求本身通过 `request.images` 携带图像，则不再同时填写顶层本地图像 `images`。

## LoRA 与配置文件

**LoRA rank 默认为 16**。通过 `--lora-rank` 可为本次训练设置不同的秩。
当 `lora_alpha` 未指定或配置为 `null` 时，使用 `2 * rank`；例如 rank 为 8 时，alpha 默认是 16。

每个任务默认读取 [configs/](configs/) 下的同名 JSON 文件。
配置文件包含 `task`、`lora_rank`、`lora_alpha`、`lora_dropout`、`target_modules`、`lr` 和 `epochs`
这七个字段；其他参数通过命令行设置。
例如，在仓库根目录创建 `embed-custom.json`：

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

使用该配置，并通过命令行将 rank 改为 8：

```bash
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 \
  bash finetune/train/scripts/embed.sh \
  --config embed-custom.json \
  --model "$BASE" --data finetune/train/data/embed.jsonl \
  --output "$RUN/embed-r8" --batch-size 4 --lora-rank 8
```

优先级为**显式命令行参数 > 所选任务配置**；其他参数使用下表中的命令行默认值。
`--config` 指定的任务必须与启动脚本一致，模块匹配模式只能选择语言模型层内的线性模块。
`--embedding-dims` 用于选择 Embed 损失训练的向量维度；多维度时对各维度的损失取平均，所有维度都必须由底座支持。

## 训练参数

默认值以仓库自带的[任务配置](configs/)为准；显式传入的命令行参数优先。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--task` | 必填；任务脚本自动指定 | `generate`、`embed` 或 `decision`；也支持别名 `generation`、`embedding`、`jev`。 |
| `--config` | `finetune/train/configs/<task>.json` | 任务 JSON 配置文件；显式传入的命令行参数优先。 |
| `--model` | 必填 | 公开的 WePM 模型 ID 或完整的本地权重目录。 |
| `--revision` | Hub 默认版本 | 指定 Hub 模型的分支、标签或提交版本。 |
| `--local-files-only` | 关闭 | 仅使用本地文件或缓存解析模型。 |
| `--data` | 必填 | 当前任务的训练 JSONL 文件。 |
| `--output` | 必填 | 新的训练输出目录；目录已存在时会报错。 |
| `--lora-rank` | `16` | LoRA 的秩，必须为正整数。 |
| `--lora-alpha` | `2 * rank` | LoRA 缩放参数，必须为正数。 |
| `--lora-dropout` | `0.0` | LoRA dropout 概率，范围为 `[0, 1)`。 |
| `--target-modules` | `model.language_model.layers.*` | 语言模型层中线性模块的名称匹配模式，多个模式用逗号分隔。 |
| `--epochs` | `1` | 训练轮数。 |
| `--batch-size` | `1` | 每张 GPU 每个微批次的样本数。 |
| `--gradient-accumulation` | `1` | 每次优化器更新前累积的微批次数。 |
| `--lr` | `1e-4` | 学习率。 |
| `--warmup-ratio` | `0.03` | 预热步数占计划优化器更新步数的比例，范围为 `[0, 1)`。 |
| `--max-length` | `2048` | token 数量上限，包含图像、槽位 token 及生成任务的目标文本；超长样本会报错。 |
| `--max-steps` | 不设置 | 优化器更新的总步数上限；提前停止训练，但不改变按完整训练轮数计算的学习率计划。 |
| `--temperature` | `0.05` | Embedding 对比损失的温度参数。 |
| `--embedding-dims` | 底座完整向量维度 | Embedding 损失使用的 MRL 维度，多个维度用逗号分隔，且必须在底座支持的范围内。 |
| `--seed` | `42` | 随机种子及数据打乱种子。 |
| `--no-gradient-checkpointing` | 关闭 | 禁用默认开启的梯度检查点。 |
| `-h`、`--help` | — | 显示命令行帮助并退出。 |

## GPU 启动设置

任务脚本的 GPU 启动环境变量：

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES` | 所有可用 GPU | 指定可见 GPU，例如 `0,1,2,3`。 |
| `NPROC_PER_NODE` | `1` | 本机 GPU 工作进程数，设置为本次使用的 GPU 数量。 |

脚本使用 `torchrun --standalone` 在单机上启动，每个工作进程使用一张 GPU。
单卡和多卡均使用 verl FSDP2；`--batch-size` 是每张 GPU 的微批次大小，
`--gradient-accumulation` 是每次优化器更新前累积的微批次数。

完整累积步的全局样本数为：

```text
batch-size × NPROC_PER_NODE × gradient-accumulation
```

最后不足一个完整累积步时，按实际样本数计算损失。对于只有 20 条数据且没有显式负样本的 Embed demo，
四卡训练可将每卡 batch size 设为 5，使每卡的 5 条样本组成一个完整微批次：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash finetune/train/scripts/embed.sh \
  --model "$BASE" --data finetune/train/data/embed.jsonl \
  --output "$RUN/embed-4gpu" --epochs 3 --batch-size 5
```

训练使用 BF16，默认启用梯度检查点。`--max-length` 包含图像 token、任务槽位及生成任务的回答 token；
超长输入会报错，需要调整数据或长度上限。

## 训练输出与推理

以 `--output "$RUN/embed"` 为例，训练完成后的目录为：

```text
embed/
├── run_config.json           # 本次训练实际采用的参数
├── metrics.jsonl             # 每个优化步骤的训练指标
└── adapter/
    ├── adapter_config.json   # LoRA 配置
    ├── adapter_model.safetensors
    └── wepm_adapter.json     # 任务、底座路径和 rank 等信息
```

`metrics.jsonl` 和终端会记录 `step`、训练 `loss`、`grad_norm`、`lr` 和累计用时 `seconds`。
训练结束时导出最终 LoRA；通过 `--max-steps` 提前结束时，也会导出当时的适配器。
`adapter/` 只保存适配器，推理仍需搭配训练时的同一底座。

例如，加载训练完成的 Embed 适配器：

```bash
python inference/infer.py --model "$BASE" --task embed \
  --lora "$RUN/embed/adapter" \
  --prompt "Two white boats were floating quietly on the water." \
  --output "$RUN/embed/result.json"
```

结果文件使用新的文件名。其他任务的命令和共享底座切换示例见[推理指南](../infer/README_zh.md)。
