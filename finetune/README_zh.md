# WePM 微调

[English](README.md) | 简体中文

基于 verl 和 PEFT，为 WePM 的 **generate（生成）**、**embed（向量表示）** 和
**decision（JEV 决策）** 任务提供后训练代码。底座权重需单独获取，训练仅导出 LoRA 适配器。

## 为什么使用 LoRA

LoRA 保持底座权重冻结，让不同任务共享同一个底座。每次推理请求均可选择对应任务的适配器，
或直接使用原始底座，无需合并权重。

## 目录结构

```text
finetune/
├── train/
│   ├── configs/       # generate.json、embed.json、decision.json
│   ├── data/
│   │   ├── generate.jsonl
│   │   ├── embed.jsonl
│   │   ├── decision.jsonl
│   │   └── rsitmd/
│   │       ├── train.jsonl    # 500 条训练图文对
│   │       ├── test.jsonl     # 100 张测试图像
│   │       └── images/       # 遥感图像
│   ├── scripts/       # generate.sh、embed.sh、decision.sh
│   ├── __main__.py    # 训练入口
│   ├── dataset.py     # JSONL 数据加载
│   ├── model.py       # 各任务的原生损失
│   ├── engine.py      # verl FSDP2 训练
│   └── adapters.py    # LoRA 配置与导出
├── infer/
│   ├── __main__.py           # 推理入口
│   ├── runtime.py            # 按请求选择适配器
│   ├── retrieval.py          # 检索评测
│   └── compare_retrieval.py  # 生成对比报告
├── tests/
├── requirements.txt
├── README.md
└── README_zh.md
```

## 训练

使用 Python 3.10、支持 BF16 的 NVIDIA GPU，以及完整的 Transformers 格式
WePM 1.0 2B/4B 权重。以下命令均在仓库根目录执行。

```bash
python3.10 -m venv .venv-finetune
source .venv-finetune/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r finetune/requirements.txt
```

任务默认配置位于 [train/configs/](train/configs/)，命令行参数会覆盖对应配置。
**LoRA rank 默认为 16**，可通过 `--lora-rank 8` 等参数自定义。

使用四张 GPU 运行 RSITMD 遥感 Embedding 微调：

```bash
export BASE=/path/to/WePocketModel1.0-4B
export DATA=finetune/train/data/rsitmd
export RUN=finetune/outputs/rsitmd-demo

CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash finetune/train/scripts/embed.sh \
  --model "$BASE" --data "$DATA/train.jsonl" --output "$RUN/train" \
  --epochs 3 --batch-size 10 --save-every 13
```

使用自己的数据时替换 `--data`。生成和 JEV 任务分别使用同一脚本目录下的
`generate.sh` 和 `decision.sh`。每次训练应使用新的输出目录。
Embedding 数据未提供显式负样本时，每个 GPU 的微批次至少需要两张不同的候选图像。

完整训练参数如下。默认值以仓库自带的任务配置为准；上面的示例覆盖了训练轮数、批大小和保存间隔。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--task` | 必填；任务脚本自动指定 | `generate`、`embed` 或 `decision`；也支持别名 `generation`、`embedding`、`jev`。 |
| `--config` | `finetune/train/configs/<task>.json` | 任务 JSON 配置文件；显式传入的命令行参数优先。 |
| `--model` | 必填 | 公开的 WePM 模型 ID 或完整的本地权重目录。 |
| `--revision` | Hub 默认版本 | 指定 Hub 模型的分支、标签或提交版本。 |
| `--local-files-only` | 关闭 | 仅使用本地文件或缓存解析模型。 |
| `--data` | 必填 | 当前任务的训练 JSONL 文件。 |
| `--validation-data` | 不设置 | 可选的 JSONL 文件，用于训练结束后计算验证损失。 |
| `--output` | 必填 | 新的训练输出目录；目录已存在时会报错。 |
| `--lora-rank` | `16` | LoRA 的秩，必须为正整数；续训时若未指定，则读取已保存适配器的 rank。 |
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
| `--save-every` | `100` | 每隔多少次优化器更新保存检查点；最后一步也会保存。 |
| `--resume` | 不设置 | 从本训练代码生成的完整 `checkpoints/step-XXXXXX` 目录续训；要求数据、底座、训练配置及 GPU 进程数保持一致。 |
| `--temperature` | `0.05` | Embedding 对比损失的温度参数。 |
| `--embedding-dims` | 底座完整向量维度 | Embedding 损失使用的 MRL 维度，多个维度用逗号分隔，且必须在底座支持的范围内。 |
| `--seed` | `42` | 随机种子及数据打乱种子。 |
| `--no-gradient-checkpointing` | 关闭 | 禁用默认开启的梯度检查点。 |
| `-h`、`--help` | — | 显示命令行帮助并退出。 |

任务脚本的 GPU 启动环境变量：

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES` | 所有可用 GPU | 指定可见 GPU，例如 `0,1,2,3`。 |
| `NPROC_PER_NODE` | `1` | 本机 GPU 工作进程数，设置为本次使用的 GPU 数量。 |

## 使用适配器推理

```bash
python -m finetune.infer --model "$BASE" --task embed \
  --lora "$RUN/train/adapter" --prompt "A port with cargo ships." \
  --output "$RUN/example.json"
```

不传 `--lora` 即使用原始底座。其他任务选择 `generate` 或 `decision`；
JEV 通过 `--decision-json` 传入推理请求文件。
对于常驻内存的同一模型，[AdapterRuntime](infer/runtime.py) 支持在每次调用时选择已加载的适配器；
`lora=None` 表示使用原始底座。

## 示例数据

每行一个 JSON 对象，图像路径相对于 JSONL 文件所在目录解析。

| 任务 | 字段 | 示例 |
| --- | --- | --- |
| Generate | `content`、`answer` | [generate.jsonl](train/data/generate.jsonl) |
| Embed | `query`、`positives`，可选 `negatives` | [embed.jsonl](train/data/embed.jsonl) |
| Decision / JEV | `request`、`label` 或 `target` | [decision.jsonl](train/data/decision.jsonl) |

可直接使用的 [RSITMD 遥感 demo](train/data/rsitmd/README.md) 包含 **500 条训练图文对和 100 张测试图像**，
不设置验证集。每张测试图保留五条原始描述，训练与测试图像组相互隔离。
图像和标注均已放在 `train/data/rsitmd/` 下，无需数据生成器。

## 效果验证

RSITMD demo 使用 500 条训练图文对。三组模型均在相同的 100 张测试图像和
472 条去重后的文本查询上评测。以下为文本检索图像的 Recall（%）：

| 模型 | R@1 | R@5 | R@10 |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B（生成模型基线） | 0.85 | 5.72 | 10.38 |
| WePM 1.0 4B | 19.49 | 51.91 | 69.70 |
| WePM 1.0 4B + LoRA | **43.22** | **80.30** | **88.77** |

在该 demo 子集上，LoRA 将 WePM 的 R@1 从 **19.49% 提升至 43.22%**，
提升 **23.73 个百分点**，展示了任务微调对遥感检索效果的改善。
