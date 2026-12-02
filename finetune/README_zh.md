# WePM 微调

[English](README.md) | 简体中文

WePM 微调支持 **生成（Generate）**、**检索（Embed）** 和 **决策（Decision / JEV）** 三类任务。
这里提供示例数据、训练命令和推理示例，帮助你完成从数据准备、LoRA 微调到适配器使用的完整流程。

## 功能说明

WePM 可以完成生成、检索和决策等任务，共享同一个基座模型。在针对单一任务进行微调时，
为防止基座参数的更新可能导致其他任务的能力退化，可以采用LoRA微调。在冻结底座权重的基础上，仅训练任务专用的低秩增量矩阵。推理时，按需启用对应任务的LoRA 适配器；执行其他任务时，
可使用原始底座或切换到各自的适配器，从而保留底座原有能力，并支持不同任务的独立定制。

<p align="center">
  <img src="../assert/wepm_finetune.png" width="1000" alt="WePM 微调：冻结共享底座，按任务训练可选 LoRA 适配器，并在推理时按请求切换">
</p>

三类任务之间互相独立，不需要全部微调。只需针对关心的那一类任务训练对应的 LoRA；
也可以分别训练多个。没有适配器的任务继续使用原始底座。

## 目录结构

```text
finetune/
├── train/
│   ├── configs/      # 任务默认配置
│   ├── data/         # 示例数据
│   ├── scripts/      # 各任务启动脚本
│   ├── __main__.py    # 训练入口
│   ├── dataset.py     # JSONL 数据加载
│   ├── model.py       # 各任务的原生损失
│   ├── engine.py      # verl FSDP2 训练
│   ├── adapters.py    # LoRA 配置与导出
│   ├── README.md
│   └── README_zh.md
├── infer/
│   ├── runtime.py     # 按请求选择适配器
│   ├── README.md
│   └── README_zh.md
├── requirements.txt
├── README.md
└── README_zh.md
```

训练目录的详细结构见 [train/README_zh.md](train/README_zh.md)。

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

先将 `BASE` 替换为本地权重目录，设置本次运行的输出目录；每次重新训练使用新的 `RUN`：

```bash
export BASE=/path/to/WePocketModel1.0-4B
export RUN=finetune/outputs/demo
```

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
  --output "$RUN/embed" \
  --epochs 3 --batch-size 4
```

**Decision / JEV（决策，四卡）：**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash finetune/train/scripts/decision.sh \
  --model "$BASE" --data finetune/train/data/decision.jsonl \
  --output "$RUN/decision" --epochs 1 --batch-size 1
```

完整训练参数和 GPU 启动设置见[训练参数说明](train/README_zh.md#训练参数)。

## 使用Adapter推理

推理入口 `python inference/infer.py`：传入 `--lora` 加载对应任务的适配器，不传则使用原始底座。
下列示例沿用上面的 `BASE` 和 `RUN`，加载各任务训练得到的适配器。结果保存到 `--output` 指定的 JSON 文件。

**Generate：**

```bash
python inference/infer.py --model "$BASE" --task generate \
  --lora "$RUN/generate/adapter" \
  --image finetune/train/data/images/boat_467.png \
  --prompt "Describe this aerial image." \
  --max-new-tokens 64 --output "$RUN/generate/result.json"
```

**Embed：**

```bash
python inference/infer.py --model "$BASE" --task embed \
  --lora "$RUN/embed/adapter" --prompt "Two white boats were floating quietly on the water." \
  --output "$RUN/embed/result.json"
```

**Decision / JEV：**

```bash
python inference/infer.py --model "$BASE" --task decision \
  --lora "$RUN/decision/adapter" \
  --decision-json finetune/train/data/decision_request.json \
  --image finetune/train/data/images/boat_467.png \
  --output "$RUN/decision/result.json"
```

重复运行推理时，请更换 `--output` 文件名。

详细参数、输入输出说明及[共享底座，按请求切换适配器](infer/README_zh.md#共享底座按请求切换适配器)
的完整示例见[推理指南](infer/README_zh.md)。

## 示例数据

 遥感 demo 包含 **20 张训练图像和 20 条原始描述**，可针对生成，检索以及决策等任务进行微调

| 任务 | 字段 | 示例 |
| --- | --- | --- |
| Generate | `content`、`answer` | [generate.jsonl](train/data/generate.jsonl) |
| Embed | `query`、`positives`，可选 `negatives` | [embed.jsonl](train/data/embed.jsonl) |
| Decision / JEV | `request`、`label` 或 `target`，可选 `images` | [decision.jsonl](train/data/decision.jsonl) |

字段格式、图像路径规则和 RSITMD 引用说明见[数据说明](train/data/README_zh.md)。


## 效果验证

以遥感demo数据中的**文本检索图像**任务为例，展示 LoRA 微调前后的效果。

- **LoRA 训练**：冻结 WePM 1.0 4B 底座，仅更新 Embed 任务的 LoRA 参数。
  以描述为查询、对应图像为正样本，同一 batch 内其他非正样本图像作为负样本，使用对比学习损失训练。
- **对比方式**：比较未微调的 Qwen3.5-4B、原始 WePM 1.0 4B，以及加载上述 LoRA 的 WePM。

| 模型 | R@1 | R@5 | R@10 |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B | 2.13 | 11.91 | 22.55 |
| WePM 1.0 4B | 28.94 | 70.64 | 83.40 |
| WePM 1.0 4B + LoRA | **42.55** | **83.40** | **95.32** |

在该 demo 子集上，LoRA 将 WePM 的 R@1 从 **28.94% 提升至 42.55%**，
提升 **13.62 个百分点**。
