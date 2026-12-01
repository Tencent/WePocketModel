# WePM 训练

[English](README.md) | 简体中文

环境安装和三类任务的训练命令见[训练指南](../README_zh.md#训练)。所有命令均在仓库根目录执行。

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
│   └── images/              # 20 张共用训练图像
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
