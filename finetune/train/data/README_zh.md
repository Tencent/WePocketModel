# WePM 微调示例数据

[English](README.md) | 简体中文

本目录保存[训练指南](../README_zh.md)使用的 20 条示例数据。
数据全部来自 **RSITMD**（Remote Sensing Image-Text Match Dataset）：20 张遥感图像及其原始描述，
按 WePM 微调所需的三种 JSONL 格式重新组织。该数据用于说明文件结构与跑通各任务，
不用于衡量模型效果；训练实际适配器请使用自己的数据。

## 文件说明

| 文件 | 行数 | `--task` | 内容 |
| --- | ---: | --- | --- |
| [embed.jsonl](embed.jsonl) | 20 | `embed` | 文搜图：描述作为 `query`，配对图像作为正样本 |
| [generate.jsonl](generate.jsonl) | 20 | `generate` | 图像描述生成 |
| [decision.jsonl](decision.jsonl) | 20 | `decision` | 场景分类，14 个类别之一 |
| [decision_request.json](decision_request.json) | — | `decision` | 请求模板，内容内联在每条 `decision.jsonl` 中 |
| [images/](images/) | 20 | — | 三个任务共用的 PNG 图像 |

图像命名为 `<类别>_<编号>.png`，例如 `boat_467.png`；编号是 RSITMD 原始图像 ID，
便于回溯到源数据集。

示例覆盖 14 个场景类别：`bareland`、`baseballfield`、`boat`、`bridge`、`center`、`church`、
`commercial`、`desert`、`meadow`、`sparseresidential`、`square`、`stadium`、`storagetanks` 和
`viaduct`。

## 通用规则

- 使用 UTF-8 JSONL，每行一个完整 JSON 对象；空行会被跳过，但每个文件至少要有一条样本。
- 图像路径可以是绝对路径，也可以相对 **JSONL 文件所在目录**，因此
  `images/boat_467.png` 会解析为 `finetune/train/data/images/boat_467.png`。
- 任何接受文本或图文内容的位置，都可以直接写字符串（等价于单个文本项）；图文内容
  按顺序写为 `{"type": "text", "text": "..."}` 与 `{"type": "image", "path": "..."}` 的列表。
- 校验严格且立即失败：遇到第一条非法样本时即以 `<文件>:<行号>: <原因>` 报错退出，
  不会进入 GPU 训练。

## Embed：检索

字段为 `query`（必填）、`positives`（必填且非空）和 `negatives`（可选）。
`positives` 与 `negatives` 都是**候选列表**，每个候选自身又是一个内容列表，所以内层方括号代表一个候选：

```json
{
  "query": "Two white boats were floating quietly on the water.",
  "positives": [
    [{"type": "image", "path": "images/boat_467.png"}]
  ]
}
```

示例数据仅使用批内负样本，因此没有 `negatives`。一条查询对应多张图像时，
在外层列表再加一个内层候选；需要显式控制负样本时，把非匹配候选放入 `negatives`。
同一候选项不能同时作为该查询的正样本和负样本。
同一微批次内其他查询的候选，只要没有被当前查询标为正样本，就会被当作负样本，
因此应完整标注已知正样本。使用 `--batch-size 1` 时必须提供显式 `negatives`，
否则该查询没有可对比的非正样本候选。

## Generate：描述生成

字段为 `content`（必填）和 `answer`（必填且非空）。`content` 是推理时模型可见的输入，
`answer` 是目标回答：

```json
{
  "content": [
    {"type": "image", "path": "images/boat_467.png"},
    {"type": "text", "text": "Describe this aerial image."}
  ],
  "answer": "Two white boats were floating quietly on the water."
}
```

损失只计算回答 token 和结束 token，提示词 token 不计入监督。纯文本任务可直接将
`content` 写为问题字符串。

## Decision / JEV：场景分类

字段为 `request`（必填）、`label` 与 `target` 二者之一（必填），以及可选的本地图像 `images`。
`request` 沿用推理请求的 `state` 和 `questions.q` 结构，`label` 必须取自该问题的候选 ID：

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

为便于阅读，上面的 `criteria` 只保留两个候选，实际文件列出全部 14 个。
若使用软标签，去掉 `label`，改用 `target` 覆盖**全部**候选 ID 且概率在 `[0, 1]` 内、总和为 1，
例如 `{"boat": 0.9, "bridge": 0.1}`。`decision_request.json` 是请求模板：推理时通过
`--decision-json` 读取，而每条训练样本都内联了一份，训练过程不会解析该文件，
样本被单独移动时仍然自洽。

本地图像最多 8 张；若图像已由 `request.images` 携带，则不要再填写顶层 `images`，
两种方式互斥。

## 使用示例数据

按任务将 `--data` 指向对应文件；完成[训练指南](../README_zh.md)中的环境安装后，
在仓库根目录执行：

```bash
bash finetune/train/scripts/generate.sh \
  --model "$BASE" --data finetune/train/data/generate.jsonl \
  --output "$RUN/generate" --batch-size 1

bash finetune/train/scripts/embed.sh \
  --model "$BASE" --data finetune/train/data/embed.jsonl \
  --output "$RUN/embed" --epochs 3 --batch-size 4

bash finetune/train/scripts/decision.sh \
  --model "$BASE" --data finetune/train/data/decision.jsonl \
  --output "$RUN/decision" --batch-size 1
```

使用自己的数据时，复制最接近的文件、保留字段名，并替换图像路径即可。

## 许可与引用

图像与描述来自 RSITMD，仅用于示例演示，仍受原始数据集条款约束；
在再次分发或用于正式实验前，请先确认 RSITMD 的发布协议。若使用该数据，请引用原论文：

```bibtex
@article{yuan2022exploring,
  title = {Exploring a fine-grained multiscale method for cross-modal remote sensing image retrieval},
  author = {Yuan, Zhiqiang and Zhang, Wenkai and Fu, Kun and Li, Xuan and Deng, Chenguang and Wang, Hongqing and Sun, Xian},
  journal = {arXiv preprint arXiv:2204.09868},
  year = {2022}
}
```
