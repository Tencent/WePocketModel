<h1 align="center">胸片助手 Demo</h1>

<p align="center"><sub>中文 · <a href="README.md">English</a></sub></p>

基于 WePM 1.0 2B 和 MLX，在 Mac 本地分析胸片。上传图片或选择示例后，JEV 从预设的胸片分类候选中选出最匹配项，再通过对话解读结果、补充症状。

<div align="center">
  <img src="docs/screenshot.jpg" alt="胸片、选中的分类项和后续对话" width="800">
</div>

## WePM 如何完成问答

```text
上传胸片
    ↓ Decision / JEV · 胸片 LoRA
一次 choice 请求，从预设候选中分类
    ↓
展示最匹配项
    ↓ Generation · 原始底座
继续对话
```

图像分类使用胸片 Decision LoRA。展开 **Model options**，**Chest model** 使用适配器，**General model** 使用原始底座。结果说明对应 JEV 的实际输出，后续症状问答由原始底座完成。分类前无需输入问题或提取关键词。

预设候选项来自 ChestMNIST 的 14 个病种或影像表现：肺不张、心脏增大、胸腔积液、浸润影、肿块、结节、肺炎、气胸、实变、水肿、肺气肿、纤维化、胸膜增厚和疝，并增加 **No listed finding（未见候选异常）**，承接没有异常标签的图像。一次原生 JEV `choice` 请求返回这 15 类的分布，页面展示最高分项。后续问答支持中文和英文。

## 模型与环境

- 模型：[tencent/WePocketModel1.0-2B-MLX](https://huggingface.co/tencent/WePocketModel1.0-2B-MLX)，BF16。
- 已在 macOS 26.7.1、Apple M3 Pro、36 GB 统一内存和 Python 3.12 环境验证。
- 底座约 4.5 GB，rank-16 LoRA 约 64 MiB；权重均放在仓库外。

## 安装与启动

从仓库根目录执行：

```bash
cd demos/pneumonia-assistant
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

export WEPM_MODEL_DIR="$HOME/.cache/wepm/WePocketModel1.0-2B-MLX"
.venv/bin/hf download tencent/WePocketModel1.0-2B-MLX \
  --local-dir "$WEPM_MODEL_DIR"

./run.sh
```

下载完整模型，包括 `runtime/`。以上命令使用原始底座启动。使用已训练的胸片 `choice` LoRA 时，先设置适配器目录再启动：

```bash
export WEPM_LORA_DIR=/path/to/medical-chest-choice-2b
./run.sh
```

LoRA 目录包含 `adapter_config.json`、`adapter_model.safetensors` 和 `wepm_adapter.json`，适配器权重不随代码提供。

打开 [http://127.0.0.1:8774](http://127.0.0.1:8774)。首次请求会加载模型。只用底座时，取消设置 `WEPM_LORA_DIR` 后启动；按 `Ctrl+C` 停止服务。

## 使用

1. 上传 JPG、PNG、WebP 胸片，或选择一张示例图片。
2. 页面自动分析图片，在 **Top match** 中展示选中的分类项；展开 **All categories** 可查看候选列表。
3. 在 **Continue the conversation** 中解读结果或描述症状。

更换图片或模型会开始新一轮分析和对话。图片以中心裁剪后的 224 × 224 分辨率输入模型。

## 数据与固定问题格式

胸片 LoRA 使用 PneumoniaMNIST 的 2,000 张训练图与 ChestMNIST 全部 78,468 张训练图。冻结底座，使用 verl + PEFT 训练 rank-16 适配器。

每张图对应一条 `choice` 训练样本。Chest 多标签图像将软标签概率均分给全部已标注的病种，全零标签对应 `no_finding`；PneumoniaMNIST 对应 `pneumonia` 或 `no_finding`。Chest 与肺炎的采样比例为 8:1，共 88,276 条（含肺炎重复采样），损失权重按候选项分布调整。

训练和推理共用 [question_template.json](question_template.json)，其中的 `conditions` 定义固定候选列表。以下是使用本地图像路径的标准训练记录示例：

```json
{
  "images": ["images/chest.png"],
  "request": {
    "state": "Review the provided frontal chest X-ray image.",
    "questions": {
      "q": {
        "type": "choice",
        "instructions": "Select the most likely finding in this chest X-ray from the candidate list. Select No listed finding when none of the listed findings is present.",
        "criteria": {
          "atelectasis": "Atelectasis",
          "cardiomegaly": "Cardiomegaly",
          "effusion": "Effusion",
          "infiltration": "Infiltration",
          "mass": "Mass",
          "nodule": "Nodule",
          "pneumonia": "Pneumonia",
          "pneumothorax": "Pneumothorax",
          "consolidation": "Consolidation",
          "edema": "Edema",
          "emphysema": "Emphysema",
          "fibrosis": "Fibrosis",
          "pleural thickening": "Pleural thickening",
          "hernia": "Hernia",
          "no_finding": "No listed finding"
        }
      }
    }
  },
  "label": "pneumonia"
}
```

多标签图像将 `label` 替换为 `target`，覆盖全部 15 个候选 ID，概率之和为 1。推理选择分数最高的候选项，这些分类分数不代表临床患病概率。

## 文件与配置

```text
pneumonia-assistant/
├── app.py / index.html   # 上传 → 分析 → 对话
├── engine.py             # 每张图一次 JEV choice 请求
├── prompts.py            # 固定请求和后续问答
├── question_template.json # 候选列表与训练问题格式
├── mlx_backend.py        # 共享 MLX 底座与 LoRA 切换
├── prepare_data.py       # 肺炎数据准备
├── evaluate.py           # 肺炎 one-vs-rest 评估
├── assets/               # 四张胸片示例
├── docs/                 # 页面截图
├── requirements.txt
└── run.sh
```

`PORT=8775 ./run.sh` 可更换端口；`WEPM_OUTPUT_DIR` 可指定本地图像与对话目录。默认连续 30 分钟无操作后退出，`./run.sh --idle-timeout 7200` 可延长至两小时。

## 数据引用

示例来自 Jiancheng Yang 等人发布的 [MedMNIST](https://medmnist.com/)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。四张图均取自验证集，来源与索引记录在 [assets/sources.json](assets/sources.json)。本 Demo 用于研究展示，模型回答不代表医疗诊断。准备好模型后，图像、推理和对话均留在本机。
