<h1 align="center">遥感语义定位 Demo</h1>

<p align="center"><sub>中文 · <a href="README.md">English</a></sub></p>

本地部署的遥感语义定位 Demo。上传一张遥感大图，用一句话描述目标，WePM 会提取检索词并生成定位热力图。界面支持原始底座与遥感 LoRA 切换，可查看原图、热力图和叠加图。

<div align="center">
  <img src="docs/bridge-localization.jpg" alt="遥感语义定位完整界面" width="720">
</div>

## 使用场景与 WePM 能力

- 生成：从“帮我找到桥”等指令中提取检索关键词。
- 检索：根据图像与文本的相似度，在遥感大图中定位目标。
- 任务适配：使用遥感图文对训练的 LoRA，可在页面中按需启用；训练方式见[微调指南](../../finetune/train/README_zh.md)。

## WePM 权重版本

使用 [WePM 1.0 2B](../../README_zh.md)（Transformers）及对应的遥感 LoRA 适配器。

已在 Ubuntu 22.04、Python 3.10 的 CPU 环境运行。

## 安装与运行

以下命令从仓库根目录执行，依赖复用 `finetune/requirements.txt`：

```bash
python3.10 -m venv .venv-finetune
source .venv-finetune/bin/activate
python -m pip install --upgrade pip
python -m pip install -r finetune/requirements.txt
```

将 `BASE` 和 `LORA` 替换为本地模型与适配器目录，然后启动：

```bash
export BASE=/path/to/WePocketModel1.0-2B
export LORA=/path/to/rsitmd-2b-adapter

OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
  python demos/remote-sensing-localization/app.py \
  --model "$BASE" --lora "$LORA" --device cpu \
  --example demos/remote-sensing-localization/assets/bridge.jpg \
  --output "$HOME/wepm-localization-runs/demo" --port 8770
```

浏览器打开 [http://127.0.0.1:8770](http://127.0.0.1:8770)。若服务运行在远程服务器，先在自己的电脑上转发端口：

```bash
ssh -N -L 8770:127.0.0.1:8770 your-server
```

## 使用步骤

1. 点击 **Use example image**，或上传自己的遥感图片。
2. 输入“帮我找到桥”或 **Find the bridge** 等指令。
3. 选择 **RS LoRA** 或 **Base model**，点击 **Start localization**。
4. 切换 **Overlay**、**Heatmap**、**Original** 查看结果，点击 **Download heatmap** 下载热力图。

## 样例数据与预期输出

目录内提供一张桥梁场景图，可直接用于体验：

| 样例图片 | 定位指令 | 预期结果 |
| --- | --- | --- |
| [assets/bridge.jpg](assets/bridge.jpg) | 帮我找到桥 | 桥梁附近在热力图中呈现暖色区域 |

颜色表示当前图内的相对语义相似度。

## 外部服务与网络依赖

安装依赖和下载模型时需要网络；准备好本地模型、适配器和图片后，推理在本地完成。
