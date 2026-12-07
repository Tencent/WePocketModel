<h1 align="center">遥感语义定位 Demo</h1>

<p align="center"><sub>中文 · <a href="README.md">English</a></sub></p>

基于 WePM 和 MLX，在 Apple Silicon Mac 本地运行的遥感定位 Demo。上传一张高分辨率遥感图像，用一句话描述目标，WePM 会提取检索词，对重叠图块进行编码，再将图文相似度转换为热力图。左侧选择图像、指令和检索模型，右侧查看叠加图、热力图或原图。

<div align="center">
  <img src="docs/bridge-localization.jpg" alt="遥感语义定位完整界面" width="720">
  <p><sub>示例：输入“Find the bridge”，在遥感图像中高亮桥梁区域。</sub></p>
</div>

## 应用场景与 WePM 能力

- **生成**：从自然语言指令中提取目标关键词，并生成英文检索描述。
- **检索**：使用 WePM 编码检索描述和图块，将相似度分数融合为热力图。
- **任务适配**：共享一个底座，在 **RS LoRA** 和 **Base model** 之间切换。关键词提取始终使用底座，所选适配器作用于文本和图像的向量编码。

遥感 Embed LoRA 使用 RSITMD 遥感图文对训练。自行训练适配器可参考[微调指南](../../finetune/train/README_zh.md)。

## WePM 模型版本

| 模型 | 仓库 | 权重大小 |
| --- | --- | --- |
| WePM 1.0 2B · MLX · BF16 | [tencent/WePocketModel1.0-2B-MLX](https://huggingface.co/tencent/WePocketModel1.0-2B-MLX) | 约 4.5 GB |

Demo 使用模型下载目录中自带的官方运行时，直接加载 PEFT 格式的 WePM 1.0 2B Embed 适配器，无需合并到底座。模型和适配器权重存放在代码仓库之外。

## 已验证的系统与硬件

- Apple M3 Pro Mac，36 GB 统一内存，macOS 26.7.1。
- Python 3.12，通过 MLX 在 Apple GPU 上推理。
- 模型约占 4.5 GB 磁盘空间，另需为 Python 环境和结果文件预留空间。

## 依赖

[`requirements.txt`](requirements.txt) 固定了官方模型运行时的依赖版本，包括 `mlx`、`mlx-vlm`、`transformers`、NumPy 和 Pillow。网页服务使用 Python 标准库。

## 安装与运行

### 1. 安装依赖

从仓库根目录执行：

```bash
cd demos/remote-sensing-localization
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 2. 下载模型

下载完整模型，包括其中的 `runtime/` 目录：

```bash
export WEPM_MODEL_DIR="$HOME/.cache/wepm/WePocketModel1.0-2B-MLX"
.venv/bin/hf download tencent/WePocketModel1.0-2B-MLX \
  --local-dir "$WEPM_MODEL_DIR"
```

### 3. 指定适配器并启动

将路径替换为已训练好的 **2B Embed LoRA** 目录，其中包含 `adapter_config.json`、`adapter_model.safetensors` 和 `wepm_adapter.json`：

```bash
export WEPM_LORA_DIR=/path/to/rsitmd-2b-adapter
./run.sh
```

浏览器打开 [http://127.0.0.1:8770](http://127.0.0.1:8770)。模型在首次定位时加载，后续请求复用已加载的模型。

仅使用底座时，可直接启动：

```bash
unset WEPM_LORA_DIR
./run.sh
```

此时界面自动选择 **Base model**。按 `Ctrl+C` 停止服务；连续 30 分钟没有定位或上传请求时，服务也会自动退出。

## 使用流程

1. 点击 **Use example image** 使用示例图片，或上传 JPG、PNG、TIFF、WebP 格式的遥感图像。
2. 输入 **Find the bridge** 或 **帮我找到桥** 等定位指令。
3. 选择 **RS LoRA** 或 **Base model**。配置了适配器后，每次请求均可选择使用哪一种。
4. 点击 **Start localization**，进度依次展示关键词提取和图块编码。
5. 在 **Overlay**、**Heatmap**、**Original** 间切换查看结果，左侧显示提取的目标和检索描述。
6. 点击 **Download heatmap** 保存热力图，或点击 **Tile scores** 查看结果 JSON。

**Tiling settings** 中默认使用 `256,512,768` 像素的图块，重叠率为 `0.5`。小图块适合较小目标，大图块提供更多上下文；提高重叠率会增加图块数量和编码时间。

仅修改指令后再次定位，会复用上一张图像的图块向量。更换图像、切块设置或检索模型后，会重新编码。

## 示例数据与预期输出

Demo 自带一张 3000 × 3000 的桥梁场景图像：

| 示例图片 | 指令 | 预期结果 |
| --- | --- | --- |
| [assets/bridge.jpg](assets/bridge.jpg) | Find the bridge | 热力图中桥梁附近呈现暖色区域 |

颜色表示当前图内的相对语义相似度。使用默认切块设置时，这张图像会产生 699 个图块，输出包括原图预览、热力图、叠加图和各图块的相似度分数。

## 数据与输出目录

默认从 `~/.cache/wepm/WePocketModel1.0-2B-MLX/` 读取模型，从 `WEPM_LORA_DIR` 读取适配器。上传图片和运行结果保存在 `~/wepm-localization-runs/`：

```text
wepm-localization-runs/
├── upload-<id>           # 上传的图片
└── <run-id>/
    ├── original.png     # 原图预览
    ├── heatmap.png      # 相似度热力图
    ├── overlay.png      # 热力图与原图的叠加结果
    └── result.json      # 目标、检索描述、图块坐标与分数
```

## 配置

`run.sh` 支持以下环境变量：

| 变量 | 默认值 | 用途 |
| --- | --- | --- |
| `WEPM_MODEL_DIR` | `~/.cache/wepm/WePocketModel1.0-2B-MLX` | 完整的本地 MLX 模型目录 |
| `WEPM_LORA_DIR` | 未设置 | 可选的 2B Embed LoRA 目录 |
| `WEPM_OUTPUT_DIR` | `~/wepm-localization-runs` | 上传图片和结果目录 |
| `PORT` | `8770` | 本地服务端口 |
| `PYTHON` | `.venv/bin/python` | Python 解释器 |

额外参数会传递给 `app.py`。例如，将每批图块数设为 4，并使用其他端口：

```bash
PORT=8771 ./run.sh --tile-batch-size 4
```

默认每批处理 `8` 个图块。执行 `.venv/bin/python app.py --help` 可查看全部启动参数。

## 外部服务与网络依赖

安装依赖和下载模型需要联网。模型和可选适配器准备好后，关键词提取、图块编码和热力图生成均在 Mac 本地完成，图像和结果保留在本机。
