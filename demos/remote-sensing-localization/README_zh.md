# 遥感语义定位

[English](README.md) | 简体中文

上传高分辨率遥感图像，输入 **“帮我找到桥”**，由 WePM 提取检索词，计算重叠图块与文本的向量相似度，并融合为热力图。关键词生成使用原始底座；检索可选择原始底座或任务专用的 Embed LoRA，共享同一个常驻模型。

![完整英文界面与桥梁定位结果](docs/bridge-localization.jpg)

截图展示此前保存的 WePM 1.0 2B + RSITMD Embed LoRA CPU 运行结果，原始指令为“帮我找到桥”。英文 README 提供完整的 2B CPU 启动命令。

## 安装

所有命令从仓库根目录执行。Demo 复用现有 Transformers 推理和 PEFT 适配器功能，无需额外 Web 框架。目前不支持 GGUF、MLX 的适配器推理。

```bash
python3.10 -m venv .venv-finetune
source .venv-finetune/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r finetune/requirements.txt

export BASE=/path/to/WePocketModel1.0-4B
export RUN="$HOME/wepm-localization-runs/run-001"
```

准备完整的 Transformers 格式 [WePM 权重](../../README_zh.md)。已验证环境为 Ubuntu 22.04、Python 3.10.18、PyTorch 2.10.0 / CUDA 12.8、Transformers 5.3.0 和 PEFT 0.18.1。4B 流程使用 8 张 A100 40 GB 训练、单张 A100 40 GB 进行 BF16 推理；也可通过 `--device cpu` 使用 CPU，速度较慢。

安装依赖和下载模型、数据需要网络。准备好本地权重、适配器和图像后，推理全部在本地完成，不调用外部模型 API。可设置 `HF_HUB_OFFLINE=1` 禁用 Hub 下载。

## 训练 Embed LoRA

从 [RSITMD 项目](https://github.com/xiaoyuan1996/AMFMN/tree/master/RSITMD) 获取 `RSITMD.zip`。本独立演示使用全部 **4,743 张图像和 23,715 条描述，包括原始 train/test 划分**。转换时保留每条描述；相同描述对应的所有图像都标为正样本，同一 batch 内其他非正样本图像作为负样本。

```bash
python demos/remote-sensing-localization/prepare_rsitmd.py \
  --zip /path/to/RSITMD.zip --output "$RUN/data"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 \
  bash finetune/train/scripts/embed.sh \
  --model "$BASE" --data "$RUN/data/embed.jsonl" \
  --output "$RUN/train" --epochs 1 --batch-size 8 \
  --lora-rank 16 --lr 1e-4 --temperature 0.05

export LORA="$RUN/train/adapter"
```

底座参数保持冻结，使用现有 verl FSDP2 流程训练，仅保存适配器。`--lora-rank` 可自行设置，默认值为 16；`--batch-size` 是每张卡的批量大小。数据转换和训练输出目录须使用新路径。其他卡数和参数见[训练指南](../../finetune/train/README_zh.md)。如果已有训练完成的适配器，直接将 `LORA` 指向该目录即可，无需重复训练。代码仓库不提供适配器权重。

## 打开浏览器界面

目录内提供一张 3000 × 3000 的桥梁场景图 [`assets/bridge.jpg`](assets/bridge.jpg)，通过 `--example` 预加载，也可以在页面中上传自己的图像。

`LORA` 指向仓库外的适配器目录，包含 `adapter_model.safetensors`、`adapter_config.json` 和 `wepm_adapter.json`；可以使用上一节的训练结果，也可以指定已有适配器。模型权重、LoRA、训练数据和运行输出均单独保存在仓库外。

```bash
# 已有适配器时设置；若刚执行上一节训练，保留已有的 LORA 即可。
export LORA="${LORA:-/path/to/rsitmd-4b-adapter}"
export IMAGE=demos/remote-sensing-localization/assets/bridge.jpg

CUDA_VISIBLE_DEVICES=0 python demos/remote-sensing-localization/app.py \
  --model "$BASE" --lora "$LORA" --example "$IMAGE" \
  --output "$RUN/demo" --port 8770
```

打开 `http://127.0.0.1:8770`。若模型运行在服务器，先在自己电脑上建立端口转发，再打开同一地址：

```bash
ssh -N -L 8770:127.0.0.1:8770 your-server
```

1. 上传自己的 JPEG、PNG、TIFF、WebP 图片，或使用通过 `--example` 自动载入的图像。
2. 输入“帮我找到桥”或“Find the bridge”等定位指令。
3. 选择 **RS LoRA** 或 **Base model**，点击 **Start localization**。
4. 查看检索词、英文描述、原图、热力图和叠加图；可下载热力图及图块坐标、余弦分数。

省略 `--example` 即自行上传图像；省略 `--lora` 时只使用底座。服务仅监听本机地址，默认闲置 30 分钟后退出，运行中的请求会先执行完毕。可通过 `--idle-timeout` 调整闲置时长，单位为秒。

以桥梁场景图和“帮我找到桥”为例，预期输出包括与桥相关的检索词、`a bridge` 等英文描述和融合后的热力图。3000 × 3000 图像在默认切块设置下产生 **699 个图块**。理想效果是在桥梁附近出现暖色区域；若小图只产生一个图块，热力图将为均匀颜色，仅适合快速检查流程。

### 从 4B 切换到 2B

将 `BASE` 改为 2B 底座，`LORA` 改为在该底座上训练的 Embed 适配器，然后重新运行相同启动命令，无需改代码。4B 适配器不能加载到 2B 底座上。界面会显示当前权重名称。

```bash
export BASE=/path/to/WePocketModel1.0-2B
export LORA=/path/to/2b-training/adapter
```

## 命令行定位

```bash
CUDA_VISIBLE_DEVICES=0 python demos/remote-sensing-localization/localize.py \
  --model "$BASE" --lora "$LORA" \
  --image "$IMAGE" --instruction "帮我找到桥" \
  --output "$RUN/bridge" --tile-sizes 256,512,768 --overlap 0.5
```

输出目录须使用新路径，包含 `original.png`（预览图）、`heatmap.png`、`overlay.png` 和 `result.json`。JSON 记录检索词、底座、适配器、原图尺寸、图块坐标和原始余弦分数。不传 `--lora` 即使用底座。

## 实现流程

- **Generate：** 从指令中提取目标词和简短的英文检索描述，保留用户要求的属性。此步骤始终禁用 Embed 适配器。
- **Embed：** 在原图分辨率下按 256、512、768 像素切块，重叠率为 50%，覆盖完整边缘。图块与文本启用相同的适配器选择，使用模型完整维度的归一化向量。
- **可视化：** 在预览网格上平均重叠图块的分数，将当前图内的分数范围映射为蓝、青、黄、红，并叠加原图。预览最长边为 2048 像素；JSON 中的坐标对应经过 EXIF 方向校正的完整原图。

最近一张图的图块向量会缓存，用于重复检索；更换图片、切块设置或适配器选择会重新编码。颜色表示当前图内的相对语义相似度。

编码时将等长图块序列组成 batch 送入语言骨干，保留 WePM 原有的逐图预处理和各图块独立的位置编码。两个启动入口均支持 `--tile-batch-size`（默认 8）；可设为 16 增大批量，或设为 1 降低显存占用。首次检索需要编码所有图块，同一张图仅更换指令时会复用图块向量。

## 文件

```text
remote-sensing-localization/
├── app.py              # 本地 HTTP 服务及上传、推理接口
├── index.html          # 浏览器界面
├── localize.py         # WePM 检索与热力图融合
├── prepare_rsitmd.py   # 原始 RSITMD 压缩包转 Embed JSONL
├── assets/bridge.jpg   # 桥梁示例图
├── docs/bridge-localization.jpg  # 完整英文界面与实际运行结果
├── README.md
└── README_zh.md
```

Demo 代码采用仓库的 [Apache-2.0 许可证](../../LICENSE)。多尺度定位方法参考 [SemanticLocalizationMetrics](https://github.com/xiaoyuan1996/SemanticLocalizationMetrics)（代码采用 MIT 许可证），未复制或依赖其模型实现与权重。

本目录提交 Demo 代码、说明、示例图和文档截图。底座、LoRA、完整训练数据、日志及其他生成结果保存在仓库外，不随代码提交。
