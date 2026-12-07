# 遥感语义定位

[English](README.md)

上传遥感大图，输入“帮我找到桥”，即可查看目标位置的热力图。示例中的 LoRA 使用遥感图文对训练，训练方法见[微调指南](../../finetune/train/README_zh.md)。

![完整界面与桥梁定位结果](docs/bridge-localization.jpg)

## 安装

在仓库根目录执行：

```bash
python3.10 -m venv .venv-finetune
source .venv-finetune/bin/activate
python -m pip install --upgrade pip
python -m pip install -r finetune/requirements.txt
```

## 启动

准备 [WePM 1.0 2B 权重](../../README_zh.md)和对应的 LoRA 适配器，将下方 `BASE` 和 `LORA` 替换为本地目录。以下命令使用 CPU 启动，并载入示例图片：

```bash
export BASE=/path/to/WePocketModel1.0-2B
export LORA=/path/to/rsitmd-2b-adapter

OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
  python demos/remote-sensing-localization/app.py \
  --model "$BASE" --lora "$LORA" --device cpu \
  --example demos/remote-sensing-localization/assets/bridge.jpg \
  --output "$HOME/wepm-localization-runs/demo" --port 8770
```

浏览器打开 [http://127.0.0.1:8770](http://127.0.0.1:8770)。如果服务运行在远程服务器，先在自己的电脑上转发端口：

```bash
ssh -N -L 8770:127.0.0.1:8770 your-server
```

## 使用

1. 点击 **Use example image**，或上传自己的遥感图片。
2. 输入“帮我找到桥”或 **Find the bridge** 等指令。
3. 选择 **RS LoRA** 或 **Base model**，点击 **Start localization**。
4. 切换 **Overlay**、**Heatmap**、**Original** 查看结果，点击 **Download heatmap** 下载热力图。

颜色表示当前图内的相对语义相似度。
