# Remote-sensing semantic localization

[简体中文](README_zh.md)

Upload an aerial image and enter **“Find the bridge”** to view a heatmap of the target location. The demo's LoRA was trained on remote-sensing image–text pairs; see the [fine-tuning guide](../../finetune/train/README.md) for training instructions.

![Full interface with a bridge localization result](docs/bridge-localization.jpg)

## Install

Run from the repository root:

```bash
python3.10 -m venv .venv-finetune
source .venv-finetune/bin/activate
python -m pip install --upgrade pip
python -m pip install -r finetune/requirements.txt
```

## Start

Prepare the [WePM 1.0 2B checkpoint](../../README.md#model-weights) and its LoRA adapter, then replace `BASE` and `LORA` with their local directories. This command starts the demo on CPU and loads the example image:

```bash
export BASE=/path/to/WePocketModel1.0-2B
export LORA=/path/to/rsitmd-2b-adapter

OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
  python demos/remote-sensing-localization/app.py \
  --model "$BASE" --lora "$LORA" --device cpu \
  --example demos/remote-sensing-localization/assets/bridge.jpg \
  --output "$HOME/wepm-localization-runs/demo" --port 8770
```

Open [http://127.0.0.1:8770](http://127.0.0.1:8770) in your browser. If the service runs on a remote server, forward the port from your own computer first:

```bash
ssh -N -L 8770:127.0.0.1:8770 your-server
```

## Use

1. Click **Use example image**, or upload your own aerial image.
2. Enter an instruction such as **Find the bridge**.
3. Select **RS LoRA** or **Base model**, then click **Start localization**.
4. Switch between **Overlay**, **Heatmap** and **Original**, and click **Download heatmap** to save the heatmap.

Colors indicate relative semantic similarity within the current image.
