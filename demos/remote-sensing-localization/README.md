<h1 align="center">Remote-Sensing Semantic Localization Demo</h1>

<p align="center"><sub><a href="README_zh.md">中文</a> · English</sub></p>

A locally deployed remote-sensing localization demo. Upload an aerial image and describe a target in one sentence; WePM extracts the search query and generates a localization heatmap. The interface lets you switch between the base model and a remote-sensing LoRA, and view the original image, heatmap and overlay.

<div align="center">
  <img src="docs/bridge-localization.jpg" alt="Full remote-sensing localization interface" width="720">
</div>

## Use Case and WePM Capabilities

- Generation: extract search keywords from instructions such as “Find the bridge”.
- Retrieval: locate targets in aerial imagery using image–text similarity.
- Task adaptation: enable a LoRA trained on remote-sensing image–text pairs in the interface; see the [fine-tuning guide](../../finetune/train/README.md) for training instructions.

## WePM Model Version

Uses [WePM 1.0 2B](../../README.md#model-weights) (Transformers) with its remote-sensing LoRA adapter.

Verified on CPU with Ubuntu 22.04 and Python 3.10.

## Installation and Running

Run the following commands from the repository root. Dependencies are provided in `finetune/requirements.txt`:

```bash
python3.10 -m venv .venv-finetune
source .venv-finetune/bin/activate
python -m pip install --upgrade pip
python -m pip install -r finetune/requirements.txt
```

Replace `BASE` and `LORA` with your local model and adapter directories, then start:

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

## Usage

1. Click **Use example image**, or upload your own aerial image.
2. Enter an instruction such as **Find the bridge**.
3. Select **RS LoRA** or **Base model**, then click **Start localization**.
4. Switch between **Overlay**, **Heatmap** and **Original**, and click **Download heatmap** to save the heatmap.

## Sample Data and Expected Output

A bridge scene is included for a quick example:

| Sample image | Instruction | Expected result |
| --- | --- | --- |
| [assets/bridge.jpg](assets/bridge.jpg) | Find the bridge | Warm colors around the bridge in the heatmap |

Colors indicate relative semantic similarity within the current image.

## External Services and Network Dependencies

Dependency installation and model downloads require network access. With local model weights, an adapter and an image ready, inference runs locally.
