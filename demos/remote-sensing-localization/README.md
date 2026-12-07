<h1 align="center">Remote-Sensing Semantic Localization Demo</h1>

<p align="center"><sub><a href="README_zh.md">中文</a> · English</sub></p>

A local remote-sensing localization demo for Apple Silicon Macs, powered by WePM and MLX. Upload a high-resolution aerial image and describe a target in one sentence. WePM extracts a search query, encodes overlapping image tiles, and turns image–text similarity into a heatmap. The left panel lets you choose the image, instruction and retrieval model; the right panel shows the overlay, heatmap or original image.

<div align="center">
  <img src="docs/bridge-localization.jpg" alt="Full remote-sensing localization interface" width="720">
  <p><sub>Example: “Find the bridge” highlights the bridge in an aerial image.</sub></p>
</div>

## Use Case and WePM Capabilities

- **Generation:** extract the search target and an English retrieval query from a natural-language instruction.
- **Retrieval:** encode the query and image tiles with WePM, then combine their similarity scores into a heatmap.
- **Task adaptation:** switch between **RS LoRA** and **Base model** while sharing one base model. Keyword extraction always uses the base; the selected adapter applies to text and image embeddings.

The remote-sensing Embed LoRA was trained on RSITMD image–text pairs. See the [fine-tuning guide](../../finetune/train/README.md) to train your own adapter.

## WePM Model Version

| Model | Repository | Weight size |
| --- | --- | --- |
| WePM 1.0 2B · MLX · BF16 | [tencent/WePocketModel1.0-2B-MLX](https://huggingface.co/tencent/WePocketModel1.0-2B-MLX) | About 4.5 GB |

The demo uses the official runtime included in the model download. It loads a WePM 1.0 2B Embed adapter directly from PEFT files, without merging it into the base model. Model weights and adapters are stored outside the repository.

## Verified System and Hardware

- Apple M3 Pro Mac with 36 GB unified memory, macOS 26.7.1.
- Python 3.12; inference runs on the Apple GPU through MLX.
- About 4.5 GB of disk space for the model, plus space for the Python environment and saved results.

## Dependencies

[`requirements.txt`](requirements.txt) pins the official model runtime dependencies, including `mlx`, `mlx-vlm`, `transformers`, NumPy and Pillow. The browser service uses Python's standard library.

## Installation and Running

### 1. Install dependencies

From the repository root:

```bash
cd demos/remote-sensing-localization
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 2. Download the model

Download the complete model, including its `runtime/` directory:

```bash
export WEPM_MODEL_DIR="$HOME/.cache/wepm/WePocketModel1.0-2B-MLX"
.venv/bin/hf download tencent/WePocketModel1.0-2B-MLX \
  --local-dir "$WEPM_MODEL_DIR"
```

### 3. Select an adapter and start

Set the path to your trained **2B Embed LoRA** directory. It contains `adapter_config.json`, `adapter_model.safetensors` and `wepm_adapter.json`:

```bash
export WEPM_LORA_DIR=/path/to/rsitmd-2b-adapter
./run.sh
```

Open [http://127.0.0.1:8770](http://127.0.0.1:8770). The model loads on the first localization request and stays in memory for subsequent requests.

To start with only the base model:

```bash
unset WEPM_LORA_DIR
./run.sh
```

The **Base model** option is then selected automatically. Stop the service with `Ctrl+C`; it also exits after 30 minutes without a localization or upload request.

## Usage

1. Click **Use example image**, or upload a JPG, PNG, TIFF or WebP aerial image.
2. Enter an instruction such as **Find the bridge** or **帮我找到桥**.
3. Select **RS LoRA** or **Base model**. With an adapter configured, either option is available for each request.
4. Click **Start localization**. Progress shows keyword extraction followed by tile encoding.
5. Switch between **Overlay**, **Heatmap** and **Original**. The left panel displays the extracted target and retrieval query.
6. Click **Download heatmap** to save the heatmap, or **Tile scores** to inspect the result JSON.

Under **Tiling settings**, the default tile sizes are `256,512,768` pixels, with `0.5` overlap. Smaller tiles help with small objects; larger tiles include more context. More overlap produces more tiles and takes longer to encode.

When you change only the instruction and run again, the previous image's tile embeddings are reused. Changing the image, tile settings or retrieval model triggers fresh encoding.

## Sample Data and Expected Output

The demo includes a 3000 × 3000 bridge scene:

| Sample image | Instruction | Expected result |
| --- | --- | --- |
| [assets/bridge.jpg](assets/bridge.jpg) | Find the bridge | Warm colors around the bridge in the heatmap |

Colors indicate relative semantic similarity within the current image. With the default tile settings, this image produces 699 tiles. Results include the original preview, heatmap, overlay and per-tile scores.

## Data and Output Directory

By default, model files are read from `~/.cache/wepm/WePocketModel1.0-2B-MLX/`. The adapter is read from `WEPM_LORA_DIR`. Uploads and results are saved under `~/wepm-localization-runs/`:

```text
wepm-localization-runs/
├── upload-<id>           # uploaded image
└── <run-id>/
    ├── original.png     # original-image preview
    ├── heatmap.png      # similarity heatmap
    ├── overlay.png      # heatmap over the image
    └── result.json      # target, query, tile coordinates and scores
```

## Configuration

Environment variables used by `run.sh`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `WEPM_MODEL_DIR` | `~/.cache/wepm/WePocketModel1.0-2B-MLX` | Complete local MLX model directory |
| `WEPM_LORA_DIR` | Unset | Optional 2B Embed LoRA directory |
| `WEPM_OUTPUT_DIR` | `~/wepm-localization-runs` | Upload and result directory |
| `PORT` | `8770` | Local service port |
| `PYTHON` | `.venv/bin/python` | Python interpreter |

Additional arguments are passed to `app.py`. For example, encode four tiles per batch and use a different port:

```bash
PORT=8771 ./run.sh --tile-batch-size 4
```

The default batch size is `8`. Run `.venv/bin/python app.py --help` for all launch options.

## External Services and Network Dependencies

Installing dependencies and downloading the model require network access. Once the model and optional adapter are available locally, keyword extraction, image encoding and heatmap generation run on the Mac. Images and results stay on the local machine.
