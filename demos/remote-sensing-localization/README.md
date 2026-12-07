# Remote-sensing semantic localization

[Chinese version](README_zh.md)

Upload a high-resolution aerial image and ask **“Find the bridge”**. WePM extracts
the search target, embeds overlapping image tiles and the text, and combines their
similarities into a heatmap. Generation uses the original base model; retrieval
can use the base or an Embed LoRA adapter on the same resident model.

## Example

![Full English interface showing a bridge localization result](docs/bridge-localization.jpg)

The full interface above shows **WePM 1.0 2B + RSITMD Embed LoRA on CPU (FP32)**,
using the bundled [bridge image](assets/bridge.jpg). The saved run used the
Chinese instruction meaning “Find the bridge” and produced the query
`aerial image of a bridge`. The 3000 × 3000 image produces 699 tiles with the
default settings. Warm colors indicate higher relative similarity within the image.

## Setup

Run all commands from the repository root. The demo reuses the Transformers
runtime and PEFT adapter support, with no additional web framework.

```bash
python3.10 -m venv .venv-finetune
source .venv-finetune/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r finetune/requirements.txt

export BASE=/path/to/WePocketModel1.0-2B
export RUN="$HOME/wepm-localization-runs/run-001"
```

Prepare a complete Transformers-format [WePM checkpoint](../../README.md#model-weights).
Both 2B and 4B are supported. Use a Transformers checkpoint and an Embed
adapter trained on the same base model.

Verified environment: Ubuntu 22.04, Python 3.10.18, PyTorch 2.10.0 / CUDA 12.8,
Transformers 5.3.0 and PEFT 0.18.1. LoRA training used 8 × A100 40 GB; inference
was verified on a single A100 and on CPU. The 2B CPU run used FP32 and 16 threads
on an AMD EPYC 7K62 server. The saved 699-tile CPU run took about 17 minutes; subsequent queries on the
same image reuse its tile embeddings.

Dependency installation and model/data downloads require network access. Once
local weights, an adapter and the image are available, inference runs locally
without external model APIs. Set `HF_HUB_OFFLINE=1` to disable Hub downloads.

## Train an Embed LoRA

Skip this section if you already have a matching Embed adapter.

Obtain `RSITMD.zip` from the [RSITMD project](https://github.com/xiaoyuan1996/AMFMN/tree/master/RSITMD).
This standalone demo uses all **4,743 images and 23,715 captions**, including the
original train/test splits. Every
caption is retained; images sharing a caption are positives, and other
non-positive images in the batch provide negatives.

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

The base remains frozen. The existing verl FSDP2 pipeline trains and exports only
the adapter. `--lora-rank` is configurable and defaults to 16; `--batch-size` is
per GPU. Use new directories for conversion and training outputs. See the
[training guide](../../finetune/train/README.md) for other GPU layouts and parameters.
Model weights and LoRA adapters are not included in this repository.

## Run the browser demo

The bundled `assets/bridge.jpg` is a 3000 × 3000 bridge scene (about 3.8 MiB).
Set `LORA` to your external adapter directory, containing
`adapter_model.safetensors`, `adapter_config.json` and `wepm_adapter.json`.
The following command starts the 2B demo on CPU:

```bash
# Keep LORA from the preceding training step, or set an existing adapter path.
export LORA="${LORA:-/path/to/rsitmd-2b-adapter}"
export IMAGE=demos/remote-sensing-localization/assets/bridge.jpg

CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 \
  OPENBLAS_NUM_THREADS=16 python demos/remote-sensing-localization/app.py \
  --model "$BASE" --lora "$LORA" --device cpu --example "$IMAGE" \
  --output "$RUN/demo" --port 8770
```

For GPU inference, use the same arguments with `--device cuda:0` and
`CUDA_VISIBLE_DEVICES=0`. To use 4B, change `BASE` and `LORA` to the matching 4B
checkpoint and adapter, then restart the service.

Open `http://127.0.0.1:8770`. If the service runs on a server, first forward the
port from your own computer:

```bash
ssh -N -L 8770:127.0.0.1:8770 your-server
```

1. Click **Use example image**, or upload a JPEG, PNG, TIFF or WebP image.
2. Enter **Find the bridge**, or another localization instruction.
3. Select **RS LoRA** or **Base model**, then click **Start localization**.
4. Switch between **Overlay**, **Heatmap** and **Original**, and download the
   heatmap or tile scores.

Omit `--example` to upload your own input. Omit `--lora` to use only the base.
The service listens on localhost and exits after 30 idle minutes, allowing an
active request to finish. Adjust this with `--idle-timeout` in seconds.

## Command line

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 \
  OPENBLAS_NUM_THREADS=16 python demos/remote-sensing-localization/localize.py \
  --model "$BASE" --lora "$LORA" --device cpu \
  --image "$IMAGE" --instruction "Find the bridge" \
  --output "$RUN/bridge" --tile-sizes 256,512,768 --overlap 0.5
```

Use a new output directory. It contains `original.png`, `heatmap.png`,
`overlay.png` and `result.json`. The JSON records the extracted target, model,
adapter, image dimensions, tile coordinates and raw cosine similarities.
Omit `--lora` for base-model inference.

## How it works

- **Generate:** extract a target and short English retrieval description while
  preserving requested attributes. This step disables the Embed adapter.
- **Embed:** crop at the original resolution using 256, 512 and 768 pixel tiles
  with 50% overlap and complete edge coverage. Encode tiles and text with the
  same adapter selection and full-dimensional normalized embeddings.
- **Visualize:** average overlapping tile scores, map the image's score range
  to blue–cyan–yellow–red, and overlay the map on the image. Previews have a
  maximum side of 2048 pixels; JSON coordinates refer to the EXIF-oriented
  full-resolution image.

Equal-length tile sequences are batched through the language backbone, retaining
the original per-image preprocessing and position IDs. Both entry points accept
`--tile-batch-size` (default: 8). The most recent image's embeddings are cached;
changing the image, tile settings or adapter selection recomputes them.

Each result maps its score range to the color scale shown below the image.

## Files

```text
remote-sensing-localization/
├── app.py                    # local HTTP service and inference endpoints
├── index.html                # English browser interface
├── localize.py               # WePM retrieval and heatmap fusion
├── prepare_rsitmd.py          # original RSITMD archive → Embed JSONL
├── assets/bridge.jpg         # high-resolution example image
├── docs/bridge-localization.jpg  # full interface with a real inference result
├── README.md
└── README_zh.md
```

Demo code follows the repository's [Apache-2.0 license](../../LICENSE). The
multiscale localization method is inspired by
[SemanticLocalizationMetrics](https://github.com/xiaoyuan1996/SemanticLocalizationMetrics)
(MIT-licensed code).

Only code, documentation, the sample image and the documentation screenshot are
included. Base weights, LoRA adapters, full training data and other runtime
outputs remain outside the repository.
