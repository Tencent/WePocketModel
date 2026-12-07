# Remote-sensing semantic localization

English | [简体中文](README_zh.md)

Upload a high-resolution aerial image and ask **“帮我找到桥”** (“Find the bridge”).
WePM extracts the search target, embeds overlapping image tiles and the text,
and combines their cosine similarities into a heatmap. Generation uses the
original base model; retrieval can use either the base or a task-specific Embed
LoRA on the same resident model.

## Setup

Run commands from the repository root. This demo uses the existing Transformers
runtime and PEFT adapter support; no additional web framework is required.
GGUF and MLX adapters are not supported by this demo.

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

Use a complete Transformers-format [WePM checkpoint](../../README.md#model-weights).
The verified environment is Ubuntu 22.04, Python 3.10.18, PyTorch 2.10.0 with
CUDA 12.8, Transformers 5.3.0 and PEFT 0.18.1. The 4B workflow was run with
8 × A100 40 GB for training and one A100 40 GB for BF16 inference.
CPU inference is available with `--device cpu` but is slower.

Model/data downloads and dependency installation require network access. With
local weights, an adapter and an image, inference runs locally without external
model APIs. Set `HF_HUB_OFFLINE=1` to disable Hub downloads.

## Train an Embed LoRA

Obtain `RSITMD.zip` from the [RSITMD project](https://github.com/xiaoyuan1996/AMFMN/tree/master/RSITMD).
This standalone demonstration uses all **4,743 images and 23,715 captions**,
including the original train/test splits. It is not a held-out retrieval evaluation.
The converter preserves each caption and marks all images sharing that caption
as positives; other non-positive images in the batch provide negatives.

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

The base stays frozen. Training uses the existing verl FSDP2 pipeline and saves
only the adapter. Rank defaults to 16 and is configurable with `--lora-rank`.
`--batch-size` is per GPU. The conversion and training output directories must
be new paths. See the [training guide](../../finetune/train/README.md) for other
GPU layouts and parameters. If you already trained an adapter, set `LORA` to its
directory and skip training. This repository does not distribute adapter weights.

## Run the browser demo

Prepare a local aerial image, such as a high-resolution scene containing a bridge.
Preload it with `--example` or upload it in the browser. Sample imagery is not
distributed with the code; see [Files and attribution](#files-and-attribution).

`LORA` points to an adapter directory outside the repository containing
`adapter_model.safetensors`, `adapter_config.json` and `wepm_adapter.json`.
Use the preceding training output or an existing adapter. Keep base weights,
LoRA adapters, training data and runtime outputs outside the checkout.

```bash
# For an existing adapter; keep the previous LORA value if you just trained one.
export LORA="${LORA:-/path/to/rsitmd-4b-adapter}"
export IMAGE=/path/to/aerial-image.jpg

CUDA_VISIBLE_DEVICES=0 python demos/remote-sensing-localization/app.py \
  --model "$BASE" --lora "$LORA" --example "$IMAGE" \
  --output "$RUN/demo" --port 8770
```

Open `http://127.0.0.1:8770`. For a remote server, run the following on your
computer first, then open the same address:

```bash
ssh -N -L 8770:127.0.0.1:8770 your-server
```

1. Upload a JPEG, PNG, TIFF or WebP image, or use the image preloaded with `--example`.
2. Enter an instruction such as `帮我找到桥` or `Find the bridge`.
3. Choose the remote-sensing LoRA or the base model, then start localization.
4. View the keyword, English search description, original image, heatmap and
   overlay. Download the heatmap or the tile coordinates and cosine scores.

Omit `--example` to upload your own input. Omit `--lora` to use only the base
model. The server listens on localhost and exits after 30 idle minutes, allowing
an active request to finish. Use `--idle-timeout` to change this duration in seconds.

For a bridge scene and the instruction `Find the bridge`, expect a bridge-related
keyword, an English query such as `a bridge`, and a fused heatmap. A 3000 × 3000
image produces **699 tiles** with the default settings.
The intended visual response is a warm region near the bridge; this is
semantic localization, not a guaranteed object detection. A small input covered
by a single tile produces a uniform map and serves only as a quick smoke run.

### Use 2B instead of 4B

Set `BASE` to a 2B checkpoint and `LORA` to an Embed adapter trained on that
checkpoint, then restart the same command. No code changes are needed. A 4B
adapter cannot be reused with a 2B base. The UI shows the selected checkpoint.

```bash
export BASE=/path/to/WePocketModel1.0-2B
export LORA=/path/to/2b-training/adapter
```

## Command line

```bash
CUDA_VISIBLE_DEVICES=0 python demos/remote-sensing-localization/localize.py \
  --model "$BASE" --lora "$LORA" \
  --image "$IMAGE" --instruction "帮我找到桥" \
  --output "$RUN/bridge" --tile-sizes 256,512,768 --overlap 0.5
```

Use a new output directory. It contains `original.png` (preview), `heatmap.png`,
`overlay.png` and `result.json`. The JSON records the extracted target, model,
adapter, original dimensions, tile coordinates and raw cosine similarities.
Omitting `--lora` selects the base model.

## How it works

- **Generate:** extract a target and short English retrieval description while
  preserving requested attributes. This step always disables the Embed adapter.
- **Embed:** crop the original resolution at 256, 512 and 768 pixels, with 50%
  overlap and complete edge coverage. Encode tiles and the query with the same
  adapter selection and the checkpoint's full, normalized embedding dimension.
- **Visualize:** average overlapping tile scores on the display grid, map this
  image's score range to blue–cyan–yellow–red, and overlay it on the original.
  Previews have a maximum side of 2048 pixels. JSON coordinates refer to the
  EXIF-oriented full-resolution image.

The most recent image's embeddings are cached for repeated searches. Changing
the image, tiling settings or adapter selection recomputes them. Colors are
relative semantic similarity, **not detection probabilities**. Each run has its
own color range, so color intensity alone cannot compare base and LoRA quality.
The method does not produce precise boxes or object masks.

Tile encoding groups independent requests of equal length into batches for the
language backbone, retaining WePM's original per-image preparation and position
IDs. Both entry points accept `--tile-batch-size` (default: 8); use 16 for larger
batches or 1 to reduce memory use. The first search encodes every tile; changing
only the instruction on the same image reuses the cached tile embeddings.

## Files and attribution

```text
remote-sensing-localization/
├── app.py              # local HTTP server and upload/inference endpoints
├── index.html          # browser interface
├── localize.py         # WePM retrieval and heatmap fusion
├── prepare_rsitmd.py   # original RSITMD archive → Embed JSONL
├── README.md
└── README_zh.md
```

The demo code follows the repository's [Apache-2.0 license](../../LICENSE).
The multiscale localization method is inspired by
[SemanticLocalizationMetrics](https://github.com/xiaoyuan1996/SemanticLocalizationMetrics)
(MIT-licensed code); its model implementation and weights are not copied or required.

The bridge scene used during development is `13.jpg` from the reference project's
`SLM_testimgs.zip`. The publisher identifies Google Earth as the imagery source
and does not supply a separate image redistribution license. The reference code's
MIT license is not treated as an image license, so this image is excluded from
the published code. Supply your own local image with appropriate permission.
Obtain RSITMD separately under its publisher's terms.

This directory publishes only demo code and documentation. Base
weights, LoRA adapters, full training data, logs and generated results stay outside
the repository and are not included with the code.
