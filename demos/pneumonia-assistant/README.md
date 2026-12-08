<h1 align="center">Chest X-ray Assistant Demo</h1>

<p align="center"><sub><a href="README_zh.md">中文</a> · English</sub></p>

Review a chest X-ray locally on a Mac using WePM 1.0 2B and MLX. Upload an image or select an example: JEV selects the closest match from a preset list of chest conditions. Continue the conversation to discuss the result or describe symptoms.

<div align="center">
  <img src="docs/screenshot.jpg" alt="Chest X-ray, selected category, and follow-up conversation" width="800">
</div>

## How WePM Answers

```text
Upload a chest X-ray
    ↓ Decision / JEV · Chest LoRA
One choice request over the preset categories
    ↓
Closest matching category
    ↓ Generation · Original base
Follow-up conversation
```

Image classification uses the chest Decision LoRA. Under **Model options**, **Chest model** uses the adapter and **General model** uses the original base. Result explanations use the actual JEV output; symptom follow-ups use the original base. No question or keyword extraction is needed before classification.

The preset candidates are the 14 ChestMNIST labels: atelectasis, cardiomegaly, effusion, infiltration, mass, nodule, pneumonia, pneumothorax, consolidation, edema, emphysema, fibrosis, pleural thickening, and hernia, plus **No listed finding** for images without an annotated finding. One native JEV `choice` request returns a distribution over these 15 categories; the interface shows its top choice. Follow-up questions can be in English or Chinese.

## Model and Environment

- Model: [tencent/WePocketModel1.0-2B-MLX](https://huggingface.co/tencent/WePocketModel1.0-2B-MLX), BF16.
- Tested on macOS 26.7.1, Apple M3 Pro with 36 GB unified memory, and Python 3.12.
- Base weights are about 4.5 GB; the rank-16 adapter is about 64 MiB. Both remain outside the repository.

## Installation and Running

From the repository root:

```bash
cd demos/pneumonia-assistant
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

export WEPM_MODEL_DIR="$HOME/.cache/wepm/WePocketModel1.0-2B-MLX"
.venv/bin/hf download tencent/WePocketModel1.0-2B-MLX \
  --local-dir "$WEPM_MODEL_DIR"

./run.sh
```

Download the complete model, including `runtime/`. The command above starts with the original base. To use a trained chest `choice` LoRA, set its directory before starting:

```bash
export WEPM_LORA_DIR=/path/to/medical-chest-choice-2b
./run.sh
```

The adapter directory contains `adapter_config.json`, `adapter_model.safetensors`, and `wepm_adapter.json`. Adapter weights are not included with the code.

Open [http://127.0.0.1:8774](http://127.0.0.1:8774). The first request loads the model. Unset `WEPM_LORA_DIR` before starting to use only the base. Press `Ctrl+C` to stop.

## Usage

1. Upload a JPG, PNG, or WebP chest X-ray, or choose an example image.
2. The image is reviewed automatically. **Top match** shows the selected category; expand **All categories** to view the candidate list.
3. Use **Continue the conversation** to discuss the results or symptoms.

Changing the image or model starts a new review and conversation. Images are center-cropped to 224 × 224 for model input.

## Data and Fixed Question Format

The chest LoRA uses 2,000 PneumoniaMNIST training images and all 78,468 ChestMNIST training images. The base remains frozen while verl + PEFT trains a rank-16 adapter.

Each image becomes one `choice` training example. Chest images with multiple annotated findings assign equal soft-target mass to those categories; zero-label images use `no_finding`. PneumoniaMNIST uses `pneumonia` or `no_finding`. Chest and pneumonia requests are sampled at 8:1, yielding 88,276 rows including repeated pneumonia examples. Loss weights account for candidate imbalance.

Training and inference share [question_template.json](question_template.json). Its `conditions` map defines the fixed candidate list. A standard training record using a local image path looks like this:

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

For a multi-label image, replace `label` with `target`, a probability map covering all 15 candidate IDs and summing to 1. Classification chooses the highest-scoring candidate; the scores are not clinical disease probabilities.

## Files and Configuration

```text
pneumonia-assistant/
├── app.py / index.html   # Upload → review → conversation
├── engine.py             # One JEV choice request per image
├── prompts.py            # Fixed requests and follow-up
├── question_template.json # Candidate list and trained question format
├── mlx_backend.py        # Shared MLX base and LoRA switching
├── prepare_data.py       # Pneumonia data preparation
├── evaluate.py           # Pneumonia one-vs-rest evaluation
├── assets/               # Four chest X-ray examples
├── docs/                 # Interface screenshot
├── requirements.txt
└── run.sh
```

Use `PORT=8775 ./run.sh` to change the port, or `WEPM_OUTPUT_DIR` to choose where local images and conversations are saved. The service exits after 30 minutes without activity by default; `./run.sh --idle-timeout 7200` extends this to two hours.

## Data Attribution

Examples come from [MedMNIST](https://medmnist.com/) by Jiancheng Yang et al., under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All four images are from validation splits; sources and indices are recorded in [assets/sources.json](assets/sources.json). This is a research demo, and model answers are not medical diagnoses. Once the model is ready, images, inference, and conversations remain on the Mac.
