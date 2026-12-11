<h1 align="center">UI Regression Triage Studio</h1>

<p align="center"><sub>English · <a href="README_zh.md">简体中文</a></sub></p>

A zero-cloud, single-model local visual UI regression workbench powered by **one resident WePocketModel (WePM)** instance — unifying `E-slot` MRL screenshot matching, multi-region Diff-ROI localization, zero-decode `J-slot` (`noul` / `choice` / `score`) defect triage, and on-demand visually-grounded `Generate` bug reports.

<div align="center">
  <img src="docs/workbench-multi-roi-flagged.jpg" alt="Multi-region UI regression caught with two separate Diff-ROI boxes and actual WePM input crops" width="780">
  <p><sub>Multi-region triage (English UI): spatially separated top-header copy leak (<code>{{ORG_TITLE_ERR}}</code>, ROI #2: <code>wrong_state_or_copy</code>) and bottom-footer CTA clipping (<code>Confirm Order</code>, ROI #1: <code>layout_overlap_or_clipping · P0</code>) detected independently on Apple Silicon MLX, with actual Diff-ROI bounding boxes and model input crops displayed side by side.</sub></p>
  <img src="docs/workbench-regression-flagged.jpg" alt="Flagged UI regression on Workspace revenue report with Diff-ROI box and actual WePM input crop" width="780">
  <p><sub>Single-region defect (English UI): missing revenue bar chart caught at <code>NOUL 0.962</code>, <code>missing_or_broken_component 99.3%</code>, <code>P1 · BLOCK</code>, showing the exact <code>662 × 352 px</code> crop pair fed to WePM.</sub></p>
  <img src="docs/workbench-early-exit-pass.jpg" alt="Zero-decode early exit on Personal daily home feed benign dynamic update" width="780">
  <p><sub>Zero-decode early exit (English UI): routine clock (<code>09:41 → 14:28</code>), date, and unread-badge updates pass cleanly at <code>NOUL 0.083 &lt; 0.15</code> — skipping <code>choice</code>, <code>score</code>, and <code>generate</code> (<code>0.000 s</code> decoding).</sub></p>
  <img src="docs/workbench-pricing-zh.jpg" alt="Chinese UI showing leaked template variable {{PLAN_PRICE_ERR}} with ROI box and actual model input crops" width="780">
  <p><sub>Copy/state defect (Chinese UI): leaked template token <code>{{PLAN_PRICE_ERR}}</code> and USD/EUR mismatch flagged at <code>NOUL 0.520</code>, <code>wrong_state_or_copy 96.5%</code>, <code>P1 · BLOCK</code>, with zoomed BEFORE/AFTER model input crops below.</sub></p>
</div>

## Why WePocketModel Shines Here

Pre-release UI screenshots often contain unreleased product designs that teams cannot send to cloud VLMs, while pixel-diff tools trigger noisy false positives on dynamic clocks, dates, and notification badges. Replacing a stack of separate image-matching, classifier, and VLM models with **one resident 2B WePM checkpoint** keeps the entire QA loop local and compact:

1. **Stage 1 · `E-slot` MRL Shuffled Matching (`256d` + `1024d`) + Multi-Region Diff-ROI Localization**: Pairs `baseline/` and `candidate/` screens even when filenames are completely shuffled (`screen_p2.png ↔ screen_v8.png`), flags unmatched/added screens, and clusters pixel-difference regions into up to 2 spatially separated Diff-ROI crops (`[before_roi, after_roi]`) — visualized directly on the screenshots and displayed as the exact crop pairs fed to WePM (`--single-roi` is also available for ablation).
2. **Stage 2 · Zero-Decode `J-slot` Direct Decision Triage (`noul` → `choice` → `score`)**:
   - **`noul` regression gate (`0` decoded tokens)**: Evaluates each Diff-ROI independently (`pair.noul = max(roi.noul)`). Pairs where every ROI stays below `--gate-threshold` (default `0.15`) exit immediately with `early_exit=True` and `generate_s = 0.0`, skipping `choice`, `score`, and slow autoregressive decoding.
   - **`choice` & `score` (only on flagged ROIs)**: Single-forward calibrated probabilities across 5 defect categories (`layout_overlap_or_clipping`, `missing_or_broken_component`, `contrast_or_readability`, `wrong_state_or_copy`, `benign_dynamic_change`) and ordinal release severity (`P3` → `P0`).
3. **Stage 3 · On-Demand Visually-Grounded `Generate`**: Feeds all flagged ROI `BEFORE`/`AFTER` crop pairs (up to 4 images, within WePM's 8-image limit) plus triage context to synthesize defect descriptions, likely CSS/layout causes, and fix steps — exportable as Markdown, GitHub issue drafts, or a self-contained offline HTML report with embedded screenshots and model input crops.

## Quick Start

### Dependencies

The demo's own `requirements.txt` needs only Pillow (plus Python's standard library for the loopback HTTP/SSE workbench — no Node, React, or database dependencies). Install your preferred WePM runtime in your Python environment:

- **Apple Silicon MLX**: install the official requirements from [`tencent/WePocketModel1.0-2B-MLX`](https://huggingface.co/tencent/WePocketModel1.0-2B-MLX) (`mlx==0.32.4`, `mlx-vlm==0.8.1`, `transformers==5.24.1`, `Pillow==12.3.0`, etc.) and download the snapshot locally.
- **Transformers (CUDA / CPU)** or **CPU GGUF**: follow the repository [`inference/README.md`](../../inference/README.md).

### Run Commands

From `demos/ui-regression-triage/`:

```bash
# 1. Preflight-validate all 7 screenshot pairs without loading model weights
./run.sh --check-inputs

# 2. Run real Apple Silicon MLX benchmark (default multi-ROI) and open the workbench
./run.sh \
  --model /path/to/WePocketModel1.0-2B-MLX \
  --backend mlx \
  --gate-threshold 0.15 \
  --output output \
  --serve

# Optional: force single-ROI mode for ablation or use 4-bit MLX for lower memory
./run.sh \
  --model /path/to/WePocketModel1.0-2B-MLX \
  --backend mlx \
  --mlx-quantize-bits 4 \
  --single-roi \
  --gate-threshold 0.15 \
  --output output \
  --serve

# Offline visual-fallback preview (no weights required)
./run.sh --output output --no-generate --serve
```

The demo never downloads weights automatically, never contacts remote APIs, binds strictly to `127.0.0.1`, and writes outputs (`output/result.json`, `output/report.md`, `output/issue.md`, `output/report.html`, `output/roi_crops/`) to gitignored paths.

## Real-Device Apple Silicon MLX Evaluation

Tested end-to-end on **macOS arm64 · Apple M6 (16 GB unified memory)** with **Python 3.12**, **`tencent/WePocketModel1.0-2B-MLX`** (BF16, immutable revision `e414eab36749b8a8592e6a5122d0f26a4585af9f`), `mlx==0.32.4`, `mlx-vlm==0.8.1`, `transformers==5.24.1`, `Pillow==12.3.0`, and `--gate-threshold 0.15`.

Following maintainer review feedback on Issue #28, **Choice classification accuracy (gated cases only, excluding early exits)** and **Overall triage accuracy (all cases, including early exits)** are reported separately:

| Evaluation Suite & Mode | Shuffled `E-slot` Pairing | Binary Gate (`noul >= 0.15`) | Choice Accuracy *(gated cases only)* | Overall Triage Accuracy *(all cases)* | Total Wall Time |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Current 7-case suite · Multi-ROI (`max_regions=2`)** | **7 / 7 (100%)** | 6 / 7 (85.7%) | **5 / 5 (100.0%)** *(6 / 6 gated ROIs)* | **6 / 7 (85.7%)** | **`41.60 s`** *(load `1.11 s`)* |
| Original 6-case baseline · Single-ROI (`max_regions=1`) | 6 / 6 (100%) | 6 / 6 (100%) | **4 / 5 (80.0%)** | **5 / 6 (83.3%)** | `48.51 s` *(load `1.23 s`)* |

In the 7-case multi-ROI run (`40` resident reuses on one loaded model), Stage 1 took `6.29 s` (`14` embeds, ~`0.45 s`/image), Stage 2 took `3.82 s` (`22` zero-decode `J-slot` calls, ~`0.17 s`/call), and Stage 3 took `29.91 s` (`5` visually-grounded generations; benign screen skipped at `0.000 s`).

### Multi-Region Ablation on Case #7 (`multi_region_header_and_cta`)

`screen_p2.png → screen_v8.png` injects **two spatially separated regressions** — a leaked header placeholder `{{ORG_TITLE_ERR}}` at the top-left and a clipped `Confirm Order` CTA at the bottom-right, with ~70% of the middle layout unchanged:

| Mode | Extracted ROIs | Top Header Defect (`{{ORG_TITLE_ERR}}`) | Bottom CTA Defect (`Confirm Order`) | Wall Time |
| --- | :---: | --- | --- | :---: |
| **`--single-roi` (`max_regions=1`)** | 1 (`[514, 460, 960, 640]`) | **Missed** *(excluded from single crop)* | Caught: `noul=0.623`, `layout_overlap_or_clipping`, `P0 · BLOCK` ✅ | `8.35 s` |
| **Default Multi-ROI (`max_regions=2`)** | 2 (`[514, 460, 960, 640]` + `[12, 0, 372, 180]`) | **Caught**: `noul=0.424`, `wrong_state_or_copy`, `P2` ✅ | **Caught**: `noul=0.593`, `layout_overlap_or_clipping`, `P0 · BLOCK` ✅ | *(part of 7-case run)* |

### Per-Case Measured Results (7-Case Multi-ROI Run)

| Case (Shuffled Baseline → Candidate) | `E-slot` `1024d` | ROIs | `noul` (max) | Early Exit | `choice` Category (Expected) | `score` / Release | `generate` |
| --- | :---: | :---: | :---: | :---: | --- | :---: | :---: |
| `analytics_chart_missing` (`screen_b4 → screen_n6`) | `0.9995` ✅ | 1 | `0.962` | No | `missing_or_broken_component` (`99.3%`) ✅ | `P1 · BLOCK` ✅ | `6.50 s` |
| `multi_region_header_and_cta` (`screen_p2 → screen_v8`) | `0.9923` ✅ | **2** | `0.593` | No | ROI #1 `layout_overlap_or_clipping` ✅ + ROI #2 `wrong_state_or_copy` ✅ | `P0 · BLOCK` ✅ | `6.55 s` |
| `pricing_wrong_currency_copy` (`screen_f5 → screen_r9`) | `0.9997` ✅ | 1 | `0.521` | No | `wrong_state_or_copy` (`96.5%`) ✅ | `P1 · BLOCK` ✅ | `7.00 s` |
| `checkout_cta_clipped` (`screen_k7 → screen_c3`) | `0.9992` ✅ | 1 | `0.425` | No | `layout_overlap_or_clipping` ✅ | `P2 · HOLD` (exp `P0`) | `5.36 s` |
| `profile_header_overlap` (`screen_m1 → screen_g4`) | `0.9985` ✅ | 1 | `0.305` | No | `layout_overlap_or_clipping` ✅ | `P2 · HOLD` (exp `P1`) | `4.50 s` |
| `dark_mode_low_contrast` (`screen_q8 → screen_a2`) | `0.9989` ✅ | 2 | `0.128` | Yes *(miss)* | *skipped at `0.15`* (caught at `0.169` in single-ROI) | `P3 · PASS` (exp `P1`) | `0.00 s` |
| `home_feed_dynamic_time_pass` (`screen_d9 → screen_j5`) | `0.9997` ✅ | 2 | `0.083` | **Yes** ✅ | *skipped by gate* ✅ | `P3 · PASS` ✅ | **`0.00 s`** ✅ |

## Known Limitations

- **Multi-ROI trade-off on diffuse low-contrast regressions (`dark_mode_low_contrast`)**: When subtle secondary-text dimming spans multiple cards on a dark page, splitting into 2 smaller ROIs reduces the peak `noul` score from `0.169` (Single-ROI) to `0.128`, causing it to miss the `0.15` gate (lowering `--gate-threshold` to `0.12` catches it while still early-exiting `home_feed_dynamic_time_pass` at `0.083`).
- **Multi-ROI generation attention & conservative severity**: In `multi_region_header_and_cta`, `J-slot` accurately flagged and classified both ROIs (`layout_overlap_or_clipping` + `wrong_state_or_copy`), while 2B `generate` focused primarily on the higher-severity bottom CTA clip within its 220-token budget; `score` also remained conservative (`P2`) on `checkout_cta_clipped` and `profile_header_overlap`.
- **Unbenchmarked backends**: `--backend transformers` (`UniModelTransformers`), `--backend gguf` (`UniModelGGUF`), `--mlx-quantize-bits 4`, and WePM-4B are wired against official runtime contracts and covered by offline tests, but only `WePocketModel1.0-2B-MLX` (BF16) has been hardware-benchmarked so far.

## Offline Verification

```bash
python3 -m unittest discover -s demos/ui-regression-triage/tests -p 'test_*.py' -v
PYTHONPATH=inference python3 -m unittest inference/test_runtime_contracts.py -v
bash -n demos/ui-regression-triage/run.sh
```

## License and Provenance

Demo code is licensed under [Apache-2.0](../../LICENSE). All 14 sample screenshots (7 pairs) in `sample_screens/` are original Pillow-rendered UI fixtures marked `CC0-1.0` in [`sample_screens/manifest.json`](sample_screens/manifest.json); system fonts are rendered into bitmaps and not redistributed. WePocketModel weights and runtimes remain subject to their upstream licenses.
