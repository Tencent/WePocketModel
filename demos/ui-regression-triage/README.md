<h1 align="center">UI Regression Triage Studio</h1>

<p align="center"><sub>English · <a href="README_zh.md">简体中文</a></sub></p>

A zero-cloud, single-model local visual UI regression workbench powered by **one resident WePocketModel (WePM)** instance — unifying `E-slot` MRL screenshot matching, deterministic Diff-ROI localization, zero-decode `J-slot` (`noul` / `choice` / `score`) defect triage, and on-demand visually-grounded `Generate` bug reports.

<div align="center">
  <img src="docs/workbench-regression-flagged.jpg" alt="Flagged UI regression on Workspace revenue report with real WePM MLX output" width="780">
  <p><sub>Flagged regression (English UI): missing revenue bar chart caught on Apple Silicon MLX (<code>NOUL 0.962</code>, <code>missing_or_broken_component 99.3%</code>, <code>P1 · BLOCK</code>) with 3×3 region drift overlay and grounded visual bug report.</sub></p>
  <img src="docs/workbench-early-exit-pass.jpg" alt="Zero-decode early exit on Personal daily home feed benign dynamic update" width="780">
  <p><sub>Zero-decode early exit (English UI): routine clock (<code>09:41 → 14:28</code>), date, and unread-badge updates pass cleanly at <code>NOUL 0.039 &lt; 0.15</code> — skipping <code>choice</code>, <code>score</code>, and <code>generate</code> (<code>0.000 s</code> decoding).</sub></p>
  <img src="docs/workbench-pricing-zh.jpg" alt="Chinese UI showing leaked template variable {{PLAN_PRICE_ERR}} caught by WePM" width="780">
  <p><sub>Copy/state defect (Chinese UI): leaked template token <code>{{PLAN_PRICE_ERR}}</code> and USD/EUR mismatch flagged at <code>NOUL 0.520</code>, <code>wrong_state_or_copy 96.5%</code>, <code>P1 · BLOCK</code>.</sub></p>
</div>

## Why WePocketModel Shines Here

Pre-release UI screenshots often contain unreleased product designs that teams cannot send to cloud VLMs, while pixel-diff tools trigger noisy false positives on dynamic clocks, dates, and notification badges. Replacing a brittle stack of separate image-matching, classifier, and VLM models with **one resident 2B WePM checkpoint** keeps the entire QA loop local and compact:

1. **Stage 1 · `E-slot` MRL Shuffled Matching (`256d` + `1024d`) + Diff-ROI Localization**: Pairs `baseline/` and `candidate/` screens even when filenames are completely shuffled (`screen_k7.png ↔ screen_c3.png`), flags unmatched/added screens, computes 3×3 pixel-drift maps, and extracts a focused changed-region crop (`[before_roi, after_roi]`) so WePM's MGVB sees subtle UI defects at native sharpness instead of diluted across two 99%-identical full pages.
2. **Stage 2 · Zero-Decode `J-slot` Direct Decision Triage (`noul` → `choice` → `score`)**:
   - **`noul` regression gate (`0` decoded tokens)**: Filters benign dynamic updates first. Pairs below `--gate-threshold` (default `0.15`) exit immediately with `early_exit=True` and `generate_s = 0.0`, skipping `choice`, `score`, and slow autoregressive decoding.
   - **`choice` & `score` (only on gated candidates)**: Single-forward calibrated probabilities across 5 defect categories (`layout_overlap_or_clipping`, `missing_or_broken_component`, `contrast_or_readability`, `wrong_state_or_copy`, `benign_dynamic_change`) and ordinal release severity (`P3` → `P0`).
3. **Stage 3 · On-Demand Visually-Grounded `Generate`**: Feeds both focused ROI crops (`BEFORE` and `AFTER`) plus triage context to synthesize concise defect descriptions, likely CSS/layout causes, and fix/verification steps — exportable as Markdown, GitHub issue drafts, or a self-contained offline HTML report with embedded screenshots.

## Quick Start

### Dependencies

The demo's own `requirements.txt` needs only Pillow (plus Python's standard library for the loopback HTTP/SSE workbench — no Node, React, or database dependencies). Install your preferred WePM runtime in your Python environment:

- **Apple Silicon MLX**: install the official requirements from [`tencent/WePocketModel1.0-2B-MLX`](https://huggingface.co/tencent/WePocketModel1.0-2B-MLX) (`mlx==0.32.4`, `mlx-vlm==0.8.1`, `transformers==5.24.1`, `Pillow==12.3.0`, etc.) and download the snapshot locally.
- **Transformers (CUDA / CPU)** or **CPU GGUF**: follow the repository [`inference/README.md`](../../inference/README.md).

### Run Commands

From `demos/ui-regression-triage/`:

```bash
# 1. Preflight-validate screenshot decoding without loading model weights
./run.sh --check-inputs

# 2. Run real Apple Silicon MLX benchmark and open the local web workbench
./run.sh \
  --model /path/to/WePocketModel1.0-2B-MLX \
  --backend mlx \
  --gate-threshold 0.15 \
  --output output \
  --serve

# Low-memory 4-bit MLX option (helpful on 16 GB Macs running other apps)
./run.sh \
  --model /path/to/WePocketModel1.0-2B-MLX \
  --backend mlx \
  --mlx-quantize-bits 4 \
  --gate-threshold 0.15 \
  --output output \
  --serve

# Offline visual-fallback preview (no weights required)
./run.sh --output output --no-generate --serve
```

The demo never downloads weights automatically, never contacts remote APIs, binds strictly to `127.0.0.1`, and writes outputs (`output/result.json`, `output/report.md`, `output/issue.md`, `output/report.html`) to gitignored paths.

## Real-Device Apple Silicon MLX Evaluation

Tested end-to-end on **macOS arm64 · Apple M6 (16 GB unified memory)** with **Python 3.12**, **`tencent/WePocketModel1.0-2B-MLX`** (BF16, immutable revision `e414eab36749b8a8592e6a5122d0f26a4585af9f`), `mlx==0.32.4`, `mlx-vlm==0.8.1`, `transformers==5.24.1`, `Pillow==12.3.0`, and `--gate-threshold 0.15`:

| Metric | Measured Result (`WePocketModel1.0-2B-MLX`, BF16) |
| --- | --- |
| Resident model load | `1.23 s` (`32` resident reuses, `mx.clear_cache()` between calls) |
| Stage 1 · `E-slot` MRL (`256d`+`1024d`) shuffled pairing | **6 / 6 (100%)** matched in `6.18 s` (`12` embeds, ~`0.51 s`/image) |
| Stage 2 · `J-slot` binary regression gate (`noul >= 0.15`) | **6 / 6 (100%)** (`5/5` defects caught, `1/1` benign early exit) |
| Stage 2 · `J-slot` zero-decode total (`16` calls) | `5.66 s` (~`0.35 s`/call, `0` decoded tokens) |
| Stage 2 · Exact `choice` category accuracy | **5 / 6 (83.3%)** |
| Stage 3 · Visually-grounded `Generate` (`5` flagged pairs) | `34.76 s` (~`6.95 s`/report; benign screen skipped at `0.000 s`) |
| Total end-to-end wall time (6 pairs, 33 calls) | **`48.51 s`** |

### Why Diff-ROI Localization Matters (Real MLX Ablation)

Because Baseline and Candidate UI screens are typically 98–99.9% visually identical, feeding two full-screen images directly into `J-slot` compresses the tiny defect into too few visual tokens (`noul` ranged only `0.038–0.487` for regressions vs. `0.088` for benign). Focusing `J-slot` on the Stage 1 Diff-ROI crop pair (`[before_roi, after_roi]`) lifted all 5 regressions to **`0.169–0.962`** while dropping the benign dynamic update to **`0.039`**, creating a clean **4.3×** margin between the lowest regression and the benign case.

### Per-Case Measured Results (`sample_screens/`)

| Case (Shuffled Baseline → Candidate) | E-slot `1024d` | Pixel Drift | `noul` | Early Exit | `choice` Category (Expected) | `score` / Release | `generate` |
| --- | :---: | :---: | :---: | :---: | --- | :---: | :---: |
| `analytics_chart_missing` (`screen_b4 → screen_n6`) | `0.9995` ✅ | `1.29%` | `0.962` | No | `missing_or_broken_component` (`99.3%`) ✅ | `P1 · BLOCK` ✅ | `8.55 s` |
| `pricing_wrong_currency_copy` (`screen_f5 → screen_r9`) | `0.9997` ✅ | `0.33%` | `0.521` | No | `wrong_state_or_copy` (`96.5%`) ✅ | `P1 · BLOCK` ✅ | `7.87 s` |
| `checkout_cta_clipped` (`screen_k7 → screen_c3`) | `0.9992` ✅ | `1.77%` | `0.425` | No | `layout_overlap_or_clipping` ✅ | `P2 · HOLD` (exp `P0`) | `6.03 s` |
| `profile_header_overlap` (`screen_m1 → screen_g4`) | `0.9985` ✅ | `0.37%` | `0.305` | No | `layout_overlap_or_clipping` ✅ | `P2 · HOLD` (exp `P1`) | `5.05 s` |
| `dark_mode_low_contrast` (`screen_q8 → screen_a2`) | `0.9989` ✅ | `0.47%` | `0.169` | No | `benign_dynamic_change` (exp `contrast_or_readability`) | `P2 · HOLD` (exp `P1`) | `7.52 s` |
| `home_feed_dynamic_time_pass` (`screen_d9 → screen_j5`) | `0.9997` ✅ | `0.05%` | `0.039` | **Yes** ✅ | *skipped by gate* ✅ | `P3 · PASS` ✅ | **`0.00 s`** ✅ |

## Known Limitations

- **Subtle dark-mode secondary-text dimming (`dark_mode_low_contrast`)**: The `noul` gate caught the regression (`0.169 >= 0.15`), but because primary headings and buttons stayed bright while only secondary gray copy dimmed, 2B `choice` leaned conservatively toward `benign_dynamic_change` and `generate` focused on button sizing rather than contrast.
- **Conservative severity calibration & fine text detail**: On 2B zero-shot, `score` rated `checkout_cta_clipped` and `profile_header_overlap` as `P2` rather than `P0`/`P1`, and `profile_header_overlap`'s generated text noted the name/badge change without always describing the pixel collision over the right-side button.
- **Unbenchmarked backends**: `--backend transformers` (`UniModelTransformers`) and `--backend gguf` (`UniModelGGUF`), as well as `--mlx-quantize-bits 4` and WePM-4B, are wired against official runtime contracts and covered by offline routing tests, but only `WePocketModel1.0-2B-MLX` (BF16) has been hardware-benchmarked so far.

## Offline Verification

```bash
python3 -m unittest discover -s demos/ui-regression-triage/tests -p 'test_*.py' -v
PYTHONPATH=inference python3 -m unittest inference/test_runtime_contracts.py -v
bash -n demos/ui-regression-triage/run.sh
```

## License and Provenance

Demo code is licensed under [Apache-2.0](../../LICENSE). All 12 sample screenshots in `sample_screens/` are original Pillow-rendered UI fixtures marked `CC0-1.0` in [`sample_screens/manifest.json`](sample_screens/manifest.json); system fonts are rendered into bitmaps and not redistributed. WePocketModel weights and runtimes remain subject to their upstream licenses.
