<h1 align="center">AirGapDocRAG: Single-Model Local Visual Document Engine</h1>

<p align="center"><sub>English · <a href="README_zh.md">中文</a></sub></p>

**AirGapDocRAG** is a self-contained, zero-extra-dependency local visual document RAG, J-slot reranking, and screenshot provenance engine powered by **one resident WePocketModel (WePM)** instance — verified end-to-end on both **Linux NVIDIA CUDA (`Transformers`)** and **macOS Apple Silicon (`MLX`, zero PyTorch)**.

<div align="center">
  <img src="docs/demo-grounded-qa-en.jpg" alt="English workbench grounded QA over Q3 revenue chart with live WePM telemetry" width="760">
  <p><sub>Grounded visual QA (English UI): reads exact bar-chart KPIs (<code>$19.2M</code>, <code>185 ms</code>) from Page 6 with side-by-side resizable preview and single-model J-slot telemetry (<code>98.6%</code> relevance, <code>L3 Exact</code>, <code>-41.8%</code> MGVB reduction, <code>3.256s</code> total).</sub></p>
  <img src="docs/demo-abstain-guard.jpg" alt="Zero-decode early-exit abstention guard on out-of-scope query" width="760">
  <p><sub>Zero-decode hallucination guard (Chinese UI): automatic cascade expansion checks 8 candidates, confirms no evidence (<code>L0</code>, max gate <code>0.5%</code>), and abstains before decoding (<code>0.0s</code> generation, <code>3.211s</code> total).</sub></p>
  <img src="docs/demo-screenshot-lookup.jpg" alt="Reverse cropped screenshot lookup locating source PPTX filename and page" width="760">
  <p><sub>Reverse screenshot provenance: a cropped network diagram fragment is traced back to its exact source file (<code>Page 2/3</code>) at <code>99.6%</code> cosine similarity in <code>0.169s</code>, with two-page version diff below.</sub></p>
</div>

## Why WePocketModel Shines Here (How the Model Works End-to-End)

Building an accurate local document RAG system over tables, diagrams, charts, and stamped PDFs normally requires stitching together **four separate models** — an OCR engine, a visual embedder, a cross-encoder reranker, and a VLM generator — which quickly exceeds laptop/edge memory budgets and multiplies maintenance overhead.

**WePocketModel (`WePocketModel1.0-2B`) solves this cleanly in a single ~4.5 GB checkpoint.** Its unified architecture makes every stage of AirGapDocRAG remarkably compact, fast, and dependable:

1. **One Resident 2B Backbone Unifying `E-slot`, `J-slot`, and Generation:**
   WePM loads **once** and shares one vision encoder and language backbone across retrieval, verification, routing, auto-tagging, and grounded QA — eliminating multi-model memory overhead and runtime swapping.
2. **Built-In MGVB (Multi-Granularity Visual Bottleneck) Compression:**
   High-resolution document slides (`1440×810` / `1280×720`) are automatically compressed by WePM's MGVB from `880–992` native visual tokens down to **`512` compact tokens (`-41.8%` to `-54.5%`)** while preserving fine visual legibility — even exact pricing cells, subnet IPs (`10.88.10.10`), red stamps, and chart labels remain sharp enough for direct pixel-level QA without external OCR.
3. **Dedicated `J-slot` Direct Decision Heads (`noul` / `choice` / `score`) with Zero Token Decoding:**
   Instead of brittle prompt-engineered JSON generation, WePM's `J-slot` direct heads output calibrated probabilities in a **single forward pass (`0` decoded tokens)**:
   - **`noul` (Cross-Encoder Rerank & Gate):** Verifies candidate slide pixels directly against the query, rescues small-text pages that coarse similarity ranked lower (`Coarse #N -> Rerank #1`), and short-circuits immediately when no evidence exists;
   - **`choice` (Execution Router & Ingest Auto-Tagger):** Decides between single-page QA, multi-page interleaved comparison, or abstention — and also auto-classifies newly uploaded PDF/PPTX pages on ingest (`Pricing & Specs`, `Topology & Flow`, `Data Chart`, `Policy & Terms`, `Schedule & Plan`);
   - **`score` (Ordinal Sufficiency Rubric):** Audits evidence completeness (`L0`–`L3`) before generation so ungrounded queries trigger true **zero-decode (`0.0s`) abstention**.
4. **Matryoshka `E-slot` Embeddings (`1024d`) + Native Cross-Platform Official Runtimes:**
   Flexible MRL vectors power both 5-view multi-region slide indexing (full page + 4 overlapping quadrants fused with native text BM25 via RRF) and **`0.169s` reverse cropped-screenshot provenance (`99.6%` cosine)**. Thanks to WePM's well-engineered official Transformers and Apple Silicon MLX runtimes, the exact same 2B model runs smoothly on both Linux NVIDIA GPUs and an 18 GB Apple M3 Pro laptop (`4.80s` cold / `1.62s` warm load).

### End-to-End Single-Model Pipeline

```text
PDF / PPTX / DOCX / Slides
   │
   ├─► Stage 1 · E-slot Multi-Region Embed (5 views/page, 1024d MRL) + Native Text BM25 RRF
   │      └─► Also powers 0.17s Reverse Cropped Screenshot Source Lookup
   │
   ├─► Stage 2 · J-slot Zero-Decode Verification (0 generated tokens)
   │      ├─► noul:   Per-page visual rerank & adaptive cascade expansion
   │      ├─► choice: Single-page vs multi-page router (+ ingest auto-tagging)
   │      └─► score:  L0–L3 evidence audit ──► short-circuit abstain (0.0s decode) if ungrounded
   │
   └─► Stage 3 · Interleaved Visual Generation (shared backbone + MGVB)
          └─► Grounded QA with clickable [Page N] citations, V1/V2 version diff, Table-to-Markdown
```

## Verified Checkpoints, Hardware & Network Requirements

| Checkpoint | Runtime | Weight Size | Verified Hardware | Status |
| --- | --- | --- | --- | --- |
| [`tencent/WePocketModel1.0-2B`](https://huggingface.co/tencent/WePocketModel1.0-2B) | `UniModelTransformers` (BF16) | ~4.5 GB | Ubuntu Linux (aarch64), NVIDIA GB10 (121 GiB unified memory, CUDA 13.0), Python 3.12.3, PyTorch `2.10.0+cu130` | **Verified** |
| [`tencent/WePocketModel1.0-2B-MLX`](https://huggingface.co/tencent/WePocketModel1.0-2B-MLX) | `WePMRuntime` (MLX BF16, zero PyTorch) | ~4.5 GB | macOS 26.6.2, Apple M3 Pro (11C CPU / 14C GPU, 18 GB unified memory), Python 3.13.4, `mlx 0.32.4` | **Verified** |
| `WePocketModel1.0-4B` / CPU `GGUF` / MLX `int4` | `UniModelTransformers` / `UniModelGGUF` / `--mlx-quantize-bits 4` | ~3–8.5 GB | Not yet benchmarked on hardware in this submission | Wired in `wepm_backend.py` (untested) |

- **Memory & Disk:** Allow ~6 GB free disk space for 2B weights + index cache. Runtime memory is ~5–6 GB VRAM on NVIDIA CUDA BF16, and **~9.0 GiB peak unified memory** on Apple Silicon MLX BF16 (16–18 GB Mac recommended for BF16).
- **External Services & Network:** Internet access to Hugging Face (`huggingface.co`) is required **only once** to download the model checkpoint. After downloading, pass `--local-files-only` to run 100% air-gapped with zero external network calls.
- **Dependencies:** Zero extra web or vector-DB packages — uses Python standard library + NumPy + Pillow + the official WePM runtime (`inference/requirements.txt` on Linux/CUDA, or the checkpoint's bundled `requirements.txt` on macOS MLX).

## Installation & Step-by-Step Run Guide

All commands below run from the repository root (`WePocketModel/`).

### Step 0: Clone Repository & Optional Office/PDF System Tools

```bash
git clone https://github.com/Tencent/WePocketModel.git
cd WePocketModel
```

Optional — only needed if you want to upload `.pdf`, `.pptx`, `.ppt`, or `.docx` files directly in the Web UI (the bundled 11-page fixture works without these):
- **Ubuntu / Debian:** `sudo apt-get install -y poppler-utils libreoffice-impress libreoffice-writer`
- **macOS (Homebrew):** `brew install poppler && brew install --cask libreoffice`

---

### Option A: Linux + NVIDIA GPU (`Transformers` BF16)

**1. Create a Python 3.10–3.13 virtual environment and install PyTorch + official WePM inference requirements:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip

# Install PyTorch matching your CUDA version (example: CUDA 12.8; see root README for cu126/cu130)
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r inference/requirements.txt
```

**2. Download the `WePocketModel1.0-2B` checkpoint locally (one-time network step):**

```bash
# Optional mirror if Hugging Face is slow/rate-limited in your region:
# export HF_ENDPOINT=https://hf-mirror.com
hf download tencent/WePocketModel1.0-2B --local-dir ./checkpoints/WePocketModel1.0-2B
```

**3. Launch the offline local Web workbench:**

```bash
python demos/airgap-doc-rag/app.py serve \
  --model ./checkpoints/WePocketModel1.0-2B \
  --local-files-only \
  --port 7860
```

Or use the one-command launcher (auto-detects `./checkpoints/WePocketModel1.0-2B` and `.venv`):

```bash
./demos/airgap-doc-rag/run.sh
```

---

### Option B: macOS Apple Silicon (`MLX` BF16, Zero PyTorch)

**1. Create an isolated MLX virtual environment (separate from PyTorch):**

```bash
python3 -m venv .venv-mlx
source .venv-mlx/bin/activate
python -m pip install -U pip huggingface_hub
```

**2. Download `WePocketModel1.0-2B-MLX` (includes official `runtime/`) and install its pinned MLX dependencies:**

```bash
# Optional mirror if Hugging Face is slow/rate-limited in your region:
# export HF_ENDPOINT=https://hf-mirror.com
hf download tencent/WePocketModel1.0-2B-MLX --local-dir ./checkpoints/WePocketModel1.0-2B-MLX
python -m pip install -r ./checkpoints/WePocketModel1.0-2B-MLX/requirements.txt
```

**3. Launch the offline local Web workbench (`wepm_backend.py` auto-detects MLX and serializes Metal calls on a dedicated worker thread):**

```bash
python demos/airgap-doc-rag/app.py serve \
  --model ./checkpoints/WePocketModel1.0-2B-MLX \
  --local-files-only \
  --port 7860
```

Or simply run:

```bash
./demos/airgap-doc-rag/run.sh
```

---

### Using the Web Workbench

Open **`http://127.0.0.1:7860`** in your browser:
1. **`Search & Verify`:** Ask questions, short keywords (`拓扑`), or corner subnet IPs (`10.88.10.10`); inspect real-time `/api/ask-stream` stage updates, click inline `[Page N]` citations to jump the resizable right-hand slide preview (`150% Zoom` / full-screen), and review J-slot reranking bars & MGVB savings.
2. **`Screenshot & Diff`:** Drop a cropped screenshot (or click the one-click topology/pricing crop presets) to trace its source PPTX/PDF file and page in `~0.17s`, or diff any two document revisions side by side.
3. **`Page Extract`:** Convert dense pricing/spec tables to clean Markdown, extract compliance rules, or run custom single-page queries.
4. **Offline Upload & Auto-Tagging:** Drag & drop `.pdf`, `.pptx`, `.docx`, or image files into the left sidebar (or import the bundled V2 PPTX / travel PDF fixtures) — pages are automatically split, 5-view indexed, and categorized via `J-slot (choice)`.

---

### CLI Single Query, Evaluation Suite & Offline Unit Tests

```bash
# 1. Single CLI query (replace --model with ./checkpoints/WePocketModel1.0-2B-MLX on Mac)
python demos/airgap-doc-rag/app.py ask \
  --model ./checkpoints/WePocketModel1.0-2B \
  --local-files-only \
  --query "10.88.10.10"

# 2. Run bundled 9-query bilingual evaluation suite + export standalone HTML report
python demos/airgap-doc-rag/app.py eval \
  --model ./checkpoints/WePocketModel1.0-2B \
  --local-files-only \
  --json-out output/airgap_doc_rag_eval.json \
  --html-out output/airgap_doc_rag_report.html

# 3. Run offline unit tests (no GPU or model weights required)
python -m unittest discover -s demos/airgap-doc-rag/tests -v
```

#### Sample CLI Input & Expected Output

Running `app.py ask --query "10.88.10.10"` over the bundled 11-page fixture produces:

```text
[WePM Ready] model=./checkpoints/WePocketModel1.0-2B backend=transformers device=cuda:0 precision=torch.bfloat16 load=25.0s | indexed=11 pages (encoded=0, cached=11, 0.006s)

=== Query Result ===
Query:   10.88.10.10
Route:   single_page_qa | Sufficiency: L2 Sufficient
Stage 1+2a Candidates (Coarse -> J-Slot Rerank):
  - Page 02 [KEEP] #1->#1 | sim=0.69 | noul=0.9672 | Intranet AI Assistant Deployment Topology
MGVB:    992 -> 512 visual tokens (-48.4%)
Answer:  10.88.10.10 is the primary on-premise AI server IP in the isolated intranet topology; traffic routes via gateway 10.10.0.1 (HTTPS 443) with nightly 02:00 backup to 10.88.20.20 (3-minute failover) [Page 2].
```

### Local Cache & Temporary Files

- **Vector index cache:** Stored under `~/.cache/wepm-airgap-doc-rag/` keyed by SHA-256 of page images (override with `--index-cache <dir>`; delete the folder to reset).
- On compatible MLX runtimes, one question can reuse vision encoder outputs for up to four page images at a time. Visual compression and model decisions still run for each prompt. The features are discarded when the question finishes.
- **Uploaded files:** Rasterized into a process-scoped temporary directory that is automatically deleted when `serve` exits.

> **Untested optional paths:** `app.py` also accepts `WePocketModel1.0-4B`, CPU `GGUF` (`--device cpu --gguf-variant q4`), and `--mlx-quantize-bits 4`; these reuse official runtime interfaces and were not benchmarked on hardware in this submission.

## Directory Layout

```text
demos/airgap-doc-rag/
├── .gitignore
├── README.md
├── README_zh.md
├── run.sh                              # One-command launcher (auto-detects local checkpoint & venv)
├── app.py                              # Unified CLI (ask | eval | serve) with preflight input validation
├── engine.py                           # Multi-region hybrid recall + adaptive J-slot rerank/gate/auto-tag
├── wepm_backend.py                     # Resident adapter for CUDA/CPU Transformers, GGUF, and Apple MLX
├── report.py                           # Standalone interactive HTML inspection report renderer
├── server.py                           # Zero-dependency local HTTP server (`serve` + `/api/ask-stream`)
├── docs/                               # Real GPU workbench screenshots (~940 KB total)
│   ├── demo-grounded-qa-en.jpg
│   ├── demo-grounded-qa.jpg
│   ├── demo-abstain-guard.jpg
│   └── demo-screenshot-lookup.jpg
├── templates/
│   ├── report.html                     # Single-file HTML evaluation report template
│   └── workbench.html                  # 3-tab desktop workbench with resizable live document preview
├── sample_docs/                        # 11 procedural Apache-2.0 sample slides (~1.24 MiB)
├── sample_office_docs/                 # Bundled V2 PPTX, travel PDF & cropped screenshots (~574 KiB)
├── sample_queries.json                 # 9 bilingual golden evaluation queries
├── scripts/
│   ├── generate_sample_deck.py         # Reproducible slide generator
│   └── generate_sample_office_docs.py  # Reproducible OOXML .pptx, .pdf & crop generator
└── tests/
    ├── test_page_features.py           # MLX feature reuse and request isolation
    └── test_pipeline.py                # Cache, recall, streaming, preflight and MLX
```

## Verified Dual-Platform Results (`WePocketModel1.0-2B` BF16)

### Platform Summary: NVIDIA GB10 (CUDA) vs. Apple M3 Pro (MLX)

| Metric | NVIDIA GB10 (CUDA BF16) | Apple M3 Pro 18 GB (MLX BF16) |
| --- | --- | --- |
| **Resident model load (1x)** | `~25.0s` | **`4.80s`** cold / **`1.62s`** warm |
| **11-page × 5-view index (55 × 1024d)** | `12.1s` cold / `<0.01s` cached | **`53.1s`** cold / **`0.007s`** cached |
| **Per-query end-to-end latency** | `3.2s – 5.3s` | `14.2s – 36.7s` (mean `20.5s`) |
| **Peak physical memory** | ~5–6 GiB VRAM | `~9.0 GiB` unified memory (4.47 GB weights) |
| **MGVB visual token compression** | `-41.8%` to `-53.0%` | Consistent (`-41.8%` EN / `-54.5%` CN) |
| **9-query golden suite pass rate** | **`9 / 9`** (`gate=0.50`) | **`8 / 9`** (`gate=0.50`; see note on `cross_page_compare`) |

### Per-Query Evaluation Breakdown

| Query Case | GB10 CUDA (`noul` / Latency) | M3 Pro MLX (`noul` / Latency) | Verified Output Summary |
| --- | --- | --- | --- |
| **CN1. Pricing & floor table** *(P1)* | **P1 `98.8%`** (`4.93s`) | **P1 `98.9%`** (`17.53s`) | Pro `4,999 / 4,200 CNY`, Flagship `6,299 / 5,300 CNY`, dual-director sign-off |
| **CN2. Intranet topology** *(P2)* | **P2 `91.7%`** (`4.42s`) | **P2 `91.8%`** (`15.91s`) | Offline-only, `10.10.0.1` gateway, `3-min` backup failover |
| **CN3. Regional sales chart** *(P3)* | **P3 `97.7%`** (`4.33s`) | **P3 `97.7%`** (`16.25s`) | East China `4,800 units (40%)`, `2.1%` overall & `0.8%` Flagship return rate |
| **CN4. Stamped warranty** *(P4)* | **P4 `95.9%`** (`4.49s`) | **P4 `95.6%`** (`16.99s`) | `2-year` warranty, `580 CNY` screen repair, `30% -> 10%` cap rejection |
| **CN5. Out-of-scope guard** *(CN)* | `abstain` max `0.5%`, `0.0s` gen (`3.21s`) | `abstain` max `0.18%`, `0.0s` gen (`14.21s`) | Zero-decode early exit before generation |
| **EN1. Q3 revenue & p95** *(P6)* | **P6 `98.6%`** (`3.26s`) | **P6 `98.5%`** (`36.69s`*) | `$19.2M` revenue and `185 ms` p95 latency (`*`one-off Metal route jitter `17.4s`) |
| **EN2. Cross-lingual CN->EN** *(P9)* | **P9 `95.7%`** (`3.9s`) | **P9 `95.4%`** (`21.31s`) | APAC `46%`, `68,310` devices, `+34%` YoY |
| **EN3. Cross-page compare** *(P7+P10)* | **P7+P10** `cross_page_compare` (`5.26s`) | `abstain` — P7 `0.4971` vs `0.50` (`16.69s`) | Borderline BF16 delta (`-0.0029`) between PyTorch & MLX; `--gate-threshold 0.45` restores cross-page path |
| **EN4. Out-of-scope guard** *(EN)* | `abstain` max `3.8%`, `0.0s` gen | `abstain` max `3.87%`, `0.0s` gen (`30.00s`) | Zero-decode early exit after 6-page cascade check |

### Additional Verified Workflows (GB10 CUDA)

- **Short keyword & subnet IP lookup:** `拓扑` -> P2 (`97.5%`), `10.88.10.10` -> P2 (`96.7%`), `苏晴` -> P5 (`#2->#1 ↑1`, `2.67s–3.71s`).
- **Reverse Screenshot Provenance (`embed(image)`):** Cropped topology fragment -> located **`StarBook_Pro_Pricing_Topology_Handbook.pptx · Page 2/3` (`Page 2`, `99.6%`)** in **`0.169s`** (see screenshot 3).
- **Office Auto-Split + Ingest Auto-Tagging + V1/V2 Diff:** Importing `sample_pricing_v2_promo.pptx` (2 slides) auto-tagged **`[Pricing & Specs / Schedule & Plan]`** via `J-slot` and diffed against `Page 1` (`4,999 -> 4,699 CNY` Pro cut, `50 -> 30` unit threshold).

## Known Limitations

- **Latency profile on Apple Silicon MLX:** End-to-end time on M3 Pro is dominated by per-page J-slot cross-encoder gating (`6.1s–20.9s`) rather than embedding (`0.06s–0.21s`) or generation (`4.0s–6.3s`); lowering `--top-k` to `2–3` reduces latency proportionally on laptop GPUs. (Zero-verified abstain queries also short-circuit before routing/scoring to avoid redundant vision passes.)
- **BF16 boundary sensitivity:** Minor numeric differences between PyTorch CUDA and MLX BF16 can shift borderline `noul` scores around `0.50` (as seen on `cross_page_compare`: `0.4971` on MLX vs `>0.50` on CUDA); adjusting `--gate-threshold 0.45` resolves borderline multi-page recall.
- **Per-call image budget:** WePM's `decide()` contract accepts at most 8 images per call; multi-page synthesis is capped at 3–4 verified slides and per-document rasterization defaults to 30 pages.
- **Dense tiny-font scans:** Regional cropping before upload is recommended to fit the fixed per-page MGVB visual token budget.

## Licensing & Asset Provenance

All code, templates, screenshots, and procedurally generated sample documents in `demos/airgap-doc-rag/` are original works released under the repository's [Apache License 2.0](../../LICENSE), containing zero third-party copyrighted assets, proprietary data, secrets, or personal information.
