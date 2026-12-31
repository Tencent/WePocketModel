# Moments Grid (`demos/moments-grid`)

[中文](README_zh.md)

**Moments Grid** simulates the WeChat Moments posting flow in your browser. After a trip or a gathering, open the camera menu in the simulated feed, choose **WePM 智能选片** (Smart Selection), and describe what you want to share. WePocketModel (WePM) groups burst shots, selects and arranges photos, and writes a short Chinese caption.

Choose **9, 6, 4, 3, or 1 photo**, or select **Auto** to let the app recommend a count based on the available scenes. For example, you can request a seaside weekend grid with two portraits and no sunsets, or choose four photos for a 2×2 layout.

**Publish** previews the post on the local timeline. To share it on WeChat, export the photos, select them in numbered order in WeChat, and paste the caption.

---

## Use Case & WePM Capabilities

Moments Grid keeps **one WePM model resident in memory** and coordinates all three native WePM capabilities in a single local workflow:

| WePM Capability | Role in Moments Grid |
| --- | --- |
| **`embed` (1024-dim L2)** | Encodes EXIF-corrected full frames, theme prompts, exclude terms, and 5 category anchors. Powers anti-chain-drift burst clustering, batch min-max normalized theme scoring, explicit exclude-word penalties, zero-shot category screening, and the visual similarity matrix used for diversity & layout. |
| **`decide` (J-slot `choice` + `score`)** | Two-stage funnel to control serial latency: runs `choice` verification only on low-margin ambiguous categories (`top1 - top2 < 0.03`), and runs 5-level ordinal `score` (`0`–`4`) on burst representatives to compute expected suitability `qualityScore`. |
| **`generate`** | Composes the arranged grid into a single `≤ 1500px` contact sheet and generates a 1–2 sentence Chinese Moments caption across 4 styles (`casual`, `minimal`, `travel`, `witty`), with anti-repeat prompt injection (`avoidText` + rotating perspective hints) to reduce repeated phrasing. |

---

## Visual Walkthrough & Basic Operations

Desktop view shows a WeChat-style phone simulator on the left and a live **WePM Inference Inspector** on the right (mobile/narrow viewports automatically focus on the phone UI).

### 1. Entry Point & Ready State
Open the app to the Moments timeline. Click the top-right camera icon (`📷`) to open the native-style ActionSheet and select **`WePM 智能选片`** (or trigger one of the 3 preset scenarios in the right-hand panel). The header badge displays the active model and precision (e.g. `WePocketModel1.0-2B · CUDA BF16`).

![Moments feed and camera ActionSheet](docs/01_feed_actionsheet.jpg)

### 2. Photo Selection & Curation Intent
Browse the 4-column scrollable album (45 built-in samples, or click the top title dropdown to upload local photos from disk), toggle individual photos or select/clear all, then configure:
- **Theme box (top input)**: Natural-language theme such as `海边周末，风景为主` or `美食打卡` (drives `embed` recall, `decide` scoring, and `generate` captioning).
- **Grid size**: `自动` (Auto) / `9格` / `6格` / `4格` / `3格` / `1格`.
- **Portrait quota (`人像`)**: Target number of portrait photos (`0–9`).
- **Exclude box (bottom-right input)**: Optional unwanted subjects separated by commas or spaces (e.g. `日落`), explicitly penalized rather than inverted by embeddings.

Click **`智能选片`** to start streaming SSE curation progress (cancellable at any time).

![45-photo scrollable selector and intent controls](docs/02_select_intent.jpg)

### 3. Photo Layout & Live `Embed` Inspection
The Python server counts locks before choosing a grid size. It prefers one representative per burst and can use another clear, non-excluded shot to fill the grid or meet the closest feasible portrait count. When a burst falls outside the scoring window, its other shots inherit the representative’s estimate regardless of selection order. Explicit locks take priority. If nothing qualifies, the single-photo fallback still applies.

Selection is heuristic. After the greedy pass, the server considers one replacement. It accepts a higher total score only if the best layout costs no more. **For a fixed selection**, it keeps locks and the 3×3 center choice in place and minimizes the sum of cosine similarity plus 0.15 for matching categories across horizontal and vertical neighbors. At most 8! layouts are possible. Ties favor less movement from chronological order.
- **Drag and drop** any unlocked tile to swap positions (full Undo history supported).
- The right-side **`Embed`** tab shows the collapsed burst groups and their cosine similarities and normalized theme score histogram.

![Curated 9-grid editor and Embed inspector](docs/03_compose_embed.jpg)

### 4. Lock C-Slot, Single-Slot Replacement & Live `Decide` Inspection
Tap any grid cell to open the bottom detail drawer:
- Inspect the **uncropped original-aspect photo**, timestamp, suitability score, and manually override its category if desired (immediately synced to the backend).
- **Lock / Unlock (`锁定此格`)** favorite photos (such as the center slot) so edits never displace them.
- **Replace a single slot (`换一张`)** by default ranking, specific category (`换街景` / `换人像` / `换风景` / `换美食`), or same-group burst alternatives (`同组连拍`) in milliseconds using cached embeddings—while keeping all other slots untouched.
- The right-side **`Decide`** tab updates in sync, visualizing the `0–4` score probability distribution and the 4-term candidate score breakdown.

![Single-slot replacement drawer and Decide score breakdown](docs/04_slot_drawer_decide.jpg)

### 5. Multi-Style Captions (`Generate`) & Ordered ZIP Export
- Switch between 4 caption styles (`松弛日常` / `极简金句` / `旅行记录` / `幽默俏皮`) or click **`✨ 换一句`** to request another version. Manual edits are protected from silent overwrites.
- Click **`导出真实发圈包`** (or the right-side **`导出顺序原图包`**) to preview a reference sheet numbered from `01` in posting order, copy the caption, and download `WePM-Moments.zip` containing the numbered photos (EXIF-corrected JPEGs when using the Python server), `reference.jpg`, and UTF-8 `caption.txt`.
- The **`Generate`** tab displays a contact sheet of the current layout along with latency.

![Export modal and Generate contact sheet tab](docs/05_export_generate.jpg)

### 6. Publish Preview on Timeline
Click **`发表`** (Publish) to preview the selected photos and caption at the top of the simulated timeline. Open any photo at full size, or try likes and comments locally.

![Published 9-grid post on Moments timeline](docs/06_published_feed.jpg)

---

## Requirements & Setup

- **Python**: 3.10–3.13
- **Dependencies**: Reuses the repository's existing [`inference/requirements.txt`](../../inference/requirements.txt) (`torch`, `transformers`, `Pillow`, `pillow-heif`, `numpy`, `safetensors`). **No extra web framework dependencies** are required—the HTTP/SSE server, multipart parser, and ZIP exporter use Python standard library only.
- **Network / Privacy**: Completely local and offline once model weights are present (`--local-files-only`). No external APIs or cloud services are called. By default the server binds strictly to `127.0.0.1`; uploaded photos live in temporary session folders that are cleaned up by TTL and on process exit.

Install base repository inference dependencies (if not already installed):

```bash
pip install -r inference/requirements.txt
```

---

## Running the Demo

Run all commands from the **repository root**:

### Option 1: Real WePM Transformers Checkpoint (Local / Offline — Recommended)

```bash
# NVIDIA CUDA (BF16) or CPU (FP32) auto-detection with local checkpoint
python demos/moments-grid/app.py \
  --model checkpoints/WePocketModel1.0-2B \
  --device auto \
  --local-files-only \
  --port 8000
```

You can also point `--model` to `checkpoints/WePocketModel1.0-4B` or a Hugging Face repo ID (`tencent/WePocketModel1.0-2B` without `--local-files-only`).

### Option 2: CPU GGUF Bundle (Auto-Detected via `bundle.json`)

```bash
python demos/moments-grid/app.py \
  --model checkpoints/WePocketModel1.0-2B-GGUF \
  --device cpu \
  --gguf-variant q4 \
  --threads 8 \
  --host 0.0.0.0 \
  --port 8000
```

*(Using `--host 0.0.0.0` lets you preview the mobile layout from a phone on the same LAN.)*

### Option 3: Zero-Weight `--mock` Mode (Instant UI/API Verification)

```bash
python demos/moments-grid/app.py --mock --port 8000
```

After starting any of these modes, open the [local demo](http://127.0.0.1:8000/). The `--mock` flag runs a simulated Python backend over HTTP and SSE. Open the [browser-only mock](http://127.0.0.1:8000/?mode=mock) to simulate selection in the browser without calling the inference backend.

### CLI Arguments

| Flag | Default | Description |
| --- | --- | --- |
| `--model` | `tencent/WePocketModel1.0-2B` | Local checkpoint dir, GGUF bundle dir (`bundle.json`), or HF repo ID |
| `--device` | `auto` | `auto` (CUDA BF16 if available, else CPU FP32), `cuda`, or `cpu` |
| `--gguf-variant` | `q4` | GGUF language precision (`q4` or `bf16`) when loading a GGUF bundle |
| `--threads` | `8` | CPU inference thread count |
| `--local-files-only` | `false` | Strictly offline checkpoint loading |
| `--trust-model-code` | `false` | Execute checkpoint `runtime_sources/` Python code |
| `--mock` | `false` | Run with deterministic `MockBackend` (no weights required) |
| `--no-cache` | `false` | Disable in-memory + `.cache/` disk embedding/score cache |
| `--host` | `127.0.0.1` | Bind address (`0.0.0.0` for LAN access) |
| `--port` | `8000` | HTTP server port |
| `--sample-dir` | `demos/moments-grid/sample_photos` | Directory containing built-in samples & `manifest.json` |

---

## Tested Environment & Benchmark Results

Verified on **Windows + NVIDIA GeForce RTX 5080 (16 GiB VRAM)**, **Python 3.12.15**, **PyTorch 2.10.0+cu128**, running **`WePocketModel1.0-2B`** (`CUDA BF16`, `--local-files-only`).

### Sample Input
- **Built-in dataset**: `demos/moments-grid/sample_photos/` (45 sanitized JPEGs + `manifest.json`, covering coastal scenery, portraits, street scenes, food, animals, night/aurora, 3 burst groups, 2 sunset distractors, and 1 motion-blurred frame).
- **Curation request**: Theme `海边周末，风景为主`, Exclude `日落`, Target `9` slots, Portraits `2`, Style `casual`, Location `青岛 · 小麦岛`.

### Measured Output & Latency (Cold Uncached `--no-cache`, 24-photo Seaside Subset)

| Stage / Endpoint | Measured Latency | Observed Result |
| --- | --- | --- |
| Model load (`WePocketModel1.0-2B`) | `21.56 s` cold / `9.52 s` warm | `CUDA BF16`, `14.63/15.92 GiB free` |
| Full SSE Curate (`POST /api/curate` + SSE) | **`6.88 s`** total | 44 SSE progress events, 0 warnings |
| ↳ `embed` (24 images + 7 text prompts) | `4.20 s` | Collapsed 24 → 16 independent groups (all 3 burst groups matched accurately) |
| ↳ `decide` (16 representatives) | `1.45 s` | Picked exactly 2 portraits, excluded both sunsets (`excludePenalty` `0.935` / `1.000`), filtered blur shot (`sharpness=0.186`), auto-placed lighthouse in C-slot |
| ↳ `generate` (3×3 contact sheet caption) | `1.14 s` | `周末去青岛小麦岛，海风很温柔，阳光很好，和闺蜜在海边吹着风，拍了好多照片。` |
| Single-slot replacement (`/api/slot/candidates`) | **`15.0 ms`** | Cache-backed, zero model calls |
| Anti-repeat caption (`✨ 换一句` with `avoidText`) | `1.14 s` | `阳光把海风揉成碎金，铺在青石巷和船头。 小麦岛的风，是海与光私藏的温柔。` |
| Minimal caption (no location provided) | `0.75 s` | `海风把日子吹成糖，把心情吹成海。` (no hallucinated places) |
| ZIP export (`/api/export`) | **`78.0 ms`** | `1.14 MB` ZIP with `01_*.jpg … 09_*.jpg`, `reference.jpg`, `caption.txt` |

The cache reuses image embeddings across requests. Suitability scores are cached by model, photo, and theme. Changing the theme can trigger a new scoring pass.

---

## Automated Tests & Sample Utilities

The unit and HTTP/SSE integration tests run without model weights. They include an exhaustive layout reference for all five grid sizes.

```bash
python -m unittest discover -s demos/moments-grid/tests -v
```

Prepare or validate custom sample photo directories (applies `exif_transpose`, resizes long edge `≤ 1200px`, strips GPS/EXIF metadata, checks total size):

```bash
# Validate existing sample_photos/
python demos/moments-grid/scripts/prepare_samples.py --check demos/moments-grid/sample_photos

# Use an empty output directory. The script removes existing JPGs there.
# Verify the generated source and license fields before sharing your photos.
python demos/moments-grid/scripts/prepare_samples.py --input-dir /path/to/raw_photos --output-dir /path/to/empty_sample_dir
```

---

## Directory Structure

```text
demos/moments-grid/
├── README.md / README_zh.md   # Bilingual documentation
├── app.py                     # CLI entry & stdlib HTTP/SSE server
├── wepm_backend.py            # Transformers / GGUF / Mock / MLX(reserved) adapters
├── media.py                   # EXIF transpose, sharpness, thumbnails, contact sheets
├── pipeline.py                # Clustering, funnel, selection, exact layout, captions
├── cache_store.py             # Memory + .cache/ disk cache & session lifecycle
├── export_pack.py             # 01–09 ordered ZIP bundle builder
├── scripts/prepare_samples.py # Sample resizing, EXIF stripping & validation
├── sample_photos/             # 45 sanitized sample images + manifest.json
├── web/                       # Zero-build static ES Module frontend
├── docs/                      # Walkthrough screenshots
└── tests/                     # Unit & --mock server integration tests
```

---

## Known Limitations

- **No facial identity recognition**: The portrait quota counts person-centric photos in general. To guarantee a specific selfie or group photo is included, lock it manually in the grid.
- **Single-request inference**: `WePMRuntime` runs `batch_size=1` serialized by a global lock; CPU FP32 without GGUF is significantly slower than CUDA BF16 on large albums (disk `.cache/` mitigates repeat runs).
- **Browser export vs. native WeChat sharing**: Web browsers cannot directly invoke WeChat's native multi-image share sheet. The ordered ZIP + numbered `reference.jpg` + one-click caption copy provides a deterministic posting workflow.

---

## Licensing & Asset Credits

- **Code & Documentation**: Distributed under the repository's [Apache-2.0 License](../../LICENSE).
- **Sample Images (`sample_photos/`)**: All sample images are resized and stripped of EXIF/GPS metadata. See [`sample_photos/manifest.json`](sample_photos/manifest.json) for full per-file provenance:
  - **`01`–`36`** (derived from `web/travel.jpg` and `web/life.jpg`, OpenAI ImageGen): **Apache-2.0**.
  - **`37`–`45`** (Wikimedia Commons photographs): **CC0-1.0** (Public Domain Dedication):
    - `37_elephant.jpg` — Swethasakthivel ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Elephant_animal.jpg))
    - `38_red_panda.jpg` — Mathias Appel ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Red_Panda_(24685085159).jpg))
    - `39_hot_air_balloons.jpg` — Bonnie Moreland ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Hot_Air_Balloon_over_Lake.jpg))
    - `40_tulip_field.jpg` — Alabama Extension ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Field_of_yellow_and_pink_tulips_in_bloom.jpg))
    - `41_waterfall_iceland.jpg` — Netha Hussain ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Reykjafoss_Waterfall,_Iceland_01.jpg))
    - `42_steam_locomotive.jpg` — Tuskönils ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:FE_Steam_locomotive_no_18,_Ecuador,_2016.jpg))
    - `43_sushi_platter.jpg` — Mojmir Churavy ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Sushi_Plate_in_Organic_Sushi_Prague_4.jpg))
    - `44_windmills_netherlands.jpg` — Alf van Beem ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Dutch_windmill_at_Kinderdijk_pic26.JPG))
    - `45_northern_lights_norway.jpg` — Sebastian Kowalski ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Northern_Lights_at_Lauklines_Norway.jpg))
