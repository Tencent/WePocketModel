# Screenshot2Calendar

[简体中文](README_zh.md)

Turn an activity screenshot into an editable calendar draft using local WePocketModel generation. Compare the image with the extracted text, confirm your actual participation slot and UTC offset, then download an iCalendar (.ics) or JSON file.

The demo is independent of any campus application, database, map provider or cloud model API. It reuses the repository's Transformers runtime, loads one model for repeated requests, and serves a small Chinese-language web interface on loopback.

## Run

Run these commands from the **repository root** with Python 3.12. For CPU inference, install the CPU PyTorch build first, as in the [inference guide](../../inference/README.md).

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows Git Bash instead:
# source .venv/Scripts/activate
# Windows PowerShell instead:
# .venv\Scripts\Activate.ps1

python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r demos/screenshot-to-calendar/requirements.txt

hf download tencent/WePocketModel1.0-2B --revision 68d8975772f76ea053ce9f696e47b185d51936b4 --local-dir checkpoints/WePocketModel1.0-2B

# Sequential weight loading was used in the verified run (Bash):
export HF_DEACTIVATE_ASYNC_LOAD=1
# Windows PowerShell instead:
# $env:HF_DEACTIVATE_ASYNC_LOAD = '1'
python demos/screenshot-to-calendar/app.py --model checkpoints/WePocketModel1.0-2B --device cpu --threads 8
```

Open **http://127.0.0.1:8094** after the terminal prints Ready. Stop with Ctrl+C. The model download requires Hugging Face access. Once a complete local checkpoint and the dependencies are installed, inference needs no network service. Model loading on CPU needs substantial free system memory in addition to the weights on disk.

For CUDA, install the appropriate PyTorch build following the inference guide and use --device cuda:0. The demo accepts a complete local compatible Transformers checkpoint. CPU/CUDA share the repository runtime; only environments explicitly listed in the verification section have been tested for this demo.

## Try the workflow

1. Choose a PNG, JPEG or WebP file, or click one of the three bundled examples.
2. Click **识别截图** to run WePM locally. Keep the original image visible; click it to enlarge.
3. Check the title, location and actual start/end times. Expand the source evidence to compare activity dates, registration dates and raw OCR.
4. Confirm the fixed UTC offset for the event date. +08:00 is China Standard Time.
5. Check the confirmation box and download .ics or JSON. Changing a field or selecting another image invalidates confirmation.

A multi-day activity window is not automatically a personal attendance slot. Midnight, multi-day, invalid, missing or conflicting source times leave both participation fields blank. Registration dates remain source evidence and are never used as the event's start/end. You can enter a confirmed cross-day slot manually.

JSON contains title, location, start, end, utc_offset, notes and confirmed. The start/end strings include the offset, so another application can consume the confirmed event without depending on this web UI. Exporting creates a download; it does not write to a calendar account.

## Examples and expected behavior

The PNGs in [samples/](samples/) are original, fictional Chinese notices. Their human-authored source text and expected draft fields are in [manifest.json](samples/manifest.json).

- **lecture.png** — a precise January 9, 2027, 14:00–16:00 slot, with an earlier registration deadline. Suggest the event slot, retain the registration deadline separately.
- **window.png** — a February 1–10 activity window at midnight, with January registration dates. Keep the actual participation slot blank.
- **incomplete.png** — March 6 in the afternoon, without a year or precise clocks. Keep the participation slot blank and ask the user to fill it in.

These are expected behaviors, not an accuracy benchmark. See the observed real-model verification results below.

To regenerate the PNGs, supply a local Chinese TrueType font that you are licensed to use. No font file is redistributed:

```bash
python demos/screenshot-to-calendar/samples/generate_samples.py --font /path/to/chinese-font.ttf
```

## Verification

Local implementation checks on 2026-12-06 used Windows 11, Intel Core i7-14650HX, 32 GB RAM, Python 3.12.4 and Pillow 12.3.0. All 24 demo unit/HTTP tests and the existing 4 inference contract tests passed. Chromium desktop and 390-pixel mobile checks covered retry, confirmation invalidation, source windows and downloads using a deterministic injected OCR function. The downloaded calendar was separately parsed with icalendar 7.3.2. That parser is a validation-only tool, not a demo dependency.

The pinned 2B checkpoint was also verified through the actual HTTP server with PyTorch 2.10.0 CPU, Transformers 5.3.0, eight CPU threads and HF_DEACTIVATE_ASYNC_LOAD=1. All five expected draft fields matched on each of the three samples. The window sample's original start/end dates also matched, independently of the empty participation fields.

- lecture.png: 28.4 seconds; correct title, location, actual slot and separate registration deadline.
- window.png: 32.8 seconds; correct original activity/registration windows, participation fields left blank.
- incomplete.png: 20.6 seconds; correct title/location, no invented year or participation slot.

Times are HTTP request wall times with the model already loaded. These three synthetic inputs are a small reproducibility check, not a general OCR accuracy or latency benchmark. A free-form extraction prompt omitted fields on these same images; the shipped prompt specifies the five labelled fields. Parsing accepts values on the following line and semicolon-separated labels while keeping raw model text visible.

An additional local activity screenshot was checked through Chromium and the real resident model, without mocked OCR or API responses. Its source windows were retained, actual participation was left blank, and a manually entered test slot was exported and independently parsed. This private input and its generated artifacts are not redistributed; the bundled fictional notices provide the reproducible examples.

Startup initially failed with a native Windows access violation during weight conversion on a busier system; one attempt nearly exhausted available commit memory. It succeeded after memory was freed, using sequential loading, with about 14.4 GiB physical memory available before startup. This is an observed environment, not a minimum-memory guarantee. Keep substantial memory available and see terminal diagnostics if loading fails.

Run lightweight tests without downloading/loading a model:

```bash
cd demos/screenshot-to-calendar
python -m unittest discover -s tests -v
```

The HTTP tests inject a deterministic extractor; they test upload validation, failures, concurrency rejection and exports, not model accuracy. The parser/export tests cover conflicting evidence, incomplete dates, UTC conversion, UTF-8 line folding and text escaping.

For an explicit real-model check, start the normal server first, then run from the repository root:

```bash
python demos/screenshot-to-calendar/tests/real_model_smoke.py --output results/screenshot-calendar-check.json
```

The check sends all three samples through the real HTTP endpoint, records raw model text, parsed fields, exact expected-field comparisons and timings. It also checks the window's source dates against expected_source in the manifest, so empty participation fields cannot hide a missing source interval. It exits nonzero on a mismatch. Review the saved evidence rather than interpreting a parser test as OCR accuracy. Generated evidence belongs outside this demo directory and is not included in the contribution.

## Limitations and local behavior

- Model OCR can omit or invent information. Source evidence reflects model output, so human comparison with the original image is required.
- Automatic time suggestions support full-year numeric dates or Chinese year/month/day dates with explicit HH:MM[:SS], and explicitly labelled same-day ranges. Relative dates, yearless dates, prose clocks, multiple events and other formats require manual review.
- Fixed UTC offsets are explicit. The demo does not resolve IANA time zones or calculate daylight-saving transitions. Set the offset valid on the event date.
- The export is one timed event. End must be later than start. Repeated events and all-day events are outside this example.
- Maximum upload is 8 MiB and 30 million pixels. Images stay in memory and are not saved to server disk. The app does not persist drafts, uploads or calendar files.
- The server binds 127.0.0.1, allows one model request at a time, and rejects a second with a retry message. It is a local demo server, with no multi-user deployment configuration.
- Browser waiting is capped at five minutes. Closing the page or abandoning a request does not cancel native model computation; a busy model may need time to finish.
- Startup/model exceptions appear in the terminal. If loading fails on a busy machine, make memory available before retrying. CPU FP32 memory consumption and loading overhead exceed the BF16 checkpoint size.

## Code and license

- app.py — loopback HTTP server, in-memory image validation, resident WePM adapter.
- extraction.py — conservative suggestions with original OCR evidence.
- calendar_export.py — confirmed event validation, JSON contract and RFC 5545-style UTC calendar serialization.
- web/ — static interface; no CDN, bundler or additional web framework.
- samples/ — fictional inputs, generation source and expected behavior.
- tests/ — unit/HTTP tests and opt-in real-model check.

The original demo code and fictional sample notices use the repository [LICENSE](../../LICENSE). No personal screenshot, third-party photograph, model weights, credentials or machine-specific path is included. The sample generator uses an externally supplied font only for rendering; no font asset is bundled.
