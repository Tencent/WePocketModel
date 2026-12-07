# Screenshot2Calendar

[简体中文](README_zh.md)

Use local WePocketModel to extract an activity screenshot into an editable calendar draft. Recognized dates and times are filled in directly. Edit what needs changing, then download iCalendar (.ics) or JSON.

This independent demo uses the repository's Transformers runtime and a small Chinese-language web UI. It needs no database, campus application, map provider or cloud model API.

## Install

From the **repository root**, create a Python 3.12 environment and activate it.

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows Git Bash instead:
# source .venv/Scripts/activate
# Windows PowerShell instead:
# .venv\Scripts\Activate.ps1
```

Choose the PyTorch build for your device, following the [inference guide](../../inference/README.md). Install one of the following:

```bash
# CPU
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
# NVIDIA GPU alternative
# python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
```

Then install the shared dependencies and download the complete checkpoint.

```bash
python -m pip install -r demos/screenshot-to-calendar/requirements.txt
hf download tencent/WePocketModel1.0-2B --revision 68d8975772f76ea053ce9f696e47b185d51936b4 --local-dir checkpoints/WePocketModel1.0-2B
```

The initial package/model downloads need network access. Once complete, this app uses local weights without external services.

## Start

Sequential loading was used in the verified CPU and CUDA runs. Set this environment variable before starting:

```bash
# Linux / macOS / Git Bash:
export HF_DEACTIVATE_ASYNC_LOAD=1
# PowerShell instead:
# $env:HF_DEACTIVATE_ASYNC_LOAD = '1'
```

CPU:

```bash
python demos/screenshot-to-calendar/app.py --model checkpoints/WePocketModel1.0-2B --device cpu --threads 8
```

Verified RTX 4050 Laptop GPU, 6 GB configuration:

```bash
python demos/screenshot-to-calendar/app.py --model checkpoints/WePocketModel1.0-2B --device cuda:0 --min-free-gib 4.7 --threads 8
```

Open **http://127.0.0.1:8094** after Ready appears. The page indicates CPU or GPU; stop with Ctrl+C.

The runtime's default CUDA gate is checkpoint bytes plus 2 GiB: about 6.16 GiB for this checkpoint, above this card's 6 GiB capacity. The explicit 4.7 GiB override was tested on the samples below; it changes the preflight gate, not actual memory consumption, and cannot guarantee every input fits. Leave adequate GPU memory available. CPU remains the default. Loading on a busy system can also exhaust host memory.

## Use

- **Choose or drop an image:** PNG, JPEG or WebP, up to 8 MiB and 30 million pixels. Click 识别截图 to extract it.
- **Paste a screenshot:** use the system screenshot tool and Ctrl+V, or click 粘贴截图. Pasted images are recognized automatically. Clipboard-button permission may be required; ordinary text paste in form fields still works.
- **Capture a window/screen:** click 截图识别 and choose the source in the browser's picker. The app captures one frame, stops sharing all tracks, and recognizes the image. Cancelling preserves the old draft. Audio is not requested. If capture is unsupported, use system screenshot plus paste.
- **Edit and download:** recognized fields are already filled, including midnight and multi-day ranges. You can change them directly and download without an extra confirmation checkbox. Missing or conflicting fields are flagged for editing; registration remains separate.
- **Date-only notices:** full dates without clocks become an all-day event. End date is inclusive in the form/JSON; .ics converts it to the next-day exclusive DTEND. A sole date becomes one day. Toggle 全天 off to add clocks. Any already recognized clock is retained when switching back from the date-only view.
- **Compare evidence:** the original image can be enlarged, and the source activity/registration times and raw model text remain available. A long event window may need shortening to the slot you plan to attend.

An interval may appear in start, end or event-time output, such as 2026年11月11日14:00 至 11月11日17:30. It is split into both editable endpoints; omitted end years/dates use explicit temporal evidence, never the title or today's date. Fully specified endpoint years take precedence. Ambiguous year rollovers stay unresolved while retaining the known start. Raw source fields are preserved for comparison.

JSON includes title, location, start, end, all_day, utc_offset, notes and confirmed. Timed values contain an explicit fixed UTC offset. All-day values are dates, with utc_offset null. Clicking download is the explicit export action; the API's confirmed field records that action. No calendar account is modified.

## Samples and measured results

The five original fictional notices, source generator and human-authored expectations are in [samples/](samples/). No private input or generated model output is committed.

Verified on Windows 11, Intel i7-14650HX, 32 GB RAM, RTX 4050 Laptop GPU 6 GB, Python 3.12.4, PyTorch 2.10.0+cu128, Transformers 5.3.0, eight CPU threads and the pinned 2B checkpoint. All five real HTTP checks matched:

- date-only.png: 2.2 s, dates filled as an all-day range without inventing clocks.
- abbreviated-range.png: omitted-year interval with start/end fields expected at 2026-11-11 14:00 and 17:30.
- lecture.png: 3.9 s, precise editable event slot and separate registration deadline.
- window.png: 4.7 s, original midnight/multi-day times retained in the editable form.
- incomplete.png: 2.0 s, known title/location retained, missing year/clocks left unresolved.

These are resident-model request wall times from one small run. First GPU execution in a separate probe took 9.3 s for lecture.png. That probe measured 4.30 GiB peak PyTorch allocated memory and 4.42 GiB reserved memory on the original three samples, excluding driver/display/other applications. The earlier CPU baseline took approximately 28/33/21 s on those three inputs. These examples do not establish general accuracy or latency guarantees.

## Verify

```bash
cd demos/screenshot-to-calendar
python -m unittest discover -s tests -v
```

The 46 unit/HTTP/configuration tests do not load weights. HTTP tests inject OCR for transport/export behavior. Date tests cover partial evidence, date/clock precision, conflicts, midnight/multi-day preservation, abbreviated intervals under any time label, explicit year precedence and all-day calendar semantics. A browser replay of the reported combined-start output verifies both input values and unchanged/edited calendar exports.

Start the real server, then run from the repository root:

```bash
python demos/screenshot-to-calendar/tests/real_model_smoke.py --output results/screenshot-calendar-check.json
```

The script records raw model output, draft fields, exact expected comparisons, source dates and times. A mismatch exits nonzero. Generated evidence stays outside the demo directory.

Browser checks covered image drag/drop, paste, editable times, real HTTP exports and independent icalendar parsing, desktop/mobile layouts, capture-track cleanup and cancelled capture. The automated capture test uses a controlled video stream; the real operating-system picker requires user selection. A separate browser-to-GPU-model check uses a private screenshot, which is not redistributed.

Regenerate the fictional inputs using a Chinese font you are licensed to use; no font file is bundled:

```bash
python demos/screenshot-to-calendar/samples/generate_samples.py --font /path/to/chinese-font.ttf
```

## Limits and license

Models can omit or invent information; compare against the image before downloading. Relative/yearless dates and unrecognized formats require edits. Fixed UTC offsets do not calculate daylight-saving transitions; use the offset valid on the event date. This example exports one event, without recurrence.

The server binds only 127.0.0.1 and processes one model request at a time. Images, drafts and downloads are not persisted on server disk. Browser waiting is capped at five minutes; closing the page does not cancel native model computation. Capture/clipboard features depend on browser support and permissions.

Original demo code and fictional notices use the repository [LICENSE](../../LICENSE). No personal screenshot, third-party photo, weight file, credential or machine-specific path is included.
