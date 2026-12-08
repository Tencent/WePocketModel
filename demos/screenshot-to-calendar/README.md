# Screenshot2Calendar

[简体中文](README_zh.md)

Use local WePocketModel to extract an activity screenshot into an editable calendar draft. Recognized dates and times are filled in directly. Edit what needs changing, then download iCalendar (.ics) or JSON.

This independent demo uses the repository's Transformers runtime and a Chinese-language web UI with a month calendar and selected-day agenda. Python's built-in SQLite stores saved events; no database service, campus application, map provider or cloud model API is needed.

[View case visualizations](#case-visualizations)

## Install

From the **repository root**, create a Python 3.12 environment and activate it. Windows calendar persistence requires Python 3.12.4 or newer for private-directory access control.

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

## Local calendar and persistence

The home view shows a Monday-first month calendar and the selected day's agenda. Click a date number or the cell's blank area to open a new event with that date prefilled and select its agenda; cancelling saves nothing. Arrow keys select dates, and Enter/Space creates an event. Open an existing event to edit, delete or download its saved .ics. On the extraction view, 保存到日历 saves the form; subsequent saves update the same event. Choosing another image or running extraction again starts a new record. Standalone export remains available.

SQLite runs inside the existing Python web process. Events survive browser closure, refresh and server restart.

The selected date is retained in the URL and a local browser view preference, so reload/reopen restores the month and selected-day agenda. Today returns to the current date. An explicit URL date takes precedence. URL restoration still works when browser storage is blocked. These are view preferences only; event records are always read from SQLite.

Default files:

- Windows: `%LOCALAPPDATA%/WePM/Screenshot2Calendar/calendar.sqlite3`
- macOS: `~/Library/Application Support/WePM/Screenshot2Calendar/calendar.sqlite3`
- Linux: `${XDG_DATA_HOME:-~/.local/share}/wepm-screenshot-calendar/calendar.sqlite3`

Use `--data-dir /path/to/private-folder` for an application-owned private directory. Symlinks and Windows junctions are rejected. New directories use 0700; POSIX database files use 0600. Windows access is restricted to the current user, SYSTEM and administrators. Existing directories/files with broad permissions are rejected without rewriting their ACLs. The terminal prints the actual database path. It is never served as a static file and should not be committed to Git.

Basic protections include loopback-only binding, Host/Origin checks, a random same-origin calendar session token, a custom write header, bounded validated input, parameterized SQL and CSP. Other websites cannot directly read or modify this calendar. This is not a multi-user login system and does not defend against programs running as the same OS user or administrators. SQLite data is **local plaintext**, not encrypted. Only explicitly saved event fields are stored; uploaded images and raw model output are not. Deletion has no trash. Use 备份 JSON to export all events/notes and protect that backup. Backup import is not included.

Identical retried creations do not create duplicates. Updates/deletes check record versions; stale pages cannot overwrite newer changes. Conflicts preserve editor input for comparison with the latest record. Retrying a creation after a lost response recovers the same record; changed retry contents require checking the conflict. Foreign or newer-version databases are rejected and preserved.

The calendar supports years 0002–9998. Timed events are displayed in the browser's time zone; the editor retains their original wall time and fixed UTC offset. All-day ends are inclusive; timed ends are exclusive. A month query displays at most 1,000 records with an overflow warning; the full backup covers up to the application's 10,000-event storage limit. Week timelines, recurrence and cross-device synchronization are not included.

To view/edit saved events without loading weights or using GPU memory, only Pillow is needed in addition to Python:

```bash
python -m pip install Pillow==12.3.0
python demos/screenshot-to-calendar/app.py --calendar-only
```

Both modes share the default database. Stop the old service before reusing its port, or choose another `--port`.

## Extraction and export

- **Choose or drop an image:** PNG, JPEG or WebP, up to 8 MiB and 30 million pixels. Click 识别截图 to extract it.
- **Paste a screenshot:** use the system screenshot tool and Ctrl+V, or click 粘贴截图. Pasted images are recognized automatically. Clipboard-button permission may be required; ordinary text paste in form fields still works.
- **Capture a window/screen:** click 截图识别 and choose the source in the browser's picker. The app captures one frame, stops sharing all tracks, and recognizes the image. Cancelling preserves the old draft. Audio is not requested. If capture is unsupported, use system screenshot plus paste.
- **Edit and download:** recognized fields are already filled, including midnight and multi-day ranges. You can change them directly and download without an extra confirmation checkbox. Missing or conflicting fields are flagged for editing; registration remains separate.
- **Date-only notices:** full dates without clocks become an all-day event. End date is inclusive in the form/JSON; .ics converts it to the next-day exclusive DTEND. A sole date becomes one day. Toggle 全天 off to add clocks. Any already recognized clock is retained when switching back from the date-only view.
- **Compare evidence:** the original image can be enlarged, and the source activity/registration times and raw model text remain available. A long event window may need shortening to the slot you plan to attend.

An interval may appear in start, end or event-time output, such as 2026年11月11日14:00 至 11月11日17:30. It is split into both editable endpoints; omitted end years/dates use explicit temporal evidence, never the title or today's date. Fully specified endpoint years take precedence. Ambiguous year rollovers stay unresolved while retaining the known start. Raw source fields are preserved for comparison.

JSON includes title, location, start, end, all_day, utc_offset, notes and confirmed. Timed values contain an explicit fixed UTC offset. All-day values are dates, with utc_offset null. Clicking download is the explicit export action; the API's confirmed field records that action. No calendar account is modified.

## Case visualizations

These screenshots were captured on 2026-12-08 using live local WePocketModel1.0-2B inference on an RTX 4050 Laptop GPU. Each input is an original fictional notice from [samples/](samples/); output fields were checked against [manifest.json](samples/manifest.json) and were not manually rewritten. The UI is in Chinese. An isolated temporary SQLite database contains only the demonstration events. See [image provenance](docs/images/README.md). These individual cases do not establish general accuracy.

### 1. A notice with a precise event slot

[Lecture input](samples/lecture.png): the activity time is filled as **2027-01-09, 14:00–16:00**, ready to edit, save or export. The registration deadline **2027-01-08, 18:00** remains separate from the activity slot.

![Lecture notice on the left and recognized title, location and editable start/end times on the right](docs/images/case-lecture.png)

### 2. Dates without clocks become an all-day event

[Date-only input](samples/date-only.png): **2027-04-09 through 2027-04-11**, inclusive, is filled as an all-day event. No clock time is invented.

![Date-only notice recognized as an all-day event from April 9 through April 11](docs/images/case-date-only.png)

### 3. Incomplete time information stays unresolved

[Incomplete input](samples/incomplete.png): the notice says “March 6, afternoon” without a year or precise times. The title and location are retained, the original evidence remains visible, and start/end fields stay empty. Save/export remain disabled until the missing fields are supplied.

![Incomplete notice with retained title and location, visible source evidence, empty time fields and disabled save/export controls](docs/images/case-incomplete.png)

### 4. The saved event remains in the calendar after reload

After saving the date-only result and reloading the page, **社区开放日** appears on **April 9–11** in the month view and in the selected day's agenda. This is the same all-day result shown in case 2.

![Reloaded April calendar showing the saved all-day event on April 9, 10 and 11 and its selected-day agenda](docs/images/calendar-saved.png)

## Samples and measured results

The five original fictional notices, source generator and human-authored expectations are in [samples/](samples/). Public example results are illustrated above; private inputs, personal databases and raw validation logs are not committed.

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

Unit/HTTP/SQLite/configuration tests do not load weights. HTTP tests inject OCR for transport/export behavior. Date tests cover partial evidence, conflicts, midnight/multi-day preservation, abbreviated intervals, explicit year precedence and all-day semantics. Persistence tests cover restart, concurrent edits, retried creation, foreign/future schema preservation and Windows access control. A browser replay also covers the reported combined-start output.

Pure calendar/date checks need Node.js 18 or newer, without npm installation:

```bash
node --test tests/test_calendar_model.mjs
```

Optional browser integration checks require separate Playwright/Chromium installation:

```bash
python -m pip install playwright
python -m playwright install chromium
python tests/browser_calendar.py
python tests/browser_calendar_state.py
```

The first script uses controlled OCR and real HTTP/SQLite to verify creation, editing, two-page conflicts, OCR saving/updating, backup, export, deletion, server restart, and desktop/mobile layout. The second covers an event in a different month across reload/reopen, explicit URL dates, blocked browser storage and server restart. These do not measure model accuracy. `--browser PATH` selects an existing Chromium; the first script's `--artifacts PATH` sets its screenshot directory (default: system temp).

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

The server binds only 127.0.0.1 and processes one model request at a time. Unsaved drafts remain in the page; uploaded images, raw model responses and exports are not stored on server disk. Explicitly saved events are persisted in local SQLite. Browser waiting is capped at five minutes; closing the page does not cancel native model computation. Capture/clipboard features depend on browser support and permissions.

Original demo code and fictional notices use the repository [LICENSE](../../LICENSE). No personal screenshot, third-party photo, weight file, credential or machine-specific path is included.
