# Case screenshot provenance

These original screenshots illustrate the demo's Chinese UI and use only the fictional notices distributed in [samples/](../../samples/). They are distributed under the repository [LICENSE](../../../../LICENSE). No personal screenshot, calendar record or font file is included.

Captured on 2026-12-08 with the repository's Transformers runtime, local `tencent/WePocketModel1.0-2B` checkpoint at revision `68d8975772f76ea053ce9f696e47b185d51936b4`, an RTX 4050 Laptop GPU, and browser time zone `Asia/Shanghai` (`+08:00`). The browser viewport was 1180 × 1080. PNG captures include the extraction workspace or calendar section without browser chrome.

- `case-lecture.png`: `lecture.png`, with the recognized timed event filled in.
- `case-date-only.png`: `date-only.png`, with the inclusive all-day range filled in.
- `case-incomplete.png`: `incomplete.png`, with missing time information and the source evidence expanded.
- `calendar-saved.png`: the date-only event saved in an isolated temporary SQLite database, then displayed after a page reload.

All three inputs were sent through live local GPU inference. Before capture, the returned fields were compared with [manifest.json](../../samples/manifest.json); recognized title, location and start/end values were also checked in the form. No result fields were manually rewritten. The calendar database contained only the lecture and date-only demonstration events, with no events saved for the incomplete case. It was separate from the user's normal calendar database and discarded after capture.

To reproduce the views, run the demo with the same checkpoint and a new private `--data-dir`, open the screenshot tab, choose each named built-in example, and click 识别截图. For the incomplete case, expand the source evidence. Save the date-only result, switch to the calendar and reload to reproduce the final view. Model output and timing can vary with environment and input.
