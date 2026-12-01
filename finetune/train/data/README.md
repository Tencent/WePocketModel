# WePM Fine-Tuning Demo Data

English | [简体中文](README_zh.md)

This directory holds the 20-record demo set used by the [training guide](../README.md).
Every record comes from **RSITMD** (Remote Sensing Image-Text Match Dataset): the
20 aerial images and their original captions are re-packed into the three JSONL
formats that WePM fine-tuning expects. The set exists to show the file layout and
to give each task a runnable example, not to benchmark quality; train on your own
data for real adapters.

## Files

| File | Rows | `--task` | Content |
| --- | ---: | --- | --- |
| [embed.jsonl](embed.jsonl) | 20 | `embed` | text-to-image retrieval: caption as `query`, paired image as positive |
| [generate.jsonl](generate.jsonl) | 20 | `generate` | image-to-caption generation |
| [decision.jsonl](decision.jsonl) | 20 | `decision` | scene classification into one of 14 categories |
| [decision_request.json](decision_request.json) | — | `decision` | request template inlined into every `decision.jsonl` row |
| [images/](images/) | 20 | — | shared PNG images used by all three tasks |

Image filenames follow `<category>_<id>.png`, for example `boat_467.png`. The
numeric suffix is the original RSITMD image ID, so any file can be traced back to
the source dataset.

The demo covers 14 scene categories: `bareland`, `baseballfield`, `boat`,
`bridge`, `center`, `church`, `commercial`, `desert`, `meadow`,
`sparseresidential`, `square`, `stadium`, `storagetanks`, and `viaduct`.

## Common rules

- Use UTF-8 JSONL with one complete JSON object per line. Blank lines are skipped,
  and each file must end up with at least one record.
- Image paths may be absolute or relative to the **JSONL file's directory**, so
  `images/boat_467.png` resolves to `finetune/train/data/images/boat_467.png`.
- Wherever a text or multimodal item is accepted, a plain string is shorthand for
  a single text item. Multimodal content is an ordered list of
  `{"type": "text", "text": "..."}` and `{"type": "image", "path": "..."}`.
- Validation is strict and fail-fast: training stops with `<file>:<line>: <reason>`
  on the first malformed record, before any GPU work starts.

## Embed: retrieval

Fields: `query` (required), `positives` (required, nonempty), `negatives`
(optional). Both `positives` and `negatives` are lists of **candidates**, and each
candidate is itself a content list, so the inner brackets hold one candidate:

```json
{
  "query": "Two white boats were floating quietly on the water.",
  "positives": [
    [{"type": "image", "path": "images/boat_467.png"}]
  ]
}
```

The bundled data uses in-batch negatives only, which is why `negatives` is absent.
Add a second inner list to `positives` when a query has several matching images,
and put non-matching candidates under `negatives` when you need explicit control.
The same candidate cannot appear as both positive and negative for one query.
Candidates from other queries in the same microbatch are treated as negatives
unless the current query also lists them as positive, so include every known
positive. With `--batch-size 1`, supply explicit `negatives`; otherwise a query
has no non-positive candidate to compare against.

## Generate: captioning

Fields: `content` (required) and `answer` (required, nonempty). `content` is what
the model sees at inference time; `answer` is the target response:

```json
{
  "content": [
    {"type": "image", "path": "images/boat_467.png"},
    {"type": "text", "text": "Describe this aerial image."}
  ],
  "answer": "Two white boats were floating quietly on the water."
}
```

The loss is computed on answer tokens plus the end token; prompt tokens are not
supervised. For text-only tasks, `content` can be a plain question string.

## Decision / JEV: scene classification

Fields: `request` (required), exactly one of `label` or `target` (required), and
optional local `images`. `request` mirrors the inference request with `state` and
`questions.q`, and `label` must be one of that question's candidate IDs:

```json
{
  "request": {
    "state": "Inspect the aerial image.",
    "questions": {
      "q": {
        "type": "choice",
        "instructions": "Choose the main scene category shown in the image.",
        "criteria": {
          "boat": "Boats or ships on water",
          "bridge": "Bridge"
        }
      }
    }
  },
  "images": ["images/boat_467.png"],
  "label": "boat"
}
```

Here the criteria are trimmed to two candidates for readability; the real file
lists all 14. For soft labels, drop `label` and use a `target` object that maps
**every** candidate ID to a probability in `[0, 1]`, summing to 1, such as
`{"boat": 0.9, "bridge": 0.1}`. `decision_request.json` is the request template:
inference reads it through `--decision-json`, while each training row embeds a copy
inline, so training never parses that file and a row stays self-contained when
moved.

Use at most eight local images. If images are already carried inside
`request.images`, omit the top-level `images` list — the two forms are mutually
exclusive.

## Using the demo

Point `--data` at the file matching the task; all three commands run from the
repository root after the environment setup in the [training guide](../README.md):

```bash
bash finetune/train/scripts/generate.sh \
  --model "$BASE" --data finetune/train/data/generate.jsonl \
  --output "$RUN/generate" --batch-size 1

bash finetune/train/scripts/embed.sh \
  --model "$BASE" --data finetune/train/data/embed.jsonl \
  --output "$RUN/embed" --epochs 3 --batch-size 4

bash finetune/train/scripts/decision.sh \
  --model "$BASE" --data finetune/train/data/decision.jsonl \
  --output "$RUN/decision" --batch-size 1
```

To train on your own data, copy the closest file above, keep the field names, and
adjust the image paths.

## License and attribution

The images and captions are redistributed from RSITMD for demonstration purposes
and remain subject to the original dataset's terms; check the RSITMD release
before redistributing them or using them in published experiments. If you use this
data, please cite the source paper:

```bibtex
@article{yuan2022exploring,
  title = {Exploring a fine-grained multiscale method for cross-modal remote sensing image retrieval},
  author = {Yuan, Zhiqiang and Zhang, Wenkai and Fu, Kun and Li, Xuan and Deng, Chenguang and Wang, Hongqing and Sun, Xian},
  journal = {arXiv preprint arXiv:2204.09868},
  year = {2022}
}
```
