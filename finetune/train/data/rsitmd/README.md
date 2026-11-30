# RSITMD embedding demo

Real aerial images and English captions from the user-provided `RSITMD.zip`.
The data is already prepared; users do not need a generator.

| File | Images | Captions | Use |
|---|---:|---:|---|
| `train.jsonl` | 500 | 500 | One original caption per training image |
| `test.jsonl` | 100 | 500 | Five original captions per test image |
| `images/` | 600 | — | RGB PNG images, without resizing |

There is no validation split. All image paths are relative to their JSONL file.
The training file uses the existing embedding format:

```json
{"query":"It's a port with blue water in the middle.","positives":[[{"type":"image","path":"images/port_3187.png"}]]}
```

Negatives come from other images in the training microbatch; use a batch size
above one. No negatives were mined or synthesized. The test format groups
`id`, `image`, and `captions` by source image. Its 500 original annotations yield
472 unique normalized caption queries after evaluation deduplication.

Training samples come from the source train list; the 100 test images come from
its official 452-image test list. All source test image groups are reserved.
Image groups include exact decoded-pixel matches, pHash distance ≤6, identical
normalized captions, and caption-bigram Jaccard ≥0.9. A group cannot appear in
both splits. Selection uses seed `20261130` and round-robin scene categories.
Original caption text is preserved.

`manifest.json` binds the source archive, upstream split-list revision, counts,
and every data/image file. This is a small repository demo, not the full RSITMD
benchmark or a new platform dataset publication. Base-model pretraining overlap
is unknown.

Source: [RSITMD / AMFMN](https://github.com/xiaoyuan1996/AMFMN/tree/c09bcfba90e8283f98317af3c0e35005c3587925/RSITMD).
Citation: Z. Yuan et al., *Exploring a Fine-Grained Multiscale Method for
Cross-Modal Remote Sensing Image Retrieval*, IEEE TGRS,
[DOI 10.1109/TGRS.2021.3078451](https://doi.org/10.1109/TGRS.2021.3078451).

See the [training commands](../../../README.md#training) and
[three-model comparison](../../../README.md#validation).
