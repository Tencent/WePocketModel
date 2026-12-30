# Compare image-retrieval embedding dimensions

This small WePocketModel demo compares text-to-image retrieval at several **checkpoint-supported MRL dimensions**. It embeds the same candidate images and text queries with one local Transformers runtime, then reports labeled retrieval quality and float32 vector payload. It helps inspect a configuration; it does not claim that a smaller dimension preserves quality or improves backbone inference speed, model RAM, or peak memory.

## Inputs and expected behavior

The included nine 32×32 geometric drawings are original smoke-test inputs, not a natural-photo benchmark. The fixed manifest has nine text queries with explicit relevant-image IDs, including multi-positive labels and color/day-night contrasts. Run the model-free check from the repository root:

```bash
python demos/embedding-dimensions/run.py --check-inputs
```

Expected output:

```text
Valid inputs: 9 images, 9 queries
```

The check validates the manifest, paths, IDs and labels, hashes the image files, and decodes every image to RGB using the same Pillow image-opening behavior as the upstream runtime, including HEIF/HEIC support when `pillow-heif` is installed. Empty files, non-images and truncated pixel data fail with the image ID and manifest-relative path before any model is constructed. This requires the image dependencies from the inference requirements but does not load a model. `--check-inputs` does not evaluate retrieval cutoffs, so a valid single-image manifest passes with the default options.

Input regressions cover empty/non-image files, a valid PPM header with truncated pixels, failure before the model factory, valid PPM/JPEG, real HEIF/HEIC files checked in fresh processes, single-image preflight and inference-only K validation.

The generator is deterministic and uses only the Python standard library:

```bash
python demos/embedding-dimensions/generate_samples.py
```

The drawings, manifest, and generator are original and covered by [samples/LICENSE.md](samples/LICENSE.md) (Apache-2.0). No people, third-party images, or network services are used.

## Requirements and checkpoint

- Python 3.10 or newer (the upstream inference package determines the compatible Python / PyTorch combination).
- A local WePocketModel **Transformers checkpoint** with `task_slots_v1` architecture and MRL dimensions in its `config.json`. The released 2B and 4B configs inspected for this demo list 64, 128, 256, 512, 1024 and 2048, with 2048 full width; the script reads your checkpoint's config instead of assuming these values.
- The dependencies pinned by [`../../inference/requirements.txt`](../../inference/requirements.txt). The demo itself does not install packages or download model files. Provision dependencies and the complete checkpoint first; setup may need network access. At inference time the script sets Hugging Face offline flags and accepts a local path only.
- A CPU supported by the existing `UniModelTransformers` runtime. This demo intentionally exercises CPU inference only; it does not use MLX or MPS. The runtime loads CPU weights as float32, which can use substantial memory.

From this demo directory, these commands create a virtual environment and install the repository's pinned inference dependencies. They download packages and have been validated in the environment described below:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r ../../inference/requirements.txt
python -m pip check
```

Obtain the checkpoint from its official model repository at a specific immutable commit and keep the complete exported checkpoint locally. This validation used [tencent/WePocketModel1.0-2B at `68d8975772f76ea053ce9f696e47b185d51936b4`](https://huggingface.co/tencent/WePocketModel1.0-2B/tree/68d8975772f76ea053ce9f696e47b185d51936b4). The released checkpoint stores the backbone primarily in BF16. On this busy 16 GiB host, a supervised CPU-loading attempt was intentionally stopped after about 10.6 seconds when system swap grew by over 2 GiB; the model had not finished loading. This does not prove an out-of-memory failure.

To reproduce the successful CPU validation on this constrained host, make an **exact-value FP32 file-backed copy** of the trusted local checkpoint (this does not modify the source). BF16 values are bit-expanded exactly to FP32; existing FP32 tensors are copied unchanged. The runtime itself uses FP32 on CPU. This repack has a larger on-disk size, but avoids runtime conversion during loading. The helper requires NumPy, already included in the inference requirements:

```bash
python prepare_cpu.py \
  --source /path/to/local/WePocketModel1.0-2B \
  --target /path/to/new/WePocketModel1.0-2B-fp32 \
  --verification /path/to/fp32-verification.json
```

Choose a new target directory outside the source. The helper streams tensor data in bounded chunks, rejects nonfinite values, checks exact BF16-to-FP32 bit expansion, and records source and target SHA-256 digests in the separate verification report. It refreshes the prepared completion manifest with the target weight files' byte sizes and digests, including auxiliary weights. If a weight index is present, its `metadata.total_size` counts only the indexed target tensor payload, excluding auxiliary weights and file headers. Other metadata and the index's tensor-to-shard mapping are preserved.

The helper converts and copies files in a temporary sibling directory, then checks that the target is still absent (including dangling symlinks) before renaming the completed directory into place. Conversion or copy errors clean up only this attempt's temporary directory; fix the source and retry the same target path. Existing targets are refused. Keep the target path exclusive to this operation: the existence check and rename are separate, so they do not provide a kernel-level no-replace guarantee against another process creating an empty target between them. Forced termination such as `kill -9` or power loss may leave the temporary directory behind; automatic cleanup and crash durability are not guaranteed in those cases.

Synthetic-weight regressions cover failure cleanup, retry after repairing nonfinite input, source-byte preservation, and refusal of target conflicts before conversion or publication.

Keep and pass the original source model ID and immutable revision, plus the prepared target path. The prepared files are a derived local representation, **not byte-for-byte release files**; the demo hashes their actual contents for cache provenance. Only use a checkpoint whose source and license terms you have verified. The helper does not download anything.

After activating the environment, obtain the pinned release if it is not already local (the download command needs network access). Replace the example paths with your own storage locations; keep both model directories outside the source tree or under ignored `output/`:

```bash
export MODEL_ID=tencent/WePocketModel1.0-2B
export REVISION=68d8975772f76ea053ce9f696e47b185d51936b4
export SOURCE_DIR=/path/to/local/WePocketModel1.0-2B
export MODEL_DIR=/path/to/new/WePocketModel1.0-2B-fp32
hf download "$MODEL_ID" --revision "$REVISION" --local-dir "$SOURCE_DIR"
python prepare_cpu.py --source "$SOURCE_DIR" --target "$MODEL_DIR" \
  --verification output/fp32-verification.json
```

The official repository download is about 4.49 GB; the four prepared weight files total about 8.93 GB, in addition to the retained source and dependencies. Ensure sufficient disk space and RAM headroom. The pinned release was acquired and its LFS weight hashes verified during validation; the `hf download` line above is the standard acquisition option, while our acquisition used resumable HTTP downloads of the same files.

## Run

From this directory, using the prepared checkpoint path above:

```bash
HF_DEACTIVATE_ASYNC_LOAD=1 python run.py \
  --model "$MODEL_DIR" \
  --model-id "$MODEL_ID" \
  --revision "$REVISION" \
  --dims 64 512 2048
```

Use dimensions that are present in the local config and include the full-width baseline. By default, the demo selects the smallest, middle and full supported dimensions (at most three). It instantiates one runtime and calls `embed(..., dims=...)` once for each image and query, returning all selected dimensions from each call.

Successful inference writes `output/report.md`, `output/report.json` and `output/embeddings.npz`. The report includes per-dimension Recall@1/3, MRR, per-query rankings and scores, quality deltas versus full width, candidate/query array byte counts and combined `.npz` archive size. A measured smoke result is shown below; generated reports and vectors are ignored by Git.

To choose a different supported pair/triple or cutoff:

```bash
python run.py --model "$MODEL_DIR" --model-id "$MODEL_ID" \
  --revision "$REVISION" --dims 128 1024 2048 --k 1 3 5
```

A lower dimension can lose a relevant image for one query and gain one for another with no change in mean recall. For a query with several positives, even the same per-query recall can hide a substitution. The Markdown report lists the labeled image IDs lost and gained at each cutoff compared with full width. In JSON, each dimension's `top_k_changes` list contains `query`, `k`, `lost` and `gained` for each such change. Reordering the same hits within the cutoff produces no entry. The comparison uses the existing rankings, including on cache reuse.

The defaults are `--k 1 3`. For inference/cache evaluation, K must be between one and the number of images; use `--k 1` for a single-image evaluation. `--reuse-cache` reuses vectors only when the exact checkpoint contents and revision, inference source and dependency manifest, runtime environment and package versions, demo code, dimensions, image bytes, query text and labels all match. Otherwise it fails instead of mixing embeddings. Omit `--reuse-cache` to recompute. All outputs and cache files stay under the ignored `output/` directory.

## Metric and storage definitions

- Images are candidates; queries are text-only. Ranking uses exact cosine similarity of normalized vectors; ties sort by ascending image ID. Scores are similarities, not probabilities.
- Recall@k is the macro mean across queries of `retrieved relevant images / all labeled relevant images`. MRR is the macro mean of `1 / rank of the first relevant image` across the full candidate list.
- Candidate float32 payload is `number of images × dimension × 4` bytes and is checked against the actual NumPy array size. Query-vector bytes and the combined uncompressed `.npz` archive size are also reported separately. These figures exclude IDs, metadata, headers, search working memory and model RAM. All dimensions are kept together during comparison, so no peak-memory savings are implied.

For the nine bundled candidates, the following values are **theoretical payload calculations**, independent of inference. Retrieval-quality cells must come from an actual model run:

| Dimension | Candidate float32 bytes | Saving versus 2048 |
| --- | ---: | ---: |
| 64 | 2,304 | 96.875% |
| 512 | 18,432 | 75% |
| 2048 | 73,728 | 0% |


## Measured smoke result and verification

Real image and text embeddings were computed on macOS 27.0.1 arm64, Apple M6, 16 GiB RAM, using CPython 3.12.16 and the full pinned dependency set: Torch 2.10.0, TorchVision 0.25.0, Transformers 5.3.0, Hugging Face Hub 1.22.0, Accelerate 1.14.0, Safetensors 0.8.0, NumPy 2.2.6, Pillow 12.3.0, pillow-heif 1.1.1 and Jinja2 3.1.6. Runtime: existing `UniModelTransformers`, CPU float32, four Torch threads, seed 0, `HF_DEACTIVATE_ASYNC_LOAD=1`. Optional fast attention/convolution packages were absent, so the runtime used its Torch fallback. No optional packages were installed.

This used the exact FP32 copy prepared from the pinned 2B release above. All 2,232,948,032 weight elements were checked for finite values and exact expansion/copy. Running the final preparation helper produced the same SHA-256 digests as the copy used for the initial successful inference. The source checkpoint, drawings, query text and relevance labels were held fixed throughout; no fixture was tuned after seeing the results.

| Dimension | Recall@1 | Recall@3 | MRR | Candidate float32 bytes | Saving vs full |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.666667 | 1.000000 | 0.944444 | 2,304 | 96.875% |
| 512 | 0.666667 | 1.000000 | 0.944444 | 18,432 | 75% |
| 2048 | 0.666667 | 1.000000 | 0.944444 | 73,728 | 0% |

The quality deltas from 2048 are zero for these aggregate metrics on this fixture. Scores and some lower-ranked candidates change. A failure at every dimension is query `sunset` (`A beach with an orange sky at sunset.`): `day_beach` ranks first and the labeled `sunset_beach` second, giving Recall@1 = 0 and reciprocal rank = 0.5. Eight of nine queries have a relevant candidate first; macro multi-positive Recall@1 is lower than that hit rate because four queries each have two positives. Identical aggregate metrics on nine drawings do not establish that lower dimensions preserve quality on real photographs.

From the repository root, using the activated environment:

```bash
python -m unittest discover -s demos/embedding-dimensions -p 'test_*.py' -v
python demos/embedding-dimensions/run.py --check-inputs
```

The tests cover hand-computed metrics, high-dimensional scores checked against independent scalar sums with numerical warnings treated as errors, ties, malformed dimensions/inputs, sample integrity, cache invalidation/reuse, checkpoint-content fingerprints, exact FP32 preparation, prepared-checkpoint manifest/index consistency and a fake-runtime call-count contract. The tests verify orchestration under a test double separately from the real inference result. The preparation tests also parse the output using the pinned Safetensors library.

The initial real run exposed NumPy matmul warnings for finite normalized vectors. All 243 scores and rankings were independently checked; the largest score difference from Python `math.fsum` was about 1.24e-6 and rankings agreed. The evaluator now uses a generic float64 accumulation over stored float32 vectors, avoiding that platform matmul path. This numerical change does not alter model embeddings or the metric definitions. The platform warning's underlying cause was not established.

For cache reuse, repeat the run command with `--reuse-cache`. An exact match evaluates stored vectors without constructing the model; changed provenance is rejected. Hashing checkpoint contents adds startup I/O, so this demo makes no cache-speed claim.

One bounded run on this host completed in 295.85 seconds including model load, encoding and report generation. The supervisor's maximum **sampled** child RSS was 3,200,073,728 bytes; this is not a peak-memory guarantee or a model-memory benchmark. The original BF16 load hit the configured system-swap-growth stop threshold and was intentionally terminated after about 10.6 seconds, so that run does not establish an out-of-memory failure.
