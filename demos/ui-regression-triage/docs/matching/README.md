# Matching screenshots across releases

[中文](README_zh.md) · [Run the demo](../../README.md#quick-start) · [Candidate filter](../../landmarks.py) · [Assignment solver](../../matching.py)

A release can move yesterday's work order from Alice to Bob. Pairing by the ticket alone would compare two different employees. The matcher looks for what distinguishes the pages across the batch, then assigns each screenshot at most once. Unused screenshots become removal or addition candidates.


## Why a global assignment helps

| Baseline | Candidate X | Candidate Y |
| --- | ---: | ---: |
| A | 0.998 | 0.854 |
| B | 0.852 | 0.455 |

Taking A–X first strands B because B–Y falls below the existing `0.70` floor. A–Y and B–X keep two comparisons. [The regression tests](../../tests/test_matching.py) also cover equal-size assignments where one edge differs by a single floating-point step.

Run this example from the demo directory. Rows A and B and columns X and Y are indexed from zero.

```sh
python3 -c 'from matching import optimal_pairs; print(optimal_pairs([[.998, .854], [.852, .455]]))'
```

The result is `[(0, 1), (1, 0)]`. This tests the assignment solver without loading a model.

## From screenshots to pairs

First identify plausible partners. Then choose a set of pairs that share no endpoints. **Only the second step has an optimality guarantee.** The solver cannot recover a correct edge discarded in the first step.

| Module | Question |
| --- | --- |
| [Whole-image scoring](../../engine.py) | Which pages are similar enough to compare? |
| [Local features](../../screen_features.py) | Which patterns distinguish these pages? |
| [Page identity](../../page_identity.py) | Can we still identify the owner after hiding the ticket? |
| [Candidate filtering](../../landmarks.py) | Which links survive conflicting evidence? |
| [One-to-one assignment](../../matching.py) | How many comparisons can we keep, and at what total score? |

### 1. Score each possible pair

[The engine](../../engine.py) maps each 256d and 1024d cosine to `(1 + cosine) / 2` and averages the two results. Matching case-folded file stems add `0.03`, capped at 1. The two mapped scores are reported before the filename bonus. The offline preview uses a mean-centred grayscale thumbnail and handles flat images separately.

When both screens have zero vectors at both dimensions, or both preview thumbnails are constant, the engine compares the original dimensions and decoded RGB pixels. Both scores become 1 for identical screens and 0 otherwise. PNG text and other file metadata do not affect this check. The optional `match.score_source` value `exact_rgb` identifies this fallback. `match.method` continues to identify the configured pipeline.

`summary.visual_pruned_edges` counts eligible candidates removed by visual filtering across the entire run. When positive, the same count appears in each pair's trace as `match.batch_pruned_edges`. The count does not imply that any particular pairing changed. Retained scores keep their original values.

### 2. Count independent evidence within each component

[The filter](../../landmarks.py) finds connected components of the bipartite graph of scores at or above `0.70`. Votes and coverage are computed independently in each component. Below, “batch” means the screens in one component. Groups with fewer than three screens on either side keep their original scores. In the remaining groups, [feature extraction](../../screen_features.py) looks for scanline fragments found on just one screen per side and moving by the same offset. It fills gaps with unique contrast patches at matching relative positions.

A maximum bipartite matching counts hits that share neither row nor column. An L shape therefore contributes at most two independent hits, even if its arms cover the entire grid. Median peaks and runners-up estimate typical signal and accidental overlap. The same independent-count test checks that support can cover at least half of each batch simultaneously.

### 3. Hide one field and match again

[Page identity](../../page_identity.py) uses four broad horizontal bands to challenge a mapping dominated by a moved panel.

A separate check divides a 64 × 64 grayscale image into an 8 × 8 grid. Within each row or column of cells, a field needs unique nearest neighbours in both directions. For the field itself, the next-best distance must exceed twice the winning distance. Remove the field and check that the rest of the strip still selects the partner. A strict majority of the larger batch must pass. A local check always includes below-floor rivals within the component when deciding uniqueness.

### 4. Resolve disagreements

The strength of a field is the median ratio `(runner + 1) / (winner + 1)` over verified pairs, padded to batch size with ones. The log of this strength is divided by the geometric mean of the number of distinct occupied rows and columns in compatible fields. Reciprocal embedding matches add evidence, discounted by the fraction of cells already explaining each match. In preview mode the verified fraction of the strip discounts the local score instead.

Tied leaders contribute only their intersection. Each strip votes once, even if several fields nominate it. A link lacking a verified field needs more than half of **all 16** strips.

### 5. Handle layout shifts and weak evidence

When only one view establishes coverage, a second pass can test shifts on the 64 × 64 thumbnail (one pixel diagonally or up to four along one axis). It requires anchors for more than half of the larger batch and unmatched screens on both sides. It replicates borders and must preserve all anchors.

When local identity is absent, a model-only reflow check can use a majority of unique reciprocal anchors with little foreground overlap. A runner-up can join only if a single stronger option was already claimed by an anchor. Isolated changes are evaluated against one snapshot. Bulk replacement stays within components reachable through eligible edges. Without usable evidence, the solver receives the original scores.

In preview, when only a minority of strip matches disagree with local evidence, keep the current graph if its maximum matching is larger than the strip proposal. Counting nonempty rows or columns alone can overstate coverage when several rows compete for one column.

**Preserve identical inputs.** When a rejected candidate has an equal thumbnail, compare its dimensions and a SHA-256 digest of the decoded RGB pixels. Restore every eligible identical edge, including all duplicate alternatives. Compute each digest on demand at most once per path in a run. An evicted image may require another read.

The filter can remove a candidate. It cannot raise a score, move a below-floor pair into contention, or force the model to identify the correct page.

## What is exact

On the retained graph, [`optimal_pairs`](../../matching.py) applies these objectives in order. Each objective breaks ties left by the previous one.

1. Maximize the number of eligible pairs.
2. Maximize the sum of the original binary64 similarity scores.
3. Maximize the number of pairs with identical decoded RGB pixels.

If the smaller side’s eligible row maxima with that preference use distinct columns, they attain all three bounds. Otherwise the solver uses a rectangular Hungarian assignment.

### Why integer costs preserve the ordering

With `a` rows on the smaller side and `S = 2^53`, a valid score `s` costs `(S − S·s)(a + 1) + δ` with the tie-break enabled. Identical inputs cost zero extra and other inputs have `δ = 1`. All tie penalties combined are smaller than a single scaled score step. A rejected entry costs `a·S·(a + 1)`. That penalty exceeds the combined loss of all eligible entries. Every binary64 score in [0.70, 1] scales exactly. Completing a maximum matching with rejected entries and discarding them afterward preserves this ordering. Equal optima need not identify a unique page.

### Time and space

For `a ≤ b` screens, scoring costs `O(abd)` for total vector width `d`. Finding components takes `O(ab)`. Excluding pixel reads, the assignment takes `O(ab)` on the fast path and `O(a²b)` in the worst case, with `O(ab)` working space. Support coverage can also take `O(a²b)`. Local image processing depends on decoded pixels and fixed thumbnail grids. Translation search has a higher constant cost. The previous greedy selection sorted up to `ab` edges in `O(ab log(ab))` time.

Preflight computes features while validating the inputs. A per-run RGB cache holds at most 16,777,216 pixels, roughly 64 MiB of Pillow storage. That budget excludes model memory and temporary images. With a model, each distinct resolved path needs one embedding probe. A single RGB difference supplies global and tile statistics and ROI localization.

### What happens if a screenshot changes during a run

The engine checks file device, inode, size, modification and status timestamps around preflight, embedding, cropping and result publication. A detected change aborts the run, cleans up temporary crops and keeps the preceding successful comparison. Retry once the files are stable. Metadata checks can miss a transient replacement between checks. The workbench stops accepting jobs on shutdown and waits for active work to save its crops. Keep report paths separate and outside `roi_crops/`.

## Reproduce and review

Run from the repository root with the demo requirements installed.

```sh
python3 -m unittest discover -s demos/ui-regression-triage/tests -p 'test_*.py' -v
cd demos/ui-regression-triage
./run.sh --check-inputs
./run.sh --no-generate --output output/preview
```

For the separate runtime contract tests, use an environment with the [inference dependencies](../../../../inference/requirements.txt), including PyTorch. From the repository root, run `PYTHONPATH=inference python3 -m unittest inference/test_runtime_contracts.py -v`.

From the demo directory in a prepared MLX environment with `MODEL` pointing to a local snapshot, run `./run.sh --model "$MODEL" --backend mlx --no-generate --output output/mlx`. This still runs the embedding and judgement stages. Compare the filenames in `pairs[].match`, `unmatched_baseline` and `unmatched_candidate` against an independent page manifest. Count each incorrect pair as a false positive and each missing reference pair as a false negative. Report pair precision, recall and F1 separately from defect triage.

[Scenario tests](../../tests/test_match_scenarios.py) use generated screens and a controlled backend. [Conflict tests](../../tests/test_candidate_conflicts.py) exercise disagreements, duplicates and ties. The preview and the real model can disagree. Review major responsive redesigns, nearly identical pages, batch-wide content swaps and inferred additions or removals manually. A batch with no trustworthy identity evidence can still pair unrelated pages above the floor.
