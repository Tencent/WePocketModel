"""Three-stage local UI regression pipeline.

Stage 1 pairs screenshots with two MRL embedding dimensions and computes visual
signals. Stage 2 runs the J-slot NOUL gate before choice/severity heads. Stage 3
is intentionally on-demand and asks the backend to write one structured report.
The default backend is a deterministic visual fallback so the sample and tests
work without weights; pass ``backend=ResidentWePMBackend(...)`` for real WePM.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from wepm_backend import ImagePreflightError, preflight_images

try:
    from PIL import Image, ImageChops, ImageStat
except ImportError:  # pragma: no cover - real demo requirements include Pillow
    Image = ImageChops = ImageStat = None

RASTER_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
CHOICE_CATEGORIES = (
    "layout_overlap_or_clipping",
    "missing_or_broken_component",
    "contrast_or_readability",
    "wrong_state_or_copy",
    "benign_dynamic_change",
)
CHOICE_CRITERIA = {
    "layout_overlap_or_clipping": "A button, badge, header, or text is clipped, cut off, or overlapping another UI element in Image 2.",
    "missing_or_broken_component": "A chart, graph, or visual component present in Image 1 is missing, blank, or broken in Image 2.",
    "contrast_or_readability": "Text that was clearly readable in Image 1 became very dim, dark gray, or unreadable low contrast against the background in Image 2.",
    "wrong_state_or_copy": "Text in Image 2 shows an unresolved template placeholder like {{...}}, wrong currency, or contradictory pricing/label.",
    "benign_dynamic_change": "No UI defect: layout, components, and text readability are clean, and only routine dynamic values (clock time, date, battery, notification count) changed.",
}
SEVERITIES = ("P0", "P1", "P2", "P3")
SEVERITY_CRITERIA = (
    "P3 Pass: no UI defect, only routine dynamic time, date, battery, or notification badge updates.",
    "P2 Minor: small cosmetic polish issue that does not hurt readability or core actions.",
    "P1 Major: missing chart, unreadable low-contrast text, broken template/pricing copy, or overlapping header degrading usability.",
    "P0 Blocker: primary checkout or payment button is clipped or overlapping, blocking a critical user action.",
)
REGION_GRID = (("top_left", 0, 0), ("top_center", 1, 0), ("top_right", 2, 0),
               ("middle_left", 0, 1), ("middle_center", 1, 1), ("middle_right", 2, 1),
               ("bottom_left", 0, 2), ("bottom_center", 1, 2), ("bottom_right", 2, 2))


class InputError(ValueError):
    """Input directories do not contain a safe, usable screenshot set."""


def _files(directory: str | Path) -> list[Path]:
    path = Path(directory).expanduser()
    if not path.is_dir():
        raise InputError(f"screenshot directory does not exist: {path}")
    files = sorted((item for item in path.iterdir() if item.is_file() and item.suffix.lower() in RASTER_SUFFIXES), key=lambda item: item.name.casefold())
    if not files:
        raise InputError(f"screenshot directory is empty: {path.name}")
    # preflight happens before constructing/using any backend.
    return preflight_images(files, max_images=80)


def _image(path: Path):
    if Image is None:
        raise InputError("Pillow is required for screenshot comparison")
    try:
        with Image.open(path) as opened:
            return opened.convert("RGB")
    except Exception as exc:
        raise InputError(f"unable to decode screenshot: {path.name}") from exc


def _vector(image: Any, size: tuple[int, int] = (16, 16)) -> list[float]:
    gray = image.convert("L").resize(size, Image.Resampling.BILINEAR)
    low, high = gray.getextrema()
    if low == high:
        # A constant thumbnail has no direction after mean centering.
        return []
    values = [float(value) / 255.0 for value in gray.tobytes()]
    mean = sum(values) / max(1, len(values))
    centered = [value - mean for value in values]
    norm = math.sqrt(sum(value * value for value in centered)) or 1.0
    return [value / norm for value in centered]


def _cosine(left: list[float], right: list[float]) -> float:
    n = min(len(left), len(right))
    if not n:
        return 0.0
    return max(-1.0, min(1.0, sum(left[i] * right[i] for i in range(n))))


def _pixel_diff(left: Any, right: Any) -> float:
    if left.size != right.size:
        right = right.resize(left.size, Image.Resampling.BILINEAR)
    difference = ImageChops.difference(left, right)
    stat = ImageStat.Stat(difference)
    # Mean channel delta normalized to [0, 1] is stable across screenshot sizes.
    return min(1.0, sum(stat.mean) / (3.0 * 255.0))


def _region_drift(left: Any, right: Any) -> list[dict[str, Any]]:
    if left.size != right.size:
        right = right.resize(left.size, Image.Resampling.BILINEAR)
    width, height = left.size
    output = []
    for name, col, row in REGION_GRID:
        x0, x1 = width * col // 3, width * (col + 1) // 3
        y0, y1 = height * row // 3, height * (row + 1) // 3
        a, b = left.crop((x0, y0, x1, y1)), right.crop((x0, y0, x1, y1))
        output.append({"name": name, "drift": _pixel_diff(a, b), "box": [col / 3, row / 3, (col + 1) / 3, (row + 1) / 3]})
    return output


def _diff_roi_boxes(left: Any, right: Any, max_regions: int = 2) -> list[tuple[int, int, int, int]]:
    """Cluster changed pixels on a 32×24 grid, preserving separate UI defects."""
    if max_regions not in (1, 2):
        raise ValueError("max_regions must be 1 or 2")
    if left.size != right.size:
        right = right.resize(left.size, Image.Resampling.BILINEAR)
    width, height = left.size
    if width < 64 or height < 64:
        return [(0, 0, width, height)]
    diff = ImageChops.difference(left, right).convert("L")
    mask = diff.point(lambda p: 255 if p > 8 else 0)
    if mask.getbbox() is None:
        return [(0, 0, width, height)]
    cols, rows = min(32, width), min(24, height)
    cells = {}
    for row in range(rows):
        for col in range(cols):
            box = (width * col // cols, height * row // rows,
                   width * (col + 1) // cols, height * (row + 1) // rows)
            local = mask.crop(box).getbbox()
            if local is not None:
                exact = (box[0] + local[0], box[1] + local[1], box[0] + local[2], box[1] + local[3])
                energy = sum(v for v in diff.crop(box).tobytes() if v > 8)
                cells[(col, row)] = (exact, energy)

    def union(a, b):
        return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))

    clusters = []
    while cells:
        cell, (box, energy) = cells.popitem()
        pending = [cell]
        while pending:
            col, row = pending.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    neighbor = (col + dx, row + dy)
                    if neighbor in cells:
                        other, weight = cells.pop(neighbor)
                        box, energy = union(box, other), energy + weight
                        pending.append(neighbor)
        clusters.append((box, energy))
    # Join nearby text/glyph components before ranking, so one control is one ROI.
    merged = True
    while merged:
        merged = False
        for i in range(len(clusters)):
            a, weight_a = clusters[i]
            for j in range(i + 1, len(clusters)):
                b, weight_b = clusters[j]
                gap_x = max(0, a[0] - b[2], b[0] - a[2])
                gap_y = max(0, a[1] - b[3], b[1] - a[3])
                if gap_x <= .08 * width and gap_y <= .08 * height:
                    clusters[i] = (union(a, b), weight_a + weight_b)
                    clusters.pop(j)
                    merged = True
                    break
            if merged:
                break
    boxes = []
    for bbox, _ in sorted(clusters, key=lambda item: (-item[1], item[0]))[:max_regions]:
        x0, y0, x1, y1 = bbox
        if (x1 - x0) * (y1 - y0) > .50 * width * height:
            # Preserve the original densest-card fallback for global theme changes.
            best_score, best_box = -1, bbox
            bw, bh = min(width, 520), min(height, 340)
            step_x = max(1, (width - bw) // 4 or 1)
            step_y = max(1, (height - bh) // 4 or 1)
            for gy in range(0, max(1, height - bh + 1), step_y):
                for gx in range(0, max(1, width - bw + 1), step_x):
                    score = sum(diff.crop((gx, gy, gx + bw, gy + bh)).tobytes())
                    if score > best_score:
                        best_score, best_box = score, (gx, gy, gx + bw, gy + bh)
            boxes.append(best_box)
            continue
        pad_x = max(48, int((x1 - x0) * .25))
        pad_y = max(48, int((y1 - y0) * .35))
        x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        x1, y1 = min(width, x1 + pad_x), min(height, y1 + pad_y)
        if x1 - x0 < min(width, 360):
            target = min(width, 360)
            x0 = max(0, min(width - target, (x0 + x1 - target) // 2))
            x1 = x0 + target
        if y1 - y0 < min(height, 180):
            target = min(height, 180)
            y0 = max(0, min(height - target, (y0 + y1 - target) // 2))
            y1 = y0 + target
        boxes.append((x0, y0, x1, y1))
    return boxes


def _diff_roi_bbox(left: Any, right: Any) -> tuple[int, int, int, int]:
    """Compatibility wrapper returning the primary changed region."""
    return _diff_roi_boxes(left, right, max_regions=1)[0]


def _content(path: Path) -> list[dict[str, str]]:
    return [{"type": "image", "path": str(path)}]


def _answer_noul(result: Any) -> float:
    try:
        return float(result["answers"]["q"]["noul"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("backend returned an invalid NOUL response") from exc


def _probabilities(result: Any) -> dict[str, float]:
    try:
        source = result["answers"]["q"]["probabilities"]
        if not isinstance(source, dict):
            raise TypeError
        return {str(key): float(value) for key, value in source.items()}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("backend returned an invalid probability response") from exc


def _winner(probabilities: dict[str, float], choices: Iterable[str], default: str) -> str:
    filtered = {key: value for key, value in probabilities.items() if key in choices and math.isfinite(value)}
    return max(filtered, key=filtered.get) if filtered else default


def _text(result: Any) -> tuple[str, str]:
    if isinstance(result, str):
        return result, "stop"
    if isinstance(result, dict):
        return str(result.get("text") or result.get("generated_text") or result.get("content") or ""), str(result.get("finish_reason") or "stop")
    return str(result), "stop"


class RegressionEngine:
    def __init__(self, backend: Any = None, *, model: str | Path | None = None,
                 backend_name: str = "auto", device: str = "cpu", quantize_bits: int | None = None) -> None:
        self.backend = backend
        if self.backend is None and model:
            from wepm_backend import ResidentWePMBackend
            self.backend = ResidentWePMBackend(model, backend=backend_name, device=device, quantize_bits=quantize_bits)
        self.last_result: dict[str, Any] | None = None
        self._pair_index: dict[str, dict[str, Any]] = {}
        self._paths: dict[str, tuple[Path, Path]] = {}
        self._roi_root: Path | None = None
        self._roi_paths: dict[str, list[tuple[Path, Path]]] = {}

    def _prepare_roi_pairs(self, pair_id: str, left_image: Any, right_image: Any, max_regions: int) -> list[dict[str, Any]]:
        if right_image.size != left_image.size:
            right_image = right_image.resize(left_image.size, Image.Resampling.BILINEAR)
        boxes = _diff_roi_boxes(left_image, right_image, max_regions=max_regions)
        if self._roi_root is None:
            self._roi_root = Path(tempfile.mkdtemp(prefix="wepm-ui-roi-"))
        width, height = left_image.size
        regions, paths = [], []
        for index, bbox in enumerate(boxes):
            before, after = left_image.crop(bbox), right_image.crop(bbox)
            left_roi = self._roi_root / f"{pair_id}_{index}_before.png"
            right_roi = self._roi_root / f"{pair_id}_{index}_after.png"
            before.save(left_roi)
            after.save(right_roi)
            paths.append((left_roi, right_roi))
            x0, y0, x1, y1 = bbox
            regions.append({"index": index, "bbox": list(bbox),
                            "norm_box": [x0 / width, y0 / height, x1 / width, y1 / height],
                            "width": x1 - x0, "height": y1 - y0, "drift": _pixel_diff(before, after),
                            "noul": 0.0, "category": "benign_dynamic_change", "severity": "P3",
                            "flagged": False, "before_crop": str(left_roi), "after_crop": str(right_roi),
                            "choice_probs": {}, "score_probs": {}, "decision_trace": {}})
        self._roi_paths[pair_id] = paths
        return regions

    def persist_roi_crops(self, output_dir: str | Path, *, asset_root: str | Path) -> None:
        """Keep the exact model inputs after close(), with portable relative paths."""
        if self.last_result is None:
            return
        root = Path(asset_root).resolve()
        destination = Path(output_dir).resolve() / "roi_crops"
        if destination.is_symlink() or destination.resolve() != destination:
            raise ValueError("Unsafe ROI storage directory")
        destination.mkdir(parents=True, exist_ok=True)
        import os
        for pair in self.last_result["pairs"]:
            for region, paths in zip(pair.get("roi_boxes", []), self._roi_paths.get(pair["id"], [])):
                for key, source in zip(("before_crop", "after_crop"), paths):
                    target = destination / source.name
                    if target.is_symlink():
                        raise ValueError("Unsafe ROI crop file")
                    if source.resolve() != target.resolve():
                        shutil.copyfile(source, target)
                    region[key] = Path(os.path.relpath(target, root)).as_posix()

    def _embed_probe(self, path: Path) -> dict[str, Any] | None:
        if self.backend is None or not hasattr(self.backend, "embed"):
            return None
        return self.backend.embed(_content(path), dims=[256, 1024])

    @staticmethod
    def _embedding_vector(result: Any, dimension: int) -> list[float] | None:
        try:
            vectors = result["embeddings"]
            vector = vectors.get(str(dimension), vectors.get(dimension))
            if not isinstance(vector, list) or len(vector) < dimension:
                return None
            values = [float(value) for value in vector[:dimension]]
            if not all(math.isfinite(value) for value in values):
                return None
            # Mean-centered embeddings of constant mock thumbnails have no direction.
            return values if any(values) else []
        except (KeyError, TypeError, ValueError):
            return None

    def _match(self, baseline: list[Path], candidate: list[Path]) -> tuple[list[dict[str, Any]], list[Path], list[Path]]:
        base_images = {path: _image(path) for path in baseline}
        cand_images = {path: _image(path) for path in candidate}
        all_paths = baseline + candidate
        embedding_results: dict[Path, Any] = {}
        if self.backend is not None and hasattr(self.backend, "embed"):
            # All paths have already passed preflight and Pillow decode before a
            # backend call can trigger lazy model loading.
            embedding_results = {path: self._embed_probe(path) for path in all_paths}
            vectors_a = {path: self._embedding_vector(embedding_results[path], 256) for path in baseline}
            vectors_b = {path: self._embedding_vector(embedding_results[path], 256) for path in candidate}
            vectors_a_1024 = {path: self._embedding_vector(embedding_results[path], 1024) for path in baseline}
            vectors_b_1024 = {path: self._embedding_vector(embedding_results[path], 1024) for path in candidate}
            if any(vector is None for vector in (*vectors_a.values(), *vectors_b.values(), *vectors_a_1024.values(), *vectors_b_1024.values())):
                raise ValueError("backend did not return valid 256d and 1024d MRL embeddings")
            method = "mrl_cosine_256_1024"
        else:
            vectors_a = {path: _vector(image) for path, image in base_images.items()}
            vectors_b = {path: _vector(image) for path, image in cand_images.items()}
            vectors_a_1024, vectors_b_1024 = vectors_a, vectors_b
            method = "visual_fallback"
        candidates: list[tuple[float, float, float, Path, Path]] = []
        for left in baseline:
            for right in candidate:
                if not (vectors_a[left] or vectors_b[right] or vectors_a_1024[left] or vectors_b_1024[right]):
                    # With no directional information at either resolution, require exact pixels.
                    similarity_256 = similarity_1024 = float(base_images[left] == cand_images[right])
                else:
                    similarity_256 = (_cosine(vectors_a[left], vectors_b[right]) + 1.0) / 2.0
                    similarity_1024 = (_cosine(vectors_a_1024[left], vectors_b_1024[right]) + 1.0) / 2.0
                similarity = (similarity_256 + similarity_1024) / 2.0
                if left.stem.casefold() == right.stem.casefold():
                    similarity = min(1.0, similarity + .03)
                candidates.append((similarity, similarity_256, similarity_1024, left, right))
        pairs: list[dict[str, Any]] = []
        used_a: set[Path] = set()
        used_b: set[Path] = set()
        for similarity, similarity_256, similarity_1024, left, right in sorted(candidates, reverse=True, key=lambda item: item[0]):
            if left in used_a or right in used_b or similarity < .70:
                continue
            used_a.add(left); used_b.add(right)
            embed_seconds = sum(float(embedding_results[path].get("seconds", 0.0)) for path in (left, right)) if embedding_results else 0.0
            pairs.append({"baseline": left, "candidate": right, "similarity": similarity,
                          "similarity_256": similarity_256, "similarity_1024": similarity_1024,
                          "method": method, "embed_s": embed_seconds})
        pairs.sort(key=lambda pair: str(pair["baseline"]).casefold())
        return pairs, [path for path in baseline if path not in used_a], [path for path in candidate if path not in used_b]

    def _decision(self, kind: str, pair: dict[str, Any], images: tuple[Path, Path]) -> Any:
        if self.backend is None:
            pixel = float(pair["pixel_diff"])
            if kind == "noul":
                return {"answers": {"q": {"noul": min(1., pixel * 4.0)}}}
            if kind == "choice":
                # The visual-only fallback intentionally stays conservative.
                return {"answers": {"q": {"probabilities": {key: (0.7 if key == "other" else 0.3 / 4) for key in CHOICE_CATEGORIES}}}}
            return {"answers": {"q": {"probabilities": {key: (0.7 if key == "P2" else 0.3 / 3) for key in SEVERITIES}}}}
        instructions = {
            "noul": (
                "Comparing Image 1 (BEFORE) and Image 2 (AFTER), is there a real UI regression in Image 2 "
                "(clipped/overlapping control, missing chart, dim/unreadable low-contrast text, or broken template/price copy) "
                "rather than only harmless dynamic clock/battery/date/badge updates?"
            ),
            "choice": (
                "Compare Image 1 (BEFORE) and Image 2 (AFTER). "
                "Choose the category that best describes the difference."
            ),
            "score": (
                "Compare Image 1 (BEFORE) and Image 2 (AFTER). "
                "Rate the release severity from P3 (pass) to P0 (blocker)."
            ),
        }[kind]
        request: dict[str, Any] = {
            "state": {
                "screen": pair["title"],
                "view": "Image 1 is the BEFORE (baseline) crop and Image 2 is the AFTER (candidate) crop of the same changed UI region.",
            },
            "questions": {"q": {"type": kind, "instructions": instructions}},
        }
        if kind == "choice":
            request["questions"]["q"]["criteria"] = dict(CHOICE_CRITERIA)
        elif kind == "score":
            # score criteria are ordinal: low to high severity (P3 -> P0).
            # The official response uses numeric candidate ids ("0".."3"), mapped back below.
            request["questions"]["q"]["criteria"] = list(SEVERITY_CRITERIA)
        return self.backend.decide(request, images=[str(images[0]), str(images[1])])

    @staticmethod
    def _score_probabilities(result: Any) -> dict[str, float]:
        probabilities = _probabilities(result)
        order = tuple(reversed(SEVERITIES))
        mapped = {}
        for index, severity in enumerate(order):
            if str(index) in probabilities:
                mapped[severity] = probabilities[str(index)]
            elif severity in probabilities:
                mapped[severity] = probabilities[severity]
        return mapped

    def run(self, baseline_dir: str | Path, candidate_dir: str | Path, *, gate_threshold: float = .15,
            generate: bool = True, single_roi: bool = False, progress: Callable[..., Any] | None = None) -> dict[str, Any]:
        if not math.isfinite(float(gate_threshold)) or not 0 <= float(gate_threshold) <= 1:
            raise ValueError("gate_threshold must be between 0 and 1")
        started = time.perf_counter()
        baseline, candidate = _files(baseline_dir), _files(candidate_dir)
        display_titles: dict[str, str] = {}
        manifest_file = Path(baseline_dir).expanduser().resolve().parent / "manifest.json"
        if manifest_file.is_file():
            try:
                manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
                for item in manifest_data.get("cases", []):
                    base_name = Path(str(item.get("baseline", ""))).name
                    if base_name and isinstance(item.get("title"), str) and item["title"].strip():
                        display_titles[base_name] = item["title"].strip()
            except Exception:
                pass
        if progress: progress("embed", {"completed": 0, "total": len(baseline) + len(candidate)})
        matched, unmatched_a, unmatched_b = self._match(baseline, candidate)
        pairs: list[dict[str, Any]] = []
        total_embed_s = 0.0
        for index, match in enumerate(matched, 1):
            left, right = match["baseline"], match["candidate"]
            left_image, right_image = _image(left), _image(right)
            pixel = _pixel_diff(left_image, right_image)
            regions = _region_drift(left_image, right_image)
            pair_id = hashlib.sha1(f"{left.name}\0{right.name}".encode()).hexdigest()[:12]
            roi_boxes = self._prepare_roi_pairs(pair_id, left_image, right_image, 1 if single_roi else 2)
            pair = {"id": pair_id, "title": display_titles.get(left.name, left.stem.replace("_", " ").title()), "category": "benign_dynamic_change", "severity": "P3", "release": "PASS", "baseline": str(left), "candidate": str(right), "pixel_diff": pixel, "regions": regions, "roi_bbox": roi_boxes[0]["bbox"], "roi_boxes": roi_boxes, "match": {"method": match["method"], "similarity": match["similarity"], "similarity_256": match["similarity_256"], "similarity_1024": match["similarity_1024"], "baseline_name": left.name, "candidate_name": right.name}, "timings": {"embed_s": match["embed_s"]}, "decision_trace": {}, "choice_probs": {}, "score_probs": {}, "noul": 0.0, "early_exit": False, "report": None}
            total_embed_s += match["embed_s"]
            noul_started = time.perf_counter()
            for region, images in zip(roi_boxes, self._roi_paths[pair_id]):
                context = {**pair, "pixel_diff": region["drift"]} if len(roi_boxes) > 1 else pair
                noul_result = self._decision("noul", context, images)
                region["noul"] = max(0., min(1., _answer_noul(noul_result)))
                region["flagged"] = region["noul"] >= gate_threshold
                region["decision_trace"]["noul"] = noul_result
            pair["noul"] = max(region["noul"] for region in roi_boxes)
            pair["timings"]["gate_noul_s"] = time.perf_counter() - noul_started
            pair["decision_trace"]["noul"] = (roi_boxes[0]["decision_trace"]["noul"] if len(roi_boxes) == 1
                                                   else [region["decision_trace"]["noul"] for region in roi_boxes])
            flagged = [region for region in roi_boxes if region["flagged"]]
            pair["early_exit"] = not flagged
            pair["timings"]["generate_s"] = 0.0
            if flagged:
                choice_seconds = score_seconds = 0.0
                for region in flagged:
                    images = self._roi_paths[pair_id][region["index"]]
                    context = {**pair, "pixel_diff": region["drift"]} if len(roi_boxes) > 1 else pair
                    choice_started = time.perf_counter()
                    choice_result = self._decision("choice", context, images)
                    region["choice_probs"] = _probabilities(choice_result)
                    region["category"] = _winner(region["choice_probs"], CHOICE_CATEGORIES, "benign_dynamic_change")
                    choice_seconds += time.perf_counter() - choice_started
                    score_started = time.perf_counter()
                    score_result = self._decision("score", context, images)
                    region["score_probs"] = self._score_probabilities(score_result)
                    region["severity"] = _winner(region["score_probs"], SEVERITIES, "P2")
                    score_seconds += time.perf_counter() - score_started
                    region["decision_trace"].update({"choice": choice_result, "score": score_result})
                primary = min(flagged, key=lambda region: (SEVERITIES.index(region["severity"]), -region["noul"]))
                for key in ("category", "severity", "choice_probs", "score_probs"):
                    pair[key] = primary[key]
                pair["release"] = "BLOCK" if pair["severity"] in {"P0", "P1"} else ("HOLD" if pair["severity"] == "P2" else "REVIEW")
                pair["timings"].update({"classify_choice_s": choice_seconds, "severity_score_s": score_seconds})
                pair["decision_trace"].update({key: primary["decision_trace"][key] for key in ("choice", "score")})
                if generate:
                    self._generate_pair(pair)
            pairs.append(pair)
            self._paths[pair_id] = (left, right)
            if progress: progress("decide", {"completed": index, "total": len(matched), "pair_id": pair_id})
        regressions = sum(not pair["early_exit"] for pair in pairs)
        runtime = dict(getattr(self.backend, "runtime_info", {}) or {})
        runtime.setdefault("backend", "visual-fallback")
        runtime.setdefault("device", "cpu")
        runtime.setdefault("precision", "fp32")
        runtime.setdefault("real_model", False)
        result = {"schema_version": 1, "pairs": pairs, "unmatched_baseline": [{"name": path.name, "path": str(path)} for path in unmatched_a], "unmatched_candidate": [{"name": path.name, "path": str(path)} for path in unmatched_b], "gate_threshold": float(gate_threshold), "single_roi": bool(single_roi), "runtime": runtime, "summary": {"total": len(pairs), "regressions": regressions, "early_exits": sum(pair["early_exit"] for pair in pairs), "generated": sum(bool(pair.get("report")) for pair in pairs), "embed_s": total_embed_s, "wall_s": time.perf_counter() - started}}
        self.last_result = result
        self._pair_index = {str(pair["id"]): pair for pair in pairs}
        if progress: progress("complete", {"completed": len(pairs), "total": len(pairs)})
        return result

    def _generate_pair(self, pair: dict[str, Any]) -> dict[str, Any]:
        if pair.get("early_exit"):
            pair.setdefault("timings", {})["generate_s"] = 0.0
            return pair
        started = time.perf_counter()
        prompt = {
            "task": "Produce an actionable UI regression root-cause and repair report from this comparison.",
            "required_output": {"root_cause": "string", "evidence": ["string"], "repair": ["string"], "verification": ["string"]},
            "comparison": {"case_id": pair["id"], "baseline": pair["match"]["baseline_name"], "candidate": pair["match"]["candidate_name"], "category": pair["category"], "severity": pair["severity"], "pixel_diff": pair["pixel_diff"], "regions": pair["regions"]},
            "instruction": "Return only valid JSON with exactly the required_output fields. Do not claim evidence that is not visible in the comparison.",
        }
        prompt_text = json.dumps(prompt, ensure_ascii=False)
        if self.backend is None:
            payload = {"root_cause": "Visual drift is present in the fallback comparison; the synthetic visual signal cannot determine implementation cause.", "evidence": [f"Estimated pixel drift: {pair['pixel_diff']:.1%}"], "repair": ["Inspect the named screenshots and confirm the intended UI behavior before changing code."], "verification": ["Re-run the comparison after applying a reviewed fix."]}
            text, finish = (json.dumps(payload, ensure_ascii=False), "visual-fallback")
        else:
            top_regions = sorted(pair.get("regions", []), key=lambda r: float(r.get("drift", 0.0)), reverse=True)[:2]
            region_hint = ", ".join(f"{r['name']} ({float(r['drift']):.1%})" for r in top_regions)
            visual_prompt = (
                "You are a UI QA engineer comparing two screenshots of the same screen.\n"
                f"Screen: {pair['title']} | Triage category: {pair['category']} | Severity: {pair['severity']} | "
                f"Highest pixel-drift regions: {region_hint}.\n"
                "Describe the exact visible visual/UI defect in the Candidate screenshot compared with the Baseline, "
                "give the likely CSS/layout/component root cause, and provide 2 concrete fix & verification steps. "
                "Be concise and ground every detail strictly in what is visible in the two screenshots."
            )
            content = []
            roi_paths = self._roi_paths.get(pair["id"], [])
            single = len(pair.get("roi_boxes", [])) == 1
            for region in pair.get("roi_boxes", []):
                if not region["flagged"]:
                    continue
                roi_left, roi_right = roi_paths[region["index"]]
                label = "" if single else f"ROI #{region['index'] + 1} {region['bbox']} | {region['category']} | {region['severity']} "
                content.extend([
                    {"type": "text", "text": label + "BEFORE (Baseline changed region):"},
                    {"type": "image", "path": str(roi_left)},
                    {"type": "text", "text": label + "AFTER (Candidate changed region):"},
                    {"type": "image", "path": str(roi_right)},
                ])
            content.append({"type": "text", "text": visual_prompt if single else visual_prompt + " Cover every labeled ROI and its visible defect in the report."})
            text, finish = _text(self.backend.generate(content, max_new_tokens=220))
        pair["report"] = {"text": text, "finish_reason": finish}
        pair.setdefault("timings", {})["generate_s"] = time.perf_counter() - started
        return pair

    def generate_report(self, pair_id: str) -> dict[str, Any]:
        pair = self._pair_index.get(str(pair_id))
        if pair is None:
            raise KeyError(f"unknown pair id: {pair_id}")
        self._generate_pair(pair)
        if self.last_result is not None:
            self.last_result["summary"]["generated"] = sum(bool(item.get("report")) for item in self.last_result["pairs"])
        return pair

    def close(self) -> None:
        if self.backend is not None and hasattr(self.backend, "close"):
            self.backend.close()
        if self._roi_root is not None:
            shutil.rmtree(self._roi_root, ignore_errors=True)
            self._roi_root = None


# Backwards-compatible short name for the server and CLI.
Engine = RegressionEngine
