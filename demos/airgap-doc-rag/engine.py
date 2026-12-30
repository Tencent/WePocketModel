"""Core single-model multimodal document RAG engine powered by WePocketModel.

Pipeline (all stages share ONE resident WePM backbone with zero extra models):
  1. Hybrid Visual + Lexical Recall (embed + RRF):
       - Multi-region visual embeddings (full page + 4 overlapping quadrant tiles)
         eliminate small-text/corner-diagram dilution on dense slides.
       - Native PDF/PPTX/DOCX text + metadata BM25 fused via RRF handles exact
         short keywords, IP addresses, and SKU numbers.
  2. Adaptive J-Slot Reranking, Routing & Early-Exit Gate (decide):
       - noul:   Cross-encoder visual verification per candidate (with automatic
                 cascade expansion when initial Top-K misses the gate).
       - choice: Single-page vs multi-page interleaved synthesis router, plus
                 automatic semantic page tagging at upload/ingest time.
       - score:  4-level ordinal evidence sufficiency calibration.
  3. Grounded Generation (generate):
       - Interleaved visual QA citing [Page N]; skipped completely (0.0s decode)
         when J-slot abstains on out-of-scope queries.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".heic", ".heif"}
OFFICE_EXTENSIONS = {".pptx", ".ppt", ".odp", ".docx", ".doc"}
PDF_EXTENSION = ".pdf"
MAX_CONVERT_PAGES = 30

# Full-page view + 4 overlapping 64%x64% quadrants so fine-grained text/diagrams
# in any corner retain high visual density without boundary slicing.
TILE_BOXES: tuple[tuple[float, float, float, float], ...] = (
    (0.0, 0.0, 1.0, 1.0),
    (0.0, 0.0, 0.64, 0.64),
    (0.36, 0.0, 1.0, 0.64),
    (0.0, 0.36, 0.64, 1.0),
    (0.36, 0.36, 1.0, 1.0),
)

SUFFICIENCY_RUBRIC = [
    "Unrelated — the attached pages do not cover the question asked.",
    "Weak — touches a related theme but lacks the specific facts or numbers required.",
    "Sufficient — contains enough concrete facts to answer the user's question.",
    "Exact match — directly presents every required figure, label, or statement.",
]

ROUTE_CRITERIA = {
    "single_page_qa": (
        "A single attached document page directly contains all the facts needed "
        "to answer the user's question."
    ),
    "cross_page_compare": (
        "Answering the user's question requires combining or comparing facts "
        "across two or more distinct attached document pages."
    ),
    "abstain": (
        "The attached document pages do not contain the specific information "
        "requested by the user, so the assistant must abstain instead of guessing."
    ),
}

INGEST_CATEGORY_CRITERIA = {
    "pricing_table": "Product specifications, pricing tiers, discounts, cost breakdown, or quotation tables.",
    "topology_flow": "Network topology diagram, system architecture, server IP connections, or workflow arrows.",
    "data_chart": "Statistical bar chart, donut/pie chart, line graph, regional sales, or KPI metrics.",
    "contract_policy": "Contract clauses, warranty/repair policy, travel reimbursement rules, or stamped legal review.",
    "schedule_plan": "Launch schedule, project milestones, delivery timeline, or staffing plan.",
}

INGEST_CATEGORY_LABELS = {
    "pricing_table": ("Pricing & Specs", "价格配置表"),
    "topology_flow": ("Topology & Flow", "网络拓扑图"),
    "data_chart": ("Data Chart", "数据统计图"),
    "contract_policy": ("Policy & Terms", "条款与制度"),
    "schedule_plan": ("Schedule & Plan", "排期计划表"),
}


@dataclass
class PageRecord:
    page: int
    file: str
    path: str
    title: str
    sha256: str
    source: str = "builtin"
    deck: str = "benchmark_en"
    title_zh: str = ""
    tags: list[str] = field(default_factory=list)
    tags_zh: list[str] = field(default_factory=list)
    doc_name: str = ""
    doc_name_zh: str = ""
    doc_page: int = 1
    doc_total_pages: int = 1
    lexical_text: str = ""
    auto_category: str = ""
    auto_category_conf: float = 0.0

    def bm25_terms(self) -> tuple[Counter[str], int]:
        """Reuse term counts while the searchable fields of this page match."""
        fields = (
            self.title, self.title_zh, self.doc_name, self.doc_name_zh,
            " ".join(self.tags), " ".join(self.tags_zh), self.lexical_text,
        )
        # Keep the cache on the page, outside dataclass fields exported by asdict.
        cached = getattr(self, "_bm25_cache", None)
        if cached is None or cached[0] != fields:
            tokens = _tokenize_for_bm25(" ".join(fields))
            cached = fields, (Counter(tokens), max(1, len(tokens)))
            self._bm25_cache = cached
        return cached[1]


@dataclass
class RetrievalCandidate:
    page: int
    title: str
    file: str
    path: str
    cosine_score: float
    title_zh: str = ""
    doc_name: str = ""
    doc_name_zh: str = ""
    doc_page: int = 1
    doc_total_pages: int = 1
    coarse_rank: int = 1
    rerank_rank: int = 1
    rank_delta: int = 0
    expanded_recall: bool = False
    gate_prob: float | None = None
    gate_kept: bool = False
    gate_seconds: float = 0.0
    native_visual_tokens: int = 0
    compact_visual_tokens: int = 0


@dataclass
class QueryTrace:
    query: str
    query_image: str | None
    top_k: int
    gate_threshold: float
    candidates: list[RetrievalCandidate]
    verified_pages: list[int]
    router_probs: dict[str, float]
    router_raw_choice: str
    final_route: str
    abstained: bool
    abstain_reason: str | None
    sufficiency_probs: dict[str, float]
    sufficiency_level: int
    sufficiency_label: str
    sufficiency_expected: float
    answer: str
    cited_pages: list[int]
    timings: dict[str, float]
    mgvb_stats: dict[str, Any]
    expanded_recall_used: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _humanize_stem(stem: str) -> str:
    return stem.replace("_", " ").replace("-", " ").strip().title()


def _tokenize_for_bm25(text: str) -> list[str]:
    """Zero-dependency bilingual tokenizer: ASCII alphanumerics/IPs + CJK unigrams & bigrams."""
    cleaned = text.lower().replace(",", "")
    tokens: list[str] = []
    # Keep dotted IPs/versions and plain words/numbers
    for tok in re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", cleaned):
        tokens.append(tok)
        if "." in tok:
            tokens.extend(part for part in tok.split(".") if part)
    # CJK contiguous spans -> unigrams + bigrams for short Chinese keyword precision
    for span in re.findall(r"[\u4e00-\u9fff]+", cleaned):
        tokens.extend(list(span))
        if len(span) >= 2:
            tokens.extend(span[i : i + 2] for i in range(len(span) - 1))
    return tokens


def extract_native_page_texts(doc_path: Path, page_count: int) -> list[str]:
    """Extract per-page selectable text from PDF/PPTX/DOCX when available (zero extra deps)."""
    suf = doc_path.suffix.lower()
    texts = [""] * max(1, page_count)
    try:
        if suf == PDF_EXTENSION:
            pdftotext = shutil.which("pdftotext")
            if pdftotext:
                res = subprocess.run(
                    [pdftotext, "-enc", "UTF-8", str(doc_path), "-"],
                    check=False,
                    capture_output=True,
                    timeout=20,
                )
                raw_pages = res.stdout.decode("utf-8", errors="ignore").split("\f")
                for idx in range(min(len(texts), len(raw_pages))):
                    texts[idx] = raw_pages[idx].strip()
        elif suf == ".pptx":
            with zipfile.ZipFile(doc_path, "r") as zf:
                for idx in range(1, page_count + 1):
                    member = f"ppt/slides/slide{idx}.xml"
                    if member in zf.namelist():
                        root = ET.fromstring(zf.read(member))
                        runs = [el.text.strip() for el in root.iter() if el.text and el.text.strip()]
                        texts[idx - 1] = " ".join(runs)
        elif suf == ".docx":
            with zipfile.ZipFile(doc_path, "r") as zf:
                if "word/document.xml" in zf.namelist():
                    root = ET.fromstring(zf.read("word/document.xml"))
                    joined = " ".join(el.text.strip() for el in root.iter() if el.text and el.text.strip())
                    texts[0] = joined
    except Exception:
        pass
    return texts


def _rasterize_pdf(
    pdf_path: Path,
    target_dir: Path,
    dpi: int = 150,
    max_pages: int = MAX_CONVERT_PAGES,
) -> list[Path]:
    """Render a PDF into PNG pages using pdftoppm or pypdfium2 when available."""
    target_dir.mkdir(parents=True, exist_ok=True)
    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm:
        prefix = target_dir / "page"
        subprocess.run(
            [pdftoppm, "-png", "-r", str(dpi), "-l", str(max_pages), str(pdf_path), str(prefix)],
            check=True,
            capture_output=True,
        )
        return sorted(target_dir.glob("page-*.png"))

    try:
        import pypdfium2 as pdfium  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PDF input requires either 'pdftoppm' (poppler-utils) or 'pypdfium2'. "
            "Install poppler-utils or `pip install pypdfium2`, or pass PNG/JPG slide images."
        ) from exc

    doc = pdfium.PdfDocument(str(pdf_path))
    rendered: list[Path] = []
    scale = dpi / 72.0
    total = min(len(doc), max_pages)
    for idx in range(total):
        page = doc[idx]
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil()
        out = target_dir / f"page-{idx + 1:03d}.png"
        pil_img.save(out)
        rendered.append(out)
    return rendered


def _convert_office_to_pdf(office_path: Path, target_dir: Path) -> Path:
    """Convert .pptx/.ppt/.odp/.docx to PDF offline using headless LibreOffice."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        raise RuntimeError(
            f"{office_path.suffix} conversion requires LibreOffice (`soffice` / `libreoffice`) "
            "installed locally. Alternatively export the presentation as PDF or PNGs first."
        )
    target_dir.mkdir(parents=True, exist_ok=True)
    profile_dir = target_dir / "_lo_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            soffice,
            "--headless",
            "--norestore",
            f"-env:UserInstallation={profile_dir.resolve().as_uri()}",
            "--convert-to",
            "pdf",
            "--outdir",
            str(target_dir),
            str(office_path),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    pdf_out = target_dir / f"{office_path.stem}.pdf"
    if not pdf_out.is_file():
        candidates = sorted(target_dir.glob("*.pdf"))
        if not candidates:
            raise RuntimeError(f"LibreOffice did not produce a PDF for {office_path.name}")
        pdf_out = candidates[0]
    return pdf_out


def rasterize_document(
    doc_path: Path,
    target_dir: Path,
    *,
    dpi: int = 150,
    max_pages: int = MAX_CONVERT_PAGES,
) -> list[Path]:
    """Convert a local PDF or PPT/PPTX/DOCX file into ordered PNG page images."""
    suf = doc_path.suffix.lower()
    if suf == PDF_EXTENSION:
        return _rasterize_pdf(doc_path, target_dir, dpi=dpi, max_pages=max_pages)
    if suf in OFFICE_EXTENSIONS:
        pdf_path = _convert_office_to_pdf(doc_path, target_dir / "_pdf")
        return _rasterize_pdf(pdf_path, target_dir / "_pages", dpi=dpi, max_pages=max_pages)
    raise ValueError(f"Unsupported document format for rasterization: {suf}")


def discover_pages(docs_path: Path, pdf_cache_root: Path | None = None) -> tuple[str, list[PageRecord]]:
    """Collect ordered document page images from a directory, image, or PDF/Office file."""
    docs_path = docs_path.expanduser().resolve()
    if not docs_path.exists():
        raise FileNotFoundError(f"Document path does not exist: {docs_path}")

    if docs_path.is_file():
        suf = docs_path.suffix.lower()
        if suf == PDF_EXTENSION or suf in OFFICE_EXTENSIONS:
            out_dir = (pdf_cache_root or Path(tempfile.gettempdir()) / "wepm_airgap_docs") / _sha256_file(docs_path)[:12]
            existing = sorted(out_dir.rglob("page-*.png"))
            images = existing if existing else rasterize_document(docs_path, out_dir)
            native_texts = extract_native_page_texts(docs_path, len(images))
            pages = [
                PageRecord(
                    page=i,
                    file=img.name,
                    path=str(img),
                    title=f"{docs_path.stem} — Page {i}",
                    title_zh=f"{docs_path.stem} · 第 {i} 页",
                    sha256=_sha256_file(img),
                    doc_name=docs_path.name,
                    doc_name_zh=docs_path.name,
                    doc_page=i,
                    doc_total_pages=len(images),
                    lexical_text=native_texts[i - 1] if i - 1 < len(native_texts) else "",
                )
                for i, img in enumerate(images, start=1)
            ]
            return docs_path.stem, pages
        if suf in IMAGE_EXTENSIONS:
            return docs_path.stem, [
                PageRecord(
                    page=1,
                    file=docs_path.name,
                    path=str(docs_path),
                    title=_humanize_stem(docs_path.stem),
                    title_zh=_humanize_stem(docs_path.stem),
                    sha256=_sha256_file(docs_path),
                    doc_name=docs_path.name,
                    doc_name_zh=docs_path.name,
                    doc_page=1,
                    doc_total_pages=1,
                )
            ]
        raise ValueError(f"Unsupported file format: {docs_path.suffix}")

    manifest_file = docs_path / "manifest.json"
    if manifest_file.is_file():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        deck_title = manifest.get("deck_title", docs_path.name)
        pages = []
        for idx, item in enumerate(manifest.get("pages", []), start=1):
            img_path = (docs_path / item["file"]).resolve()
            if not img_path.is_file():
                raise FileNotFoundError(f"Manifest page missing: {img_path}")
            title = str(item.get("title") or _humanize_stem(img_path.stem))
            doc_name = str(item.get("doc_name") or img_path.name)
            pages.append(
                PageRecord(
                    page=int(item.get("page", idx)),
                    file=img_path.name,
                    path=str(img_path),
                    title=title,
                    sha256=_sha256_file(img_path),
                    source="builtin",
                    deck=str(item.get("deck") or "benchmark_en"),
                    title_zh=str(item.get("title_zh") or title),
                    tags=[str(x) for x in item.get("tags", [])],
                    tags_zh=[str(x) for x in item.get("tags_zh", item.get("tags", []))],
                    doc_name=doc_name,
                    doc_name_zh=str(item.get("doc_name_zh") or doc_name),
                    doc_page=int(item.get("doc_page", idx)),
                    doc_total_pages=int(item.get("doc_total_pages", 1)),
                    lexical_text=str(item.get("lexical_text") or ""),
                )
            )
        if pages:
            return deck_title, pages

    collected: list[tuple[str, Path, str]] = []
    for entry in sorted(docs_path.iterdir()):
        if not entry.is_file():
            continue
        suf = entry.suffix.lower()
        if suf in IMAGE_EXTENSIONS:
            collected.append((_humanize_stem(entry.stem), entry.resolve(), ""))
        elif suf == PDF_EXTENSION or suf in OFFICE_EXTENSIONS:
            doc_dir = (pdf_cache_root or Path(tempfile.gettempdir()) / "wepm_airgap_docs") / _sha256_file(entry)[:12]
            existing = sorted(doc_dir.rglob("page-*.png"))
            imgs = existing if existing else rasterize_document(entry, doc_dir)
            ntexts = extract_native_page_texts(entry, len(imgs))
            for p_idx, img in enumerate(imgs, start=1):
                collected.append((f"{entry.stem} — Page {p_idx}", img.resolve(), ntexts[p_idx - 1] if p_idx - 1 < len(ntexts) else ""))

    if not collected:
        raise ValueError(f"No supported slide/document images found in {docs_path}")

    pages = [
        PageRecord(
            page=i,
            file=path.name,
            path=str(path),
            title=title,
            title_zh=title,
            sha256=_sha256_file(path),
            lexical_text=ltxt,
        )
        for i, (title, path, ltxt) in enumerate(collected, start=1)
    ]
    return docs_path.name, pages


def _sum_visual_tokens(meta_list: list[dict[str, Any]]) -> dict[str, Any]:
    native_total = 0
    compact_total = 0
    for meta in meta_list:
        native_total += sum(int(x) for x in meta.get("native_visual_tokens", []))
        compact_total += sum(int(x) for x in meta.get("compact_visual_tokens", []))
    reduction_pct = (
        round((1.0 - compact_total / native_total) * 100.0, 1) if native_total > 0 else 0.0
    )
    return {
        "native_visual_tokens": native_total,
        "compact_visual_tokens": compact_total,
        "reduction_pct": reduction_pct,
    }


class AirGapDocRAG:
    """Single-resident-model air-gapped multimodal document RAG pipeline."""

    def __init__(
        self,
        backend: Any,
        docs_path: Path,
        *,
        cache_dir: Path | None = None,
    ) -> None:
        self.backend = backend
        self.docs_path = docs_path.expanduser().resolve()
        self.cache_dir = (
            cache_dir.expanduser().resolve()
            if cache_dir is not None
            else Path.home() / ".cache" / "wepm-airgap-doc-rag"
        )
        self.deck_title, self.pages = discover_pages(
            self.docs_path, pdf_cache_root=self.cache_dir / "pdf_pages"
        )
        self.embeddings: np.ndarray | None = None
        self.tile_embeddings: np.ndarray | None = None
        self.index_stats: dict[str, Any] = {}

    def _cache_paths(self) -> tuple[Path, Path]:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        model_key = hashlib.sha256(
            f"v2|{self.backend.info.model_spec}|{self.backend.info.backend}|{self.backend.embedding_dim}|{self.docs_path}".encode(
                "utf-8"
            )
        ).hexdigest()[:16]
        return (
            self.cache_dir / f"index_{model_key}.npz",
            self.cache_dir / f"index_{model_key}.json",
        )

    def _encode_page_views(self, image_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
        """Encode full-page + 4 overlapping regional quadrant vectors via WePM E-slot."""
        res_global = self.backend.embed([{"type": "image", "path": image_path}])
        g_vec = np.asarray(res_global["vector"], dtype=np.float32)
        g_norm = float(np.linalg.norm(g_vec))
        if g_norm > 0:
            g_vec = g_vec / g_norm

        if getattr(self.backend.info, "backend", "") == "mock":
            views = np.repeat(g_vec[None, :], len(TILE_BOXES), axis=0).astype(np.float32)
            return views, res_global["input"]

        tile_vecs = [g_vec]
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            with tempfile.TemporaryDirectory(prefix="wepm_tiles_") as tmp:
                tmp_dir = Path(tmp)
                for t_idx, (x0, y0, x1, y1) in enumerate(TILE_BOXES[1:], start=1):
                    crop = rgb.crop((int(w * x0), int(h * y0), int(w * x1), int(h * y1)))
                    crop_path = tmp_dir / f"{image_path.stem}_tile{t_idx}.png"
                    crop.save(crop_path, format="PNG")
                    t_res = self.backend.embed([{"type": "image", "path": crop_path}])
                    tv = np.asarray(t_res["vector"], dtype=np.float32)
                    tn = float(np.linalg.norm(tv))
                    if tn > 0:
                        tv = tv / tn
                    tile_vecs.append(tv)
        return np.stack(tile_vecs, axis=0).astype(np.float32), res_global["input"]

    def build_index(self, force: bool = False) -> dict[str, Any]:
        """Encode all document pages with multi-region WePM E-slot embeddings (SHA-256 cached)."""
        npz_path, meta_path = self._cache_paths()
        cached_tiles: dict[str, np.ndarray] = {}

        if not force and npz_path.is_file() and meta_path.is_file():
            try:
                saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                # The archive and sidecar are written separately. Never apply a
                # different run's page order to the rows of this matrix.
                with np.load(npz_path) as saved_npz:
                    digests = saved_meta.get("sha256")
                    if (
                        saved_meta.get("embedding_dim") == self.backend.embedding_dim
                        and "sha256" in saved_npz
                        and saved_npz["sha256"].tolist() == digests
                    ):
                        mat = saved_npz["tile_vectors"]
                        if mat.shape == (len(digests), len(TILE_BOXES), self.backend.embedding_dim):
                            cached_tiles = dict(zip(digests, mat))
            except Exception:
                cached_tiles = {}

        start = time.monotonic()
        all_tiles: list[np.ndarray] = []
        cache_hits = 0
        encoded_count = 0
        embed_metas: list[dict[str, Any]] = []

        for record in self.pages:
            if record.sha256 in cached_tiles:
                all_tiles.append(cached_tiles[record.sha256])
                cache_hits += 1
            else:
                views, meta = self._encode_page_views(Path(record.path))
                all_tiles.append(views)
                embed_metas.append(meta)
                encoded_count += 1

        tile_matrix = np.stack(all_tiles, axis=0).astype(np.float32)
        self.tile_embeddings = tile_matrix
        self.embeddings = tile_matrix[:, 0, :]

        digests = [p.sha256 for p in self.pages]
        np.savez_compressed(npz_path, tile_vectors=tile_matrix, vectors=self.embeddings, sha256=digests)
        meta_path.write_text(
            json.dumps(
                {
                    "deck_title": self.deck_title,
                    "model": self.backend.info.model_spec,
                    "embedding_dim": self.backend.embedding_dim,
                    "views_per_page": len(TILE_BOXES),
                    "sha256": digests,
                    "files": [p.file for p in self.pages],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        self.index_stats = {
            "total_pages": len(self.pages),
            "encoded_pages": encoded_count,
            "cache_hits": cache_hits,
            "embedding_dim": self.backend.embedding_dim,
            "views_per_page": len(TILE_BOXES),
            "index_seconds": round(time.monotonic() - start, 3),
            "mgvb": _sum_visual_tokens(embed_metas),
        }
        return self.index_stats

    def auto_classify_page(self, image_path: Path) -> tuple[str, float]:
        """Automatically classify a newly uploaded page via single-pass J-slot choice."""
        req = {
            "state": f"Newly ingested document page: {image_path.name}",
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": "Classify the primary visual content type of this document page.",
                    "criteria": INGEST_CATEGORY_CRITERIA,
                }
            },
        }
        res = self.backend.decide(req, images=[image_path])
        probs = {k: float(v) for k, v in res["answers"]["q"]["probabilities"].items()}
        best_key = max(probs, key=probs.get)
        return best_key, round(probs[best_key], 4)

    def add_page_image(
        self,
        image_path: Path,
        title: str | None = None,
        source: str = "uploaded",
        tags: list[str] | None = None,
        tags_zh: list[str] | None = None,
        doc_name: str | None = None,
        doc_name_zh: str | None = None,
        doc_page: int = 1,
        doc_total_pages: int = 1,
        lexical_text: str = "",
        auto_tag: bool = True,
    ) -> PageRecord:
        """Append a new local slide/document image, auto-tag via J-slot, and update the index."""
        image_path = image_path.expanduser().resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        label = title or _humanize_stem(image_path.stem)
        src_doc = doc_name or image_path.name

        auto_cat = ""
        auto_conf = 0.0
        base_tags = list(tags) if tags is not None else ["Uploaded"]
        base_tags_zh = list(tags_zh) if tags_zh is not None else ["新上传"]
        if auto_tag:
            try:
                auto_cat, auto_conf = self.auto_classify_page(image_path)
                lbl_en, lbl_zh = INGEST_CATEGORY_LABELS.get(auto_cat, ("Document", "文档页"))
                if lbl_en not in base_tags:
                    base_tags.insert(0, lbl_en)
                if lbl_zh not in base_tags_zh:
                    base_tags_zh.insert(0, lbl_zh)
            except Exception:
                pass

        next_page = max((p.page for p in self.pages), default=0) + 1
        record = PageRecord(
            page=next_page,
            file=image_path.name,
            path=str(image_path),
            title=label,
            title_zh=label,
            sha256=_sha256_file(image_path),
            source=source,
            deck="uploaded" if source == "uploaded" else "custom",
            tags=base_tags,
            tags_zh=base_tags_zh,
            doc_name=src_doc,
            doc_name_zh=doc_name_zh or src_doc,
            doc_page=doc_page,
            doc_total_pages=doc_total_pages,
            lexical_text=lexical_text,
            auto_category=auto_cat,
            auto_category_conf=auto_conf,
        )
        # Before the first query the existing pages may not have vectors yet.
        if self.pages and self.tile_embeddings is None:
            self.build_index()
        views, _ = self._encode_page_views(image_path)
        self.pages.append(record)
        if self.tile_embeddings is None:
            self.tile_embeddings = views[None, :, :]
            self.embeddings = views[None, 0, :]
        else:
            self.tile_embeddings = np.concatenate([self.tile_embeddings, views[None, :, :]], axis=0)
            self.embeddings = self.tile_embeddings[:, 0, :]
        self.index_stats["total_pages"] = len(self.pages)
        return record

    def remove_page(self, page_num: int) -> PageRecord:
        """Remove an uploaded page and its embeddings from the in-memory index."""
        idx = next((i for i, p in enumerate(self.pages) if p.page == page_num), None)
        if idx is None:
            raise ValueError(f"Page {page_num} not found.")
        rec = self.pages[idx]
        if rec.source != "uploaded":
            raise ValueError(f"Built-in Page {page_num} cannot be deleted; only uploaded pages can be removed.")
        self.pages.pop(idx)
        if self.tile_embeddings is not None and idx < len(self.tile_embeddings):
            self.tile_embeddings = np.delete(self.tile_embeddings, idx, axis=0)
            self.embeddings = self.tile_embeddings[:, 0, :] if len(self.tile_embeddings) else None
        elif self.embeddings is not None and idx < len(self.embeddings):
            self.embeddings = np.delete(self.embeddings, idx, axis=0)
        self.index_stats["total_pages"] = len(self.pages)
        return rec

    def clear_uploaded_pages(self) -> list[int]:
        """Remove all uploaded pages from the in-memory index."""
        keep_indices = [i for i, p in enumerate(self.pages) if p.source != "uploaded"]
        removed = [p.page for p in self.pages if p.source == "uploaded"]
        if not removed:
            return []
        self.pages = [self.pages[i] for i in keep_indices]
        if self.tile_embeddings is not None:
            self.tile_embeddings = self.tile_embeddings[keep_indices] if keep_indices else None
            self.embeddings = self.tile_embeddings[:, 0, :] if self.tile_embeddings is not None else None
        elif self.embeddings is not None:
            self.embeddings = self.embeddings[keep_indices] if keep_indices else None
        self.index_stats["total_pages"] = len(self.pages)
        return removed

    def _bm25_scores(self, query: str, indices: list[int]) -> dict[int, float]:
        q_tokens = _tokenize_for_bm25(query)
        if not q_tokens or not indices:
            return {idx: 0.0 for idx in indices}
        docs_tokens: dict[int, Counter[str]] = {}
        doc_lens: dict[int, int] = {}
        df: Counter[str] = Counter()
        # Document frequencies depend on the selected scope. Only query terms
        # need an IDF, even when a page contains thousands of distinct tokens.
        query_terms = set(q_tokens)
        for idx in indices:
            cnt, length = self.pages[idx].bm25_terms()
            docs_tokens[idx] = cnt
            doc_lens[idx] = length
            for term in query_terms:
                if term in cnt:
                    df[term] += 1

        n_docs = len(indices)
        idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        avgdl = sum(doc_lens.values()) / max(1, n_docs)
        k1, b = 1.5, 0.75
        scores: dict[int, float] = {}
        for idx in indices:
            s = 0.0
            cnt = docs_tokens[idx]
            dl = doc_lens[idx]
            for qt in q_tokens:
                tf = cnt.get(qt, 0)
                if tf <= 0:
                    continue
                s += idf[qt] * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl))
            scores[idx] = s
        return scores

    def _retrieve(
        self,
        query: str,
        query_image: Path | None,
        top_k: int,
        allowed_indices: list[int] | None = None,
    ) -> tuple[list[RetrievalCandidate], float, dict[str, Any]]:
        if self.tile_embeddings is None or self.embeddings is None:
            self.build_index()
        assert self.tile_embeddings is not None

        content: list[dict[str, Any]] = []
        if query_image is not None:
            content.append({"type": "image", "path": query_image.resolve()})
        if query.strip():
            content.append({"type": "text", "text": query.strip()})
        if not content:
            raise ValueError("Provide a text query, a query image, or both.")

        res = self.backend.embed(content)
        q_vec = np.asarray(res["vector"], dtype=np.float32)
        norm = float(np.linalg.norm(q_vec))
        if norm > 0:
            q_vec = q_vec / norm

        indices = allowed_indices if allowed_indices is not None else list(range(len(self.pages)))
        if not indices:
            raise ValueError("Selected document scope has no pages yet. Upload a slide or switch scope.")

        # Multi-region visual score: max(full-page cosine, best regional quadrant cosine)
        all_view_sims = np.einsum("nvd,d->nv", self.tile_embeddings, q_vec)
        vis_scores: dict[int, float] = {}
        for idx in indices:
            g_sim = float(all_view_sims[idx, 0])
            r_sim = float(np.max(all_view_sims[idx, 1:])) if all_view_sims.shape[1] > 1 else g_sim
            if query_image is not None:
                vis_scores[idx] = max(g_sim, r_sim)
            else:
                vis_scores[idx] = max(g_sim, 0.985 * r_sim)

        # Hybrid RRF fusion with zero-dependency lexical BM25 when text query is present
        if query.strip() and query_image is None:
            bm25 = self._bm25_scores(query, indices)
            max_bm25 = max(bm25.values()) if bm25 else 0.0
            vis_order = sorted(indices, key=lambda i: vis_scores[i], reverse=True)
            vis_rank = {i: r for r, i in enumerate(vis_order, start=1)}
            if max_bm25 > 0:
                lex_order = sorted(indices, key=lambda i: (bm25[i], vis_scores[i]), reverse=True)
                lex_rank = {i: r for r, i in enumerate(lex_order, start=1)}
                combined = {
                    i: (1.0 / (20.0 + vis_rank[i]))
                    + (0.85 / (20.0 + lex_rank[i]) if bm25[i] > 0 else 0.0)
                    + 0.05 * vis_scores[i]
                    for i in indices
                }
                ranked_indices = sorted(indices, key=lambda i: (combined[i], vis_scores[i]), reverse=True)
            else:
                ranked_indices = vis_order
        else:
            ranked_indices = sorted(indices, key=lambda i: vis_scores[i], reverse=True)

        k = min(max(1, top_k), len(ranked_indices))
        candidates = [
            RetrievalCandidate(
                page=self.pages[idx].page,
                title=self.pages[idx].title,
                title_zh=self.pages[idx].title_zh or self.pages[idx].title,
                file=self.pages[idx].file,
                path=self.pages[idx].path,
                cosine_score=round(float(vis_scores[idx]), 4),
                doc_name=self.pages[idx].doc_name or self.pages[idx].file,
                doc_name_zh=self.pages[idx].doc_name_zh or self.pages[idx].doc_name or self.pages[idx].file,
                doc_page=self.pages[idx].doc_page,
                doc_total_pages=self.pages[idx].doc_total_pages,
                coarse_rank=rank_pos,
                rerank_rank=rank_pos,
            )
            for rank_pos, idx in enumerate(ranked_indices[:k], start=1)
        ]
        return candidates, float(res["seconds"]), res["input"]

    def _gate_batch(
        self,
        query: str,
        batch: list[RetrievalCandidate],
        gate_threshold: float,
    ) -> tuple[float, list[dict[str, Any]]]:
        """Run WePM J-slot binary (noul) cross-encoder verification on a batch of pages."""
        total_sec = 0.0
        metas: list[dict[str, Any]] = []
        for cand in batch:
            req = {
                "state": f"User query: {query}\nInspecting attached visual page: Page {cand.page}",
                "questions": {
                    "q": {
                        "type": "noul",
                        "instructions": (
                            "Inspect the attached document page image carefully. "
                            "Is this page directly relevant to the user's query — i.e., does it "
                            "contain matching topics, entities/keywords, numbers, charts, tables, "
                            "or diagram elements that help address the query?"
                        ),
                    }
                },
            }
            res = self.backend.decide(req, images=[Path(cand.path)])
            prob = float(res["answers"]["q"]["noul"])
            cand.gate_prob = round(prob, 4)
            cand.gate_kept = prob >= gate_threshold
            cand.gate_seconds = round(float(res["seconds"]), 3)
            inp = res["input"]
            cand.native_visual_tokens = sum(int(x) for x in inp.get("native_visual_tokens", []))
            cand.compact_visual_tokens = sum(int(x) for x in inp.get("compact_visual_tokens", []))
            total_sec += float(res["seconds"])
            metas.append(inp)
        return total_sec, metas

    def _apply_short_query_calibration(
        self,
        query: str,
        inspected: list[RetrievalCandidate],
        gate_threshold: float,
    ) -> list[RetrievalCandidate]:
        verified = [c for c in inspected if c.gate_kept]
        if not verified and len(query.strip()) <= 12 and inspected:
            ranked_by_gate = sorted(inspected, key=lambda c: c.gate_prob or 0.0, reverse=True)
            top_p = ranked_by_gate[0].gate_prob or 0.0
            second_p = (ranked_by_gate[1].gate_prob or 0.0) if len(ranked_by_gate) > 1 else 0.0
            if top_p >= min(gate_threshold, 0.22) and (len(ranked_by_gate) == 1 or top_p >= max(0.22, second_p * 2.2)):
                ranked_by_gate[0].gate_kept = True
                verified = [ranked_by_gate[0]]
        return verified

    def _route_query(
        self,
        query: str,
        eval_candidates: list[RetrievalCandidate],
    ) -> tuple[str, dict[str, float], float, dict[str, Any]]:
        """Stage 2b: Multi-page structured choice router via WePM J-slot."""
        page_summary = ", ".join(
            f"Page {c.page} (relevance={c.gate_prob:.2f})"
            for c in eval_candidates
        )
        req = {
            "state": f"User question: {query}\nAttached visual pages ({len(eval_candidates)}): {page_summary}",
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": (
                        "Look at the attached document page image(s) and choose the single best "
                        "execution path for answering the user's question."
                    ),
                    "criteria": ROUTE_CRITERIA,
                }
            },
        }
        images = [Path(c.path) for c in eval_candidates[:4]]
        res = self.backend.decide(req, images=images)
        probs = {
            k: round(float(v), 4)
            for k, v in res["answers"]["q"]["probabilities"].items()
        }
        chosen = max(probs, key=probs.get)
        return chosen, probs, float(res["seconds"]), res["input"]

    def _score_sufficiency(
        self,
        query: str,
        eval_candidates: list[RetrievalCandidate],
    ) -> tuple[int, dict[str, float], float, float, dict[str, Any]]:
        """Stage 2c: Ordinal evidence sufficiency audit via WePM J-slot (score)."""
        page_summary = ", ".join(f"Page {c.page}" for c in eval_candidates)
        req = {
            "state": f"User question: {query}\nAttached visual pages: {page_summary}",
            "questions": {
                "q": {
                    "type": "score",
                    "instructions": (
                        "Rate how completely the attached document page image(s) supply the "
                        "exact evidence needed to answer the user's question."
                    ),
                    "criteria": SUFFICIENCY_RUBRIC,
                }
            },
        }
        images = [Path(c.path) for c in eval_candidates[:4]]
        res = self.backend.decide(req, images=images)
        probs = {
            str(k): round(float(v), 4)
            for k, v in res["answers"]["q"]["probabilities"].items()
        }
        best_level = max(range(len(SUFFICIENCY_RUBRIC)), key=lambda i: probs.get(str(i), 0.0))
        expected = sum(i * probs.get(str(i), 0.0) for i in range(len(SUFFICIENCY_RUBRIC)))
        return best_level, probs, round(expected, 3), float(res["seconds"]), res["input"]

    def _generate_answer(
        self,
        query: str,
        used_pages: list[RetrievalCandidate],
        route: str,
        max_new_tokens: int,
    ) -> tuple[str, float, dict[str, Any]]:
        """Stage 3: Grounded interleaved visual generation over verified pages."""
        has_zh_query = any("\u4e00" <= ch <= "\u9fff" for ch in query)
        has_ascii_alpha = any("a" <= ch.lower() <= "z" for ch in query)
        page_is_zh = bool(used_pages) and any(
            c.file.startswith("zh_") or any("\u4e00" <= ch <= "\u9fff" for ch in (c.doc_name_zh or ""))
            for c in used_pages
        )
        is_zh = has_zh_query or (not has_ascii_alpha and page_is_zh)
        q_clean = query.strip()
        is_keyword_lookup = len(q_clean) <= 16 and not any(p in q_clean for p in ("?", "？", "多少", "什么", "哪", "怎么", "如何", "why", "what", "how", "which"))

        if is_zh:
            preamble = (
                "你是一个严谨的企业本地文档智能助手。请严格且仅依据下方提供的文档页面原图，用简洁、准确、条理清晰的中文直接回答用户问题。\n"
                "要求：\n"
                "1. 不要输出“好的/根据图片”等客套废话，直接给出核心结论和精确数字/条款；\n"
                "2. 每个关键数据或结论后必须标注页码，格式为 [Page N]；\n"
                "3. 严禁编造页面中不存在的数字或信息。"
            )
            user_ask = (
                f"用户检索关键词：「{q_clean}」——请直接完整说明该关键词/数值在图中对应的具体含义、核心指标与关联规则，并标注 [Page N]。"
                if is_keyword_lookup
                else f"用户问题：{q_clean}"
            )
            mode_hint = (
                "请综合对比所附各页信息并分别标注对应的 [Page N]。"
                if route == "cross_page_compare" and len(used_pages) > 1
                else "请仔细核对图中的表格数值、箭头走向和批注文字后作答。"
            )
        else:
            preamble = (
                "You are a precise on-device document assistant. Answer the user's question "
                "ONLY using facts, figures, tables, and diagrams visible on the attached page(s). "
                "Cite supporting page numbers in square brackets like [Page 2]. "
                "Keep the answer concise, factual, and never invent numbers."
            )
            user_ask = (
                f"Keyword lookup: '{q_clean}' — explain the exact role, figures, and context associated with this item on the page, citing [Page N]."
                if is_keyword_lookup
                else f"User question: {q_clean}"
            )
            mode_hint = (
                "Synthesize and compare the relevant facts across all attached pages."
                if route == "cross_page_compare" and len(used_pages) > 1
                else "Inspect all numbers, labels, and diagram connections carefully before answering."
            )

        content: list[dict[str, Any]] = [{"type": "text", "text": preamble}]
        for cand in used_pages:
            content.append({"type": "text", "text": f"\n[Page {cand.page}: {cand.title}]"})
            content.append({"type": "image", "path": Path(cand.path)})
        content.append({"type": "text", "text": f"\n{user_ask}\n{mode_hint}"})
        res = self.backend.generate(content, max_new_tokens=max_new_tokens)
        return res["text"].strip(), float(res["seconds"]), res["input"]

    def _scope_indices(self, source_scope: str) -> list[int] | None:
        if source_scope in {"builtin", "uploaded"}:
            return [i for i, p in enumerate(self.pages) if p.source == source_scope]
        if source_scope in {"confidential_cn", "product_cn"}:
            return [i for i, p in enumerate(self.pages) if p.deck in {"product_cn", "confidential_cn"}]
        if source_scope == "benchmark_en":
            return [i for i, p in enumerate(self.pages) if p.deck == "benchmark_en"]
        return None

    def _page_by_num(self, page_num: int) -> PageRecord:
        match = next((p for p in self.pages if p.page == page_num), None)
        if match is None:
            raise ValueError(f"Page {page_num} not found.")
        return match

    def ask(
        self,
        query: str,
        *,
        query_image: Path | None = None,
        top_k: int = 4,
        gate_threshold: float = 0.50,
        max_new_tokens: int = 240,
        source_scope: str = "all",
        allowed_pages: list[int] | None = None,
        force_generate: bool = False,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> QueryTrace:
        """Execute Hybrid Recall -> Adaptive J-Slot Rerank & Gate -> Grounded Generate."""
        total_start = time.monotonic()
        vision_metas: list[dict[str, Any]] = []
        allowed_indices = self._scope_indices(source_scope)
        if allowed_pages is not None:
            allowed_set = set(allowed_pages)
            base_indices = allowed_indices if allowed_indices is not None else list(range(len(self.pages)))
            allowed_indices = [i for i in base_indices if self.pages[i].page in allowed_set]

        # Stage 1: Wide hybrid coarse pool so fine-grained details can be rescued by J-slot
        pool_k = min(len(allowed_indices) if allowed_indices is not None else len(self.pages), max(top_k + 4, 8))
        coarse_pool, embed_sec, embed_meta = self._retrieve(
            query, query_image, top_k=pool_k, allowed_indices=allowed_indices
        )
        vision_metas.append(embed_meta)

        initial_k = min(max(1, top_k), len(coarse_pool))
        candidates = list(coarse_pool[:initial_k])
        if progress_cb is not None:
            progress_cb(
                {
                    "event": "recall",
                    "seconds": round(embed_sec, 3),
                    "pages": [c.page for c in candidates],
                    "top_sim": candidates[0].cosine_score if candidates else 0.0,
                }
            )

        # Stage 2a: J-slot (noul) cross-encoder verification on initial Top-K
        gate_sec, gate_metas = self._gate_batch(query, candidates, gate_threshold)
        vision_metas.extend(gate_metas)
        verified = self._apply_short_query_calibration(query, candidates, gate_threshold)

        # Adaptive cascade expansion: if initial Top-K found no verified evidence,
        # automatically inspect the next wave before concluding out-of-scope.
        expanded_used = False
        if not verified and not force_generate and len(coarse_pool) > initial_k:
            extra_batch = coarse_pool[initial_k : min(len(coarse_pool), initial_k + 4)]
            for c in extra_batch:
                c.expanded_recall = True
            extra_sec, extra_metas = self._gate_batch(query, extra_batch, gate_threshold)
            gate_sec += extra_sec
            vision_metas.extend(extra_metas)
            candidates.extend(extra_batch)
            expanded_used = True
            verified = self._apply_short_query_calibration(query, candidates, gate_threshold)

        # Rerank inspected candidates by J-slot verification confidence and track rank promotion
        candidates.sort(
            key=lambda c: (1 if c.gate_kept else 0, c.gate_prob or 0.0, c.cosine_score),
            reverse=True,
        )
        for new_pos, cand in enumerate(candidates, start=1):
            cand.rerank_rank = new_pos
            cand.rank_delta = cand.coarse_rank - new_pos

        verified = [c for c in candidates if c.gate_kept]

        # Stage 2b & 2c: Structured route (choice) + sufficiency rubric (score).
        # Short-circuit immediately when no candidate cleared the noul gate (unless force_generate),
        # avoiding two redundant vision-language forward passes on out-of-scope queries.
        if not verified and not force_generate:
            raw_route = "abstain"
            router_probs = {"single_page_qa": 0.0, "cross_page_compare": 0.0, "abstain": 1.0}
            route_sec = 0.0
            suff_level = 0
            suff_probs = {"0": 1.0, "1": 0.0, "2": 0.0, "3": 0.0}
            suff_expected = 0.0
            score_sec = 0.0
        else:
            audit_pages = verified[:3] if verified else candidates[:1]
            raw_route, router_probs, route_sec, route_meta = self._route_query(query, audit_pages)
            vision_metas.append(route_meta)

            # Multi-hop complementary evidence rescue: when J-slot (choice) signals a cross-page
            # comparison but only 1 page cleared the strict single-page noul threshold, include
            # the top complementary page if it holds partial evidence (>= 0.20).
            if (
                verified
                and len(verified) == 1
                and (raw_route == "cross_page_compare" or router_probs.get("cross_page_compare", 0.0) >= 0.45)
                and len(candidates) >= 2
                and (candidates[1].gate_prob or 0.0) >= 0.20
            ):
                candidates[1].gate_kept = True
                verified = [c for c in candidates if c.gate_kept]
                audit_pages = verified[:3]

            suff_level, suff_probs, suff_expected, score_sec, score_meta = self._score_sufficiency(
                query, audit_pages
            )
            vision_metas.append(score_meta)

        is_zh = any("\u4e00" <= ch <= "\u9fff" for ch in query)

        abstain_reason: str | None = None
        if force_generate:
            final_route = "cross_page_compare" if len(verified) >= 2 else "single_page_qa"
        elif not verified:
            final_route = "abstain"
            top_gate = max(candidates, key=lambda c: c.gate_prob or 0.0)
            abstain_reason = (
                f"已核对前 {len(candidates)} 页候选（含自动扩窗复核），最高相关性仅 Page {top_gate.page}（{top_gate.gate_prob:.2f}），低于门控阈值 {gate_threshold:.2f}。"
                if is_zh
                else (
                    f"All {len(candidates)} inspected candidate pages fell below the noul gate "
                    f"threshold ({gate_threshold:.2f}); highest was Page {top_gate.page} ({top_gate.gate_prob:.2f})."
                )
            )
        elif raw_route == "abstain":
            final_route = "abstain"
            abstain_reason = (
                f"WePM 路由头（choice）判定当前页不含所需信息（p={router_probs.get('abstain', 0.0):.2f}）。"
                if is_zh
                else f"WePM choice router selected 'abstain' (p={router_probs.get('abstain', 0.0):.2f})."
            )
        elif suff_level == 0 and suff_probs.get("0", 0.0) >= 0.50:
            final_route = "abstain"
            abstain_reason = (
                f"证据充分度（score）判定为 L0 无关（p={suff_probs.get('0', 0.0):.2f}）。"
                if is_zh
                else f"Evidence sufficiency rated retrieved pages as Unrelated (L0, p={suff_probs.get('0', 0.0):.2f})."
            )
        else:
            if raw_route == "cross_page_compare" and len(verified) >= 2:
                final_route = "cross_page_compare"
            elif len(verified) >= 2 and router_probs.get("cross_page_compare", 0.0) >= 0.35:
                final_route = "cross_page_compare"
            else:
                final_route = "single_page_qa"

        if progress_cb is not None:
            gen_preview = (
                []
                if final_route == "abstain"
                else [
                    c.page
                    for c in (
                        (verified if verified else candidates[:1])[:1]
                        if final_route == "single_page_qa"
                        else (verified if verified else candidates[:1])[:3]
                    )
                ]
            )
            progress_cb(
                {
                    "event": "decide",
                    "seconds": round(gate_sec + route_sec + score_sec, 3),
                    "kept_pages": [c.page for c in verified],
                    "inspected_count": len(candidates),
                    "expanded": expanded_used,
                    "top_page": candidates[0].page if candidates else None,
                    "top_gate": candidates[0].gate_prob if candidates else 0.0,
                    "final_route": final_route,
                    "sufficiency_level": suff_level,
                    "abstained": final_route == "abstain",
                    "generating_pages": gen_preview,
                }
            )

        if final_route == "abstain":
            abstained = True
            gen_sec = 0.0
            cited_pages: list[int] = []
            inspected = ", ".join(
                f"Page {c.page} (sim={c.cosine_score:.2f}, gate={c.gate_prob:.2f})"
                for c in candidates[:5]
            )
            if is_zh:
                answer = f"未找到依据（已拒答）— {abstain_reason}（已核对：{inspected}）"
            else:
                answer = f"Abstained — no verified evidence found in selected documents. {abstain_reason} Inspected: {inspected}."
        else:
            abstained = False
            pool = verified if verified else candidates[:1]
            used = pool[:1] if final_route == "single_page_qa" else pool[:3]
            cited_pages = [c.page for c in used]
            answer, gen_sec, gen_meta = self._generate_answer(
                query, used, final_route, max_new_tokens=max_new_tokens
            )
            vision_metas.append(gen_meta)

        total_sec = time.monotonic() - total_start
        return QueryTrace(
            query=query,
            query_image=str(query_image) if query_image else None,
            top_k=top_k,
            gate_threshold=gate_threshold,
            candidates=candidates,
            verified_pages=[c.page for c in verified],
            router_probs=router_probs,
            router_raw_choice=raw_route,
            final_route=final_route,
            abstained=abstained,
            abstain_reason=abstain_reason,
            sufficiency_probs=suff_probs,
            sufficiency_level=suff_level,
            sufficiency_label=SUFFICIENCY_RUBRIC[suff_level].split(" — ")[0],
            sufficiency_expected=suff_expected,
            answer=answer,
            cited_pages=cited_pages,
            timings={
                "embed_query_s": round(embed_sec, 3),
                "decide_gate_s": round(gate_sec, 3),
                "decide_route_s": round(route_sec, 3),
                "decide_score_s": round(score_sec, 3),
                "generate_s": round(gen_sec, 3),
                "total_s": round(total_sec, 3),
            },
            mgvb_stats=_sum_visual_tokens(vision_metas),
            expanded_recall_used=expanded_used,
        )

    def search_by_image(
        self,
        query_image: Path,
        *,
        hint_text: str = "",
        top_k: int = 4,
        source_scope: str = "all",
    ) -> dict[str, Any]:
        """Image-to-page visual similarity retrieval using multi-region WePM E-slot."""
        allowed = self._scope_indices(source_scope)
        candidates, sec, meta = self._retrieve(
            hint_text, query_image, top_k=top_k, allowed_indices=allowed
        )
        return {
            "matches": [asdict(c) for c in candidates],
            "seconds": round(sec, 3),
            "mgvb_stats": _sum_visual_tokens([meta]),
        }

    def analyze_page(
        self,
        page_num: int,
        *,
        mode: str = "summary",
        custom_prompt: str = "",
        lang: str = "zh",
        max_new_tokens: int = 440,
    ) -> dict[str, Any]:
        """Single-page table-to-Markdown, policy extraction, or executive summary."""
        record = self._page_by_num(page_num)
        prompts_zh = {
            "summary": "请直接用简洁清晰的中文要点总结这张文档/幻灯片的核心结论和关键数字（不写开场白）。",
            "ocr_table": "请完整提取这张页面中的表格、指标和关键字段，整理为干净的 Markdown 表格与结构化条目（忠实原文数字，不要编造）。",
            "compliance": "请直接分点提炼这张页面里的价格底线、审批规则、保修/报销限制或关键注意事项（不写开场白，忠实原文数字）。",
            "custom": custom_prompt.strip() or "请详细解读这张页面展示的核心内容。",
        }
        prompts_en = {
            "summary": "Summarize the key takeaways and exact figures shown on this page in concise bullet points.",
            "ocr_table": "Extract all tables, metrics, and key fields visible on this page into clean Markdown format without inventing numbers.",
            "compliance": "List all pricing rules, approval limits, warranty terms, or operational requirements visible on this page.",
            "custom": custom_prompt.strip() or "Explain the key content shown on this page.",
        }
        prompt = (prompts_zh if lang == "zh" else prompts_en).get(mode, prompts_zh["summary"])
        content = [
            {"type": "image", "path": Path(record.path)},
            {"type": "text", "text": prompt},
        ]
        res = self.backend.generate(content, max_new_tokens=max_new_tokens)
        return {
            "page": record.page,
            "title": record.title_zh if lang == "zh" else record.title,
            "mode": mode,
            "prompt": prompt,
            "text": res["text"].strip(),
            "seconds": round(float(res["seconds"]), 3),
            "mgvb_stats": _sum_visual_tokens([res["input"]]),
        }

    def compare_pages(
        self,
        page_a: int,
        page_b: int,
        *,
        focus: str = "",
        lang: str = "zh",
        max_new_tokens: int = 340,
    ) -> dict[str, Any]:
        """Interleaved multi-image visual comparison between two local pages."""
        rec_a = self._page_by_num(page_a)
        rec_b = self._page_by_num(page_b)
        if lang == "zh":
            instruction = (
                f"请逐项对比下面两张文档页面的内容差异、数值变动与关键规则变化，并用 [Page {rec_a.page}] 和 [Page {rec_b.page}] 标注来源。"
                + (f"重点关注：{focus.strip()}" if focus.strip() else "")
            )
        else:
            instruction = (
                f"Compare the two attached pages, highlighting exact numerical changes, policy differences, and relationships, citing [Page {rec_a.page}] and [Page {rec_b.page}]."
                + (f" Focus on: {focus.strip()}" if focus.strip() else "")
            )
        content = [
            {"type": "text", "text": f"[Page {rec_a.page}: {rec_a.title_zh or rec_a.title}]"},
            {"type": "image", "path": Path(rec_a.path)},
            {"type": "text", "text": f"\n[Page {rec_b.page}: {rec_b.title_zh or rec_b.title}]"},
            {"type": "image", "path": Path(rec_b.path)},
            {"type": "text", "text": f"\n{instruction}"},
        ]
        res = self.backend.generate(content, max_new_tokens=max_new_tokens)
        return {
            "pages": [rec_a.page, rec_b.page],
            "text": res["text"].strip(),
            "seconds": round(float(res["seconds"]), 3),
            "mgvb_stats": _sum_visual_tokens([res["input"]]),
        }
