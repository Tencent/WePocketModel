"""Self-contained interactive HTML report generator for AirGapDocRAG."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from PIL import Image


TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def _encode_thumb_data_url(image_path: str | Path, max_width: int = 960) -> str:
    path = Path(image_path)
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.width > max_width:
            ratio = max_width / float(rgb.width)
            rgb = rgb.resize((max_width, max(1, int(rgb.height * ratio))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=86, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def render_html_report(
    *,
    deck_title: str,
    runtime_info: dict[str, Any],
    index_stats: dict[str, Any],
    pages: list[dict[str, Any]],
    traces: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Render a standalone HTML inspection report with embedded slide previews."""
    page_images: dict[int, str] = {}
    for page in pages:
        page_images[int(page["page"])] = _encode_thumb_data_url(page["path"])

    display_runtime = dict(runtime_info)
    spec = str(display_runtime.get("model_spec", ""))
    if spec and Path(spec).is_dir():
        display_runtime["model_spec"] = Path(spec).name

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("report.html")
    html = template.render(
        deck_title=deck_title,
        runtime=display_runtime,
        index_stats=index_stats,
        pages=pages,
        traces=traces,
        page_images=page_images,
    )
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
