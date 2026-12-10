"""Portable, dependency-free UI regression reports.

The HTML export embeds raster screenshots and never references external resources.
All model/user text is escaped. With ``asset_root`` set, screenshot reads are
restricted to that directory after resolving symlinks.
"""
from __future__ import annotations

import base64
import html
import json
import math
from pathlib import Path
from typing import Any

_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp"}
_MAX_IMAGE_BYTES = 16 * 1024 * 1024


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _escape(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _md(value: Any) -> str:
    # A model response is text, including when viewed by an HTML-capable renderer.
    return html.escape(str(value if value is not None else ""), quote=False).replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def _image_data(value: Any, asset_root: str | Path | None) -> str:
    if not isinstance(value, (str, Path)) or not str(value):
        return ""
    try:
        path = Path(value).expanduser()
        root = Path(asset_root).expanduser().resolve() if asset_root is not None else None
        if not path.is_absolute():
            path = (root or Path.cwd()) / path
        path = path.resolve(strict=True)
        if root is not None and not path.is_relative_to(root):
            return ""
        mime = _IMAGE_TYPES.get(path.suffix.lower())
        if not mime or not path.is_file() or path.stat().st_size > _MAX_IMAGE_BYTES:
            return ""
        data = path.read_bytes()
        return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    except (OSError, ValueError, RuntimeError):
        return ""


def _pairs(batch: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for p in batch.get("pairs", []) if isinstance(p, dict)]


def _unmatched_name(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("title") or item.get("name") or item.get("file") or item.get("id") or "Unmatched screenshot")
    return Path(str(item)).name


def markdown_report(batch: dict[str, Any]) -> str:
    """Return an escaped, path-free Markdown summary of a completed batch."""
    summary, runtime = batch.get("summary", {}), batch.get("runtime", {})
    lines = ["# UI regression triage / 界面回归分诊", "", "> Recorded comparison results · 本地对比运行记录", "",
             f"- Pairs / 用例: {int(_number(summary.get('total', len(_pairs(batch)))))}",
             f"- Regressions / 回归: {int(_number(summary.get('regressions')))}",
             f"- Early exits / 提前退出: {int(_number(summary.get('early_exits')))}",
             f"- Generated / 已生成报告: {int(_number(summary.get('generated')))}",
             f"- Wall time / 总耗时: {_number(summary.get('wall_s')):.2f}s",
             f"- Runtime / 运行环境: {_md(runtime.get('backend', 'unknown'))} · {_md(runtime.get('device', 'unknown'))} · {_md(runtime.get('precision', 'unknown'))}",
             f"- Gate threshold / 门控阈值: {_number(batch.get('gate_threshold', .5)):.2f}", "",
             "| Case / 用例 | Category / 分类 | Severity / 级别 | Release / 发布 | NOUL | Pixel drift / 像素变化 |",
             "| --- | --- | --- | --- | ---: | ---: |"]
    for pair in _pairs(batch):
        lines.append(f"| {_md(pair.get('title', pair.get('id', '')))} | {_md(pair.get('category', ''))} | {_md(pair.get('severity', ''))} | {_md(pair.get('release', ''))} | {_number(pair.get('noul')):.3f} | {_number(pair.get('pixel_diff')):.1%} |")
    for pair in _pairs(batch):
        lines += ["", f"## {_md(pair.get('title', pair.get('id', '')))}", "",
                  f"{_md(pair.get('category', ''))} · {_md(pair.get('severity', ''))} · {_md(pair.get('release', ''))}", ""]
        report = pair.get("report") or {}
        lines.append(_md(report.get("text")) if report.get("text") else ("Early exit: generation skipped by gate. / 门控提前退出，未生成报告。" if pair.get("early_exit") else "Report not generated. / 尚未生成报告。"))
        lines += ["", "Regions / 区域: " + "; ".join(f"{_md(r.get('name', ''))} {_number(r.get('drift')):.1%}" for r in pair.get("regions", []) if isinstance(r, dict))]
        lines += ["", "Timings / 阶段耗时: " + "; ".join(f"{_md(k)} {_number(v):.3f}s" for k, v in (pair.get("timings") or {}).items())]
    for key, title in (("unmatched_baseline", "Unmatched baseline / 基线未匹配"), ("unmatched_candidate", "Unmatched candidate / 候选未匹配")):
        lines += ["", f"## {title}", ""]
        lines += [f"- {_md(_unmatched_name(item))}" for item in batch.get(key, [])] or ["None / 无"]
    return "\n".join(lines) + "\n"


def issue_draft(batch: dict[str, Any]) -> str:
    """Return a local issue draft; this function never publishes anything."""
    flagged = [p for p in _pairs(batch) if not p.get("early_exit")]
    lines = ["# UI regression review / 界面回归审查", "", "## Release review / 发布审查", "",
             f"Review {len(flagged)} flagged screenshot pair(s). / 请审查 {len(flagged)} 个待复核用例。", "",
             "## Findings / 发现", ""]
    for pair in flagged:
        lines += [f"### {_md(pair.get('severity', ''))} · {_md(pair.get('title', pair.get('id', '')))}", "",
                  f"- Category / 分类: {_md(pair.get('category', ''))}",
                  f"- Release / 发布: {_md(pair.get('release', ''))}",
                  f"- NOUL: {_number(pair.get('noul')):.3f}; pixel drift / 像素变化: {_number(pair.get('pixel_diff')):.1%}", "",
                  _md((pair.get("report") or {}).get("text", "Report pending / 报告待生成")), ""]
    if not flagged:
        lines += ["No flagged matched pairs in this run. / 本次运行没有标记为回归的匹配用例。", ""]
    lines += ["## Reproduction / 复现", "", "1. Compare the baseline and candidate screenshots in the attached offline report. / 对照离线报告中的基线与候选截图。",
              "2. Inspect the highlighted region and verify the finding manually. / 检查变化区域并人工核实结果。",
              "3. Resolve or accept the visual change before releasing. / 发布前修复或确认接受变化。", "",
              "- [ ] Human review completed / 人工复核完成", "- [ ] Release decision recorded / 发布决策已记录", ""]
    return "\n".join(lines)


def write_html(batch: dict[str, Any], path: str | Path, asset_root: str | Path | None = None) -> Path:
    """Write a single-file, offline report with escaped text and embedded images."""
    summary = batch.get("summary", {})
    cards = []
    for pair in _pairs(batch):
        figures = []
        for key, label in (("baseline", "Baseline / 基线"), ("candidate", "Candidate / 候选")):
            data = _image_data(pair.get(key), asset_root)
            content = f'<img src="{data}" alt="{_escape(label)}">' if data else '<div class="missing">Screenshot unavailable / 截图不可用</div>'
            figures.append(f'<figure><figcaption>{_escape(label)}</figcaption>{content}</figure>')
        bars = []
        for title, key in (("Choice probabilities / 分类概率", "choice_probs"), ("Score probabilities / 级别概率", "score_probs")):
            rows = []
            for name, probability in (pair.get(key) or {}).items():
                p = min(1., max(0., _number(probability)))
                rows.append(f'<div class="prob"><span>{_escape(name)}</span><meter min="0" max="1" value="{p}"></meter><b>{p:.1%}</b></div>')
            bars.append(f'<div><h3>{title}</h3>{"".join(rows) or "—"}</div>')
        region_rows = ''.join(f'<tr><td>{_escape(r.get("name", ""))}</td><td>{_number(r.get("drift")):.1%}</td><td>{_escape(r.get("box", []))}</td></tr>' for r in pair.get("regions", []) if isinstance(r, dict))
        report = pair.get("report") or {}
        text = report.get("text") or ("Early exit · generation skipped / 门控提前退出，跳过生成" if pair.get("early_exit") else "Report not generated / 尚未生成报告")
        trace = json.dumps({"match": pair.get("match", {}), "timings": pair.get("timings", {}), "decision_trace": pair.get("decision_trace", {}), "finish_reason": report.get("finish_reason")}, ensure_ascii=False, indent=2, default=str)
        cards.append(f'''<article><div class="case-title"><h2>{_escape(pair.get('title', pair.get('id', '')))}</h2><span class="badge">{_escape(pair.get('severity', ''))} · {_escape(pair.get('release', ''))}</span></div>
<p class="muted">{_escape(pair.get('category', ''))} · NOUL {_number(pair.get('noul')):.3f} · Pixel drift / 像素变化 {_number(pair.get('pixel_diff')):.1%}</p>
<div class="screens">{''.join(figures)}</div><div class="probabilities">{''.join(bars)}</div>
<h3>Region drift / 区域变化</h3><table><thead><tr><th>Region / 区域</th><th>Drift / 变化</th><th>Normalized box / 归一化位置</th></tr></thead><tbody>{region_rows}</tbody></table>
<h3>Root-cause report / 根因报告</h3><pre class="report">{_escape(text)}</pre><details><summary>Decision trace & timings / 决策轨迹与耗时</summary><pre>{_escape(trace)}</pre></details></article>''')
    unmatched = []
    for key, label in (("unmatched_baseline", "Unmatched baseline / 基线未匹配"), ("unmatched_candidate", "Unmatched candidate / 候选未匹配")):
        items = ''.join(f'<li>{_escape(_unmatched_name(item))}</li>' for item in batch.get(key, [])) or '<li>None / 无</li>'
        unmatched.append(f'<section><h2>{label}</h2><ul>{items}</ul></section>')
    runtime = batch.get("runtime", {})
    runtime_text = " · ".join(str(runtime.get(k, '—')) for k in ("backend", "device", "precision"))
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'"><title>UI regression triage · 界面回归分诊</title><style>
:root{{font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif;color:#183331;background:#f0f4f1;line-height:1.6}}*{{box-sizing:border-box}}body{{max-width:1260px;margin:auto;padding:48px 30px}}header{{margin-bottom:28px}}.eyebrow{{color:#58716c;text-transform:uppercase;letter-spacing:.16em;font-size:12px}}h1{{font-size:36px;letter-spacing:-.04em;margin:8px 0}}h2{{font-size:21px;margin:0}}h3{{font-size:14px}}.muted{{color:#668079;font-size:13px}}.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:24px 0}}.kpi,article,section{{background:white;border:1px solid #dbe5df;border-radius:16px;padding:24px}}.kpi b{{display:block;font-size:30px}}.kpi span{{font-size:12px;color:#668079}}article{{margin:20px 0;break-inside:avoid}}.case-title{{display:flex;justify-content:space-between;gap:15px;align-items:center}}.badge{{background:#f5e8e3;color:#a7492d;padding:5px 12px;border-radius:30px;font-size:12px;white-space:nowrap}}.screens,.probabilities{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}figure{{margin:10px 0;background:#eff3f1;border:1px solid #dbe5df;border-radius:10px;overflow:hidden}}figcaption{{font-size:12px;padding:9px 14px;border-bottom:1px solid #dbe5df}}img{{width:100%;display:block}}.missing{{padding:70px 15px;color:#668079;text-align:center}}.prob{{display:grid;grid-template-columns:130px 1fr 52px;gap:10px;align-items:center;font-size:12px}}meter{{width:100%;accent-color:#228774}}.prob b{{text-align:right}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.7 ui-monospace,monospace;background:#f2f6f3;border-radius:10px;padding:18px}}pre.report{{font-family:inherit;font-size:14px}}table{{width:100%;border-collapse:collapse;font-size:12px}}th,td{{text-align:left;padding:9px;border-bottom:1px solid #e7ede9}}details{{font-size:12px;color:#58716c}}section{{margin-top:16px}}footer{{font-size:12px;color:#668079;padding:20px 0}}@media(max-width:700px){{body{{padding:20px 12px}}.screens,.probabilities{{grid-template-columns:1fr}}.kpis{{grid-template-columns:1fr 1fr}}.case-title{{display:block}}h1{{font-size:28px}}}}@media print{{body{{background:white;padding:0}}article{{break-inside:auto}}details{{display:block}}}}
</style></head><body><header><div class="eyebrow">WePocketModel · Local visual intelligence</div><h1>UI regression triage <span class="muted">界面回归分诊</span></h1><p class="muted">Recorded model results · 单文件离线报告 · {_escape(runtime_text)}</p></header>
<div class="kpis"><div class="kpi"><b>{int(_number(summary.get('total', len(_pairs(batch)))))}</b><span>Compared pairs / 对比用例</span></div><div class="kpi"><b>{int(_number(summary.get('regressions')))}</b><span>Regressions / 回归</span></div><div class="kpi"><b>{int(_number(summary.get('early_exits')))}</b><span>Early exits / 提前退出</span></div><div class="kpi"><b>{_number(summary.get('wall_s')):.2f}s</b><span>Wall time / 总耗时</span></div></div>
{''.join(cards)}{''.join(unmatched)}<footer>Generated from recorded comparison results. Review findings before making a release decision. / 报告基于已记录的对比结果，发布决策前请人工复核。</footer></body></html>'''
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")
    return destination
