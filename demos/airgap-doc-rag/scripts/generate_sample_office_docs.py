#!/usr/bin/env python3
"""Generate clean, intuitive .pptx, .pdf, and cropped screenshot fixtures for upload & diff testing.

All sample files use everyday office topics (V2 promotional price update PPTX
for version diffing against Page 1, and a 2-page employee travel reimbursement
standard PDF) so testers can verify answers at a glance without domain jargon.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

from generate_sample_deck import ZH_HEIGHT, ZH_WIDTH, _load_font, render_html_slide


def _build_pptx(slides: list[Image.Image], out_path: Path) -> None:
    """Write a standards-compliant 16:9 OOXML .pptx normalized via LibreOffice when available."""
    cx, cy = 12192000, 6858000
    n = len(slides)

    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '  <Default Extension="xml" ContentType="application/xml"/>',
        '  <Default Extension="png" ContentType="image/png"/>',
        '  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
        '  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
        '  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
    ]
    for i in range(1, n + 1):
        content_types.append(
            f'  <Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        )
    content_types.append("</Types>")

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
        "</Relationships>"
    )
    sld_ids = "".join(f'<p:sldId id="{255 + i}" r:id="rId{i + 1}"/>' for i in range(1, n + 1))
    presentation_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        f"<p:sldIdLst>{sld_ids}</p:sldIdLst>"
        f'<p:sldSz cx="{cx}" cy="{cy}"/><p:notesSz cx="{cy}" cy="{cx}"/>'
        "</p:presentation>"
    )
    pres_rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
        '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>',
    ]
    for i in range(1, n + 1):
        pres_rels.append(
            f'  <Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
        )
    pres_rels.append("</Relationships>")

    slide_master_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        "</p:spTree></p:cSld>"
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
        "</p:sldMaster>"
    )
    slide_master_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        "</Relationships>"
    )
    slide_layout_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank">'
        '<p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        "</p:spTree></p:cSld></p:sldLayout>"
    )
    slide_layout_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>'
        "</Relationships>"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "\n".join(content_types))
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("ppt/presentation.xml", presentation_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", "\n".join(pres_rels))
        zf.writestr("ppt/slideMasters/slideMaster1.xml", slide_master_xml)
        zf.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", slide_master_rels)
        zf.writestr("ppt/slideLayouts/slideLayout1.xml", slide_layout_xml)
        zf.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", slide_layout_rels)

        for i, slide_img in enumerate(slides, start=1):
            buf = io.BytesIO()
            slide_img.convert("RGB").save(buf, format="PNG", optimize=True)
            zf.writestr(f"ppt/media/image{i}.png", buf.getvalue())
            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                "<p:cSld><p:spTree>"
                '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
                '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
                "<p:pic>"
                f'<p:nvPicPr><p:cNvPr id="2" name="Slide {i}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
                '<p:blipFill><a:blip r:embed="rId2"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
                f'<p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
                '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
                "</p:pic></p:spTree></p:cSld></p:sld>"
            )
            slide_rels = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
                f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/image{i}.png"/>'
                "</Relationships>"
            )
            zf.writestr(f"ppt/slides/slide{i}.xml", slide_xml)
            zf.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", slide_rels)

    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        with tempfile.TemporaryDirectory(prefix="wepm_pptx_norm_") as tmp:
            tmp_dir = Path(tmp)
            raw_copy = tmp_dir / "raw.pptx"
            shutil.copy2(out_path, raw_copy)
            prof_dir = tmp_dir / "_lo_profile"
            prof_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    soffice,
                    "--headless",
                    "--norestore",
                    f"-env:UserInstallation={prof_dir.resolve().as_uri()}",
                    "--convert-to",
                    "pptx",
                    "--outdir",
                    str(tmp_dir / "out"),
                    str(raw_copy),
                ],
                check=True,
                capture_output=True,
                timeout=60,
            )
            norm = tmp_dir / "out" / "raw.pptx"
            if norm.is_file():
                shutil.copy2(norm, out_path)


def _render_html_to_image(html: str, fallback_text: str) -> Image.Image:
    with tempfile.TemporaryDirectory(prefix="wepm_office_img_") as tmp:
        out = Path(tmp) / "page.png"
        if render_html_slide(html, out):
            with Image.open(out) as im:
                return im.convert("RGB").copy()
    img = Image.new("RGB", (ZH_WIDTH, ZH_HEIGHT), "#F8FAFC")
    ImageDraw.Draw(img).text((64, 64), fallback_text, fill="#0F172A", font=_load_font(30, True, True))
    return img


def _make_v2_promo_slides() -> list[Image.Image]:
    s1 = """
    <div class="slide" style="--accent:#B45309;">
      <div>
        <div class="kicker">星辰科技 · 双十一促销调价通知（V2 修订版）</div>
        <h1>星辰办公本 Pro 双十一限时调价与拼团门槛表（V2）</h1>
        <div class="subtitle">可与主库 Page 1 首发价格表直接做「双页版本对比」：专业版直降 300 元，底价门槛降至 30 台</div>
      </div>
      <div class="content">
        <div class="card" style="padding:12px 18px;">
          <table>
            <thead>
              <tr>
                <th style="width:22%;">版本型号</th>
                <th style="width:20%;">日常零售价</th>
                <th style="width:24%;">双十一促销价（V2）</th>
                <th style="width:34%;">活动期加赠福利</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>标准版</strong></td>
                <td>3,999 元</td>
                <td class="price">3,999 元（维持原价）</td>
                <td>赠送原厂羊毛毡内胆包</td>
              </tr>
              <tr style="background:#FEF3C7;">
                <td><strong>专业版</strong> <span class="pill" style="background:#BE123C; color:#FFFFFF;">降价</span></td>
                <td style="text-decoration:line-through; color:#64748B;">4,999 元</td>
                <td class="floor">4,699 元（直降 300 元）</td>
                <td><strong>赠蓝牙双模鼠标 + 快充头</strong></td>
              </tr>
              <tr>
                <td><strong>旗舰版</strong></td>
                <td>6,299 元</td>
                <td class="price">6,299 元（维持原价）</td>
                <td>赠磁吸手写笔 + <strong>1 年碎屏险</strong></td>
              </tr>
            </tbody>
          </table>
        </div>
        <div class="card" style="background:#E7F4EE; border-color:#86EFAC; font-size:20px; line-height:1.55;">
          <strong style="color:#14532D;">渠道拿货门槛临时调整（11月1日–11月15日）：</strong>
          活动期间单笔订单满 <strong>30 台</strong>（日常要求 50 台）即可按经销商底价结算。
        </div>
      </div>
      <div class="footer">
        <span>星辰办公本Pro_双十一调价通知_V2版.pptx · 测试样例 (Apache 2.0)</span>
        <strong>第 1 / 2 页</strong>
      </div>
    </div>
    """
    s2 = """
    <div class="slide" style="--accent:#B45309;">
      <div>
        <div class="kicker">星辰科技 · 双十一促销调价通知（V2 修订版）</div>
        <h1>大促期间仓库发货时效与客服值班安排</h1>
        <div class="subtitle">现货订单当日顺丰发出，客服在线时段延长至每日 24:00</div>
      </div>
      <div class="content" style="gap:20px;">
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:22px;">
          <div class="card">
            <div style="font-size:22px; font-weight:800; color:#1E6F50; margin-bottom:12px;">仓库发货时效承诺</div>
            <div style="font-size:20px; line-height:1.7;">
              • 每日 <strong>16:00 前</strong> 付款订单，当天顺丰发出<br/>
              • 全国支持「次日达」核心城市扩展至 <strong>45 个</strong><br/>
              • 超时未发货每单自动赔付 <strong>30 元</strong> 无门槛配件券
            </div>
          </div>
          <div class="card">
            <div style="font-size:22px; font-weight:800; color:#1D4ED8; margin-bottom:12px;">售后客服值班升级</div>
            <div style="font-size:20px; line-height:1.7;">
              • 在线客服时段延长为 <strong>每日 08:00 – 24:00</strong><br/>
              • 400 热线人工接通等待时间承诺 <strong>不超过 30 秒</strong><br/>
              • 企业大客户驻场值班经理：<strong>赵宇（渠道运营）</strong>
            </div>
          </div>
        </div>
      </div>
      <div class="footer">
        <span>星辰办公本Pro_双十一调价通知_V2版.pptx · 测试样例 (Apache 2.0)</span>
        <strong>第 2 / 2 页</strong>
      </div>
    </div>
    """
    return [
        _render_html_to_image(s1, "双十一调价 V2：专业版 4,699 元（直降 300 元），30 台起按底价结算"),
        _render_html_to_image(s2, "双十一发货：16:00 前当日顺丰发出，客服 08:00-24:00"),
    ]


def _make_travel_pdf_slides() -> list[Image.Image]:
    p1 = """
    <div class="slide" style="--accent:#1D4ED8;">
      <div>
        <div class="kicker">行政与财务制度 · 全员通用文档</div>
        <h1>员工国内出差住宿、交通与每日餐补报销标准（2026 版）</h1>
        <div class="subtitle">按出差目的地城市等级核定酒店住宿上限，明确高铁一等座触发条件与每日餐补金额</div>
      </div>
      <div class="content">
        <div class="card" style="padding:12px 18px;">
          <table>
            <thead>
              <tr>
                <th style="width:32%;">出差目的地等级</th>
                <th style="width:26%;">酒店住宿上限（每晚）</th>
                <th style="width:22%;">每日伙食餐补</th>
                <th style="width:20%;">市内交通补贴</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>一线城市（北 / 上 / 广 / 深）</strong></td>
                <td class="price" style="color:#1D4ED8;">650 元 / 晚</td>
                <td><strong>120 元 / 天</strong></td>
                <td>80 元 / 天</td>
              </tr>
              <tr style="background:#F8FAFC;">
                <td><strong>省会及新一线城市（杭/蓉/汉/宁等）</strong></td>
                <td class="price" style="color:#1E6F50;">450 元 / 晚</td>
                <td><strong>100 元 / 天</strong></td>
                <td>60 元 / 天</td>
              </tr>
              <tr>
                <td><strong>其他地级及县级城市</strong></td>
                <td class="price">320 元 / 晚</td>
                <td><strong>80 元 / 天</strong></td>
                <td>50 元 / 天</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div class="card" style="background:#EFF6FF; border-color:#93C5FD; font-size:20px; line-height:1.55;">
          <strong style="color:#1E3A8A;">城际交通席别规定：</strong>
          高铁默认报销 <strong>二等座</strong>，单程连续乘车满 <strong>6 小时及以上</strong> 可报销 <strong>一等座</strong>；飞机一律限报 <strong>经济舱</strong>。
        </div>
      </div>
      <div class="footer">
        <span>公司员工差旅住宿与报销标准_2026版.pdf · 测试样例 (Apache 2.0)</span>
        <strong>第 1 / 2 页</strong>
      </div>
    </div>
    """
    p2 = """
    <div class="slide" style="--accent:#1D4ED8;">
      <div>
        <div class="kicker">行政与财务制度 · 全员通用文档</div>
        <h1>差旅报销提交时限、审批额度与发票合规要求</h1>
        <div class="subtitle">返程后 15 天内线上提交；超 5,000 元需分管副总裁加签，个人抬头发票一律退回</div>
      </div>
      <div class="content" style="gap:18px;">
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:22px;">
          <div class="card">
            <div style="font-size:22px; font-weight:800; color:#1E6F50; margin-bottom:12px;">提交时限与打款周期</div>
            <div style="font-size:20px; line-height:1.7;">
              • 出差返程后 <strong>15 个自然日内</strong> 在财务系统提交<br/>
              • 审批通过后，财务每周五统一打款至工资卡<br/>
              • 单笔报销总额 <strong>5,000 元以内</strong> 由部门主管直接审批<br/>
              • 单笔超过 <strong>5,000 元</strong> 须由 <strong>分管副总裁</strong> 加签
            </div>
          </div>
          <div class="card" style="background:#FFE4E6; border-color:#FDA4AF;">
            <div style="font-size:22px; font-weight:800; color:#BE123C; margin-bottom:12px;">不予报销红线（财务退单）</div>
            <div style="font-size:20px; line-height:1.7;">
              • 未填写公司统一社会信用代码的个人抬头发票<br/>
              • 酒店房间内付费零食、洗衣费及旅游景点门票<br/>
              • 无出差申请单记录的临时跨城交通票据
            </div>
          </div>
        </div>
      </div>
      <div class="footer">
        <span>公司员工差旅住宿与报销标准_2026版.pdf · 测试样例 (Apache 2.0)</span>
        <strong>第 2 / 2 页</strong>
      </div>
    </div>
    """
    return [
        _render_html_to_image(p1, "差旅住宿标准：一线 650 元/晚，省会 450 元/晚，高铁满 6 小时报一等座"),
        _render_html_to_image(p2, "报销时限：返程 15 天内提交，超 5,000 元需分管副总裁加签"),
    ]


def generate_office_samples(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.iterdir():
        if old.is_file():
            old.unlink()

    pptx_slides = _make_v2_promo_slides()
    pptx_path = out_dir / "sample_pricing_v2_promo.pptx"
    _build_pptx(pptx_slides, pptx_path)

    pdf_slides = _make_travel_pdf_slides()
    pdf_path = out_dir / "sample_travel_reimbursement.pdf"
    pdf_slides[0].save(
        pdf_path,
        format="PDF",
        resolution=150.0,
        save_all=True,
        append_images=pdf_slides[1:],
    )

    sample_docs_dir = out_dir.parent / "sample_docs"
    crop_topo_path = out_dir / "crop_network_topology.png"
    p2_src = sample_docs_dir / "zh_02_network_topology.png"
    if p2_src.is_file():
        with Image.open(p2_src) as im:
            w, h = im.size
            im.crop((int(w * 0.30), int(h * 0.22), int(w * 0.96), int(h * 0.76))).save(
                crop_topo_path, format="PNG", optimize=True
            )

    crop_price_path = out_dir / "crop_product_pricing.png"
    p1_src = sample_docs_dir / "zh_01_product_pricing.png"
    if p1_src.is_file():
        with Image.open(p1_src) as im:
            w, h = im.size
            im.crop((int(w * 0.04), int(h * 0.24), int(w * 0.96), int(h * 0.66))).save(
                crop_price_path, format="PNG", optimize=True
            )

    manifest = {
        "files": [
            {
                "file": "sample_pricing_v2_promo.pptx",
                "format": "PPTX",
                "pages": 2,
                "can_import": True,
                "download_name_zh": "星辰办公本Pro_双十一调价通知_V2版.pptx",
                "download_name_en": "StarBook_Pro_Double11_Pricing_V2.pptx",
                "title_zh": "双十一促销调价单 V2（2页 PPTX · 可与第1页对比价格变化）",
                "title_en": "Double-11 Promo Pricing V2 (2-slide PPTX · diff against Page 1)",
                "desc_zh": "专业版直降 300 元至 4,699 元、底价门槛降至 30 台，适合测试导入拆页与双页对比。",
                "desc_en": "Pro edition cut to 4,699 CNY and floor threshold lowered to 30 units.",
            },
            {
                "file": "sample_travel_reimbursement.pdf",
                "format": "PDF",
                "pages": 2,
                "can_import": True,
                "download_name_zh": "公司员工差旅住宿与报销标准_2026版.pdf",
                "download_name_en": "Employee_Travel_Reimbursement_Policy_2026.pdf",
                "title_zh": "员工差旅住宿与报销标准（2页 PDF · 一线 650/晚 · 餐补 120/天）",
                "title_en": "Employee Travel & Hotel Reimbursement Policy (2-page PDF)",
                "desc_zh": "含北上广深 650 元/晚住宿上限、高铁一等座条件及 15 天报销时限，导入后可随手提问。",
                "desc_en": "Hotel caps by city tier, rail seating rules, and 15-day submission deadline.",
            },
            {
                "file": "crop_network_topology.png",
                "format": "PNG",
                "pages": 1,
                "can_import": False,
                "download_name_zh": "局部截图_内网主备服务器拓扑片段.png",
                "download_name_en": "Cropped_Screenshot_Intranet_Topology.png",
                "title_zh": "局部截图：内网拓扑图右半区片段（用于 Tab 2 反查原件第 2 页）",
                "title_en": "Cropped fragment: Intranet topology core (for Tab 2 provenance lookup)",
                "desc_zh": "裁掉标题与页码的局部架构截图，拖入第 2 个标签页可测试 0.15s 反查原件页码。",
                "desc_en": "Cropped diagram fragment without headers for reverse-screenshot lookup.",
            },
            {
                "file": "crop_product_pricing.png",
                "format": "PNG",
                "pages": 1,
                "can_import": False,
                "download_name_zh": "局部截图_办公本三档价格表片段.png",
                "download_name_en": "Cropped_Screenshot_Product_Pricing_Table.png",
                "title_zh": "局部截图：三档配置与价格表片段（用于 Tab 2 反查原件第 1 页）",
                "title_en": "Cropped fragment: Product pricing table (for Tab 2 provenance lookup)",
                "desc_zh": "仅截取中间价格表格区域，测试局部表格截图反查所属 PPT 文件与页码。",
                "desc_en": "Cropped table body for testing screenshot-to-deck provenance.",
            },
        ]
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    total_kb = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file()) / 1024.0
    print(f"Generated {len(manifest['files'])} office/crop fixtures in {out_dir} ({total_kb:.1f} KiB total)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    generate_office_samples(root / "sample_office_docs")
