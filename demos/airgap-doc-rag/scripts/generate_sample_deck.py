#!/usr/bin/env python3
"""Generate an original, high-readability 11-page fixture deck for AirGapDocRAG.

Pages 1-5 (Chinese product, intranet topology, regional chart, stamped warranty
contract, and launch schedule) are rendered from clean HTML/SVG templates via
headless Chrome/Chromium when available (with automatic Pillow fallback), while
Pages 6-11 provide an English multi-chart benchmark suite. All assets are 100%
synthetic and Apache 2.0 compatible.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1280, 720
ZH_WIDTH, ZH_HEIGHT = 1440, 810

BG = "#F8FAFC"
SURFACE = "#FFFFFF"
BORDER = "#CBD5E1"
INK = "#0F172A"
MUTED = "#475569"
PRIMARY = "#1E6F50"
PRIMARY_SOFT = "#E7F4EE"
SECONDARY = "#1D4ED8"
SECONDARY_SOFT = "#EFF6FF"
AMBER = "#B45309"
AMBER_SOFT = "#FEF3C7"
CRIMSON = "#BE123C"
CRIMSON_SOFT = "#FFE4E6"


def _find_chrome() -> str | None:
    for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
        found = shutil.which(name)
        if found:
            return found
    return None


def render_html_slide(html_body: str, out_path: Path, width: int = ZH_WIDTH, height: int = ZH_HEIGHT) -> bool:
    """Render a self-contained 16:9 HTML/SVG slide to PNG using headless Chrome."""
    chrome = _find_chrome()
    if not chrome:
        return False
    full_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {width}px;
    height: {height}px;
    overflow: hidden;
    background: #F8FAFC;
    color: #0F172A;
    font-family: "Noto Sans CJK SC", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .slide {{
    width: {width}px;
    height: {height}px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 36px 56px 28px 56px;
    position: relative;
    border-top: 8px solid var(--accent, #1E6F50);
  }}
  .kicker {{
    font-size: 16px;
    font-weight: 700;
    color: var(--accent, #1E6F50);
    letter-spacing: 0.03em;
    margin-bottom: 8px;
  }}
  h1 {{
    font-size: 36px;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.2;
    margin-bottom: 8px;
  }}
  .subtitle {{
    font-size: 19px;
    color: #475569;
    padding-bottom: 16px;
    border-bottom: 2px solid #E2E8F0;
  }}
  .content {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 20px;
    padding: 18px 0;
  }}
  .card {{
    background: #FFFFFF;
    border: 1.5px solid #CBD5E1;
    border-radius: 16px;
    padding: 22px 28px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 21px;
  }}
  th {{
    text-align: left;
    padding: 16px 20px;
    background: #F1F5F9;
    color: #1E293B;
    font-weight: 700;
    font-size: 19px;
    border-bottom: 2px solid #CBD5E1;
  }}
  td {{
    padding: 18px 20px;
    border-bottom: 1px solid #E2E8F0;
    color: #0F172A;
    vertical-align: middle;
  }}
  tr:last-child td {{ border-bottom: none; }}
  .price {{ font-size: 25px; font-weight: 800; color: #0F172A; }}
  .floor {{ font-size: 25px; font-weight: 800; color: #BE123C; }}
  .pill {{
    display: inline-block;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 16px;
    font-weight: 700;
  }}
  .footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-top: 12px;
    border-top: 1px solid #CBD5E1;
    font-size: 15px;
    color: #64748B;
  }}
  .footer strong {{ color: #0F172A; font-weight: 700; }}
</style>
</head>
<body>
{html_body}
</body>
</html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wepm_slide_html_") as tmp:
        html_file = Path(tmp) / "slide.html"
        raw_png = Path(tmp) / "shot.png"
        html_file.write_text(full_html, encoding="utf-8")
        subprocess.run(
            [
                chrome,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                f"--window-size={width},{height}",
                f"--screenshot={raw_png}",
                html_file.resolve().as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
        with Image.open(raw_png) as im:
            im.convert("RGB").crop((0, 0, width, height)).save(out_path, format="PNG", optimize=True)
    return True


def _load_font(size: int, bold: bool = False, cjk: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if cjk:
        cands = [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    else:
        cands = (
            [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            ]
            if bold
            else [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            ]
        )
    for path in cands:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT_KICKER = _load_font(18, bold=True)
FONT_TITLE = _load_font(36, bold=True)
FONT_SUBTITLE = _load_font(20, bold=False)
FONT_H2 = _load_font(22, bold=True)
FONT_BODY = _load_font(19, bold=False)
FONT_BODY_BOLD = _load_font(19, bold=True)
FONT_SMALL = _load_font(16, bold=False)
FONT_KPI = _load_font(44, bold=True)


# ---------------------------------------------------------------------------
# Pages 1-5: Ultra-Readable Chinese Product, Topology, Chart & Policy Slides
# ---------------------------------------------------------------------------
def _draw_zh_page_1(out_path: Path) -> None:
    html = """
    <div class="slide" style="--accent:#1E6F50;">
      <div>
        <div class="kicker">星辰科技 · 产品与渠道手册</div>
        <h1>星辰办公本 Pro 型号配置与经销商拿货底价表</h1>
        <div class="subtitle">涵盖标准版、专业版、旗舰版三档硬件规格、官方零售价及渠道批量底价审批规则</div>
      </div>
      <div class="content">
        <div class="card" style="padding:12px 18px;">
          <table>
            <thead>
              <tr>
                <th style="width:24%;">版本型号</th>
                <th style="width:23%;">内存与存储</th>
                <th style="width:19%;">官方零售价</th>
                <th style="width:20%;">经销商拿货底价</th>
                <th style="width:14%;">随附配件</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>标准版</strong></td>
                <td>16GB + 512GB</td>
                <td class="price">3,999 元</td>
                <td class="floor">3,400 元</td>
                <td>65W 快充头</td>
              </tr>
              <tr style="background:#F8FAFC;">
                <td><strong>专业版</strong></td>
                <td>32GB + 1TB</td>
                <td class="price">4,999 元</td>
                <td class="floor">4,200 元</td>
                <td>快充 + 指纹键</td>
              </tr>
              <tr>
                <td><strong>旗舰版</strong> <span class="pill" style="background:#E7F4EE; color:#1E6F50;">主推</span></td>
                <td>64GB + 2TB</td>
                <td class="price">6,299 元</td>
                <td class="floor">5,300 元</td>
                <td><strong>赠磁吸手写笔</strong></td>
              </tr>
            </tbody>
          </table>
        </div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:20px;">
          <div class="card" style="background:#EFF6FF; border-color:#93C5FD;">
            <div style="font-size:20px; font-weight:800; color:#1D4ED8; margin-bottom:8px;">批量拿货标准</div>
            <div style="font-size:20px; line-height:1.5;">单笔订单满 <strong>50 台</strong>，直接按「经销商拿货底价」结算并包邮到仓。</div>
          </div>
          <div class="card" style="background:#FFE4E6; border-color:#FDA4AF;">
            <div style="font-size:20px; font-weight:800; color:#BE123C; margin-bottom:8px;">特批降价权限（红线）</div>
            <div style="font-size:20px; line-height:1.5;">任何低于拿货底价的报价，必须经 <strong>销售总监 + 财务总监</strong> 双人签字批准。</div>
          </div>
        </div>
      </div>
      <div class="footer">
        <span>星辰办公本Pro_产品定价与部署手册.pptx · 测试样例 (Apache 2.0)</span>
        <strong>第 1 / 3 页</strong>
      </div>
    </div>
    """
    if render_html_slide(html, out_path):
        return
    img = Image.new("RGB", (ZH_WIDTH, ZH_HEIGHT), BG)
    d = ImageDraw.Draw(img)
    d.text((64, 64), "星辰办公本 Pro 型号配置与经销商拿货底价表 (3999 / 4999 / 6299)", fill=INK, font=_load_font(32, True, True))
    img.save(out_path)


def _draw_zh_page_2(out_path: Path) -> None:
    html = """
    <div class="slide" style="--accent:#1D4ED8;">
      <div>
        <div class="kicker">星辰科技 · 企业私有化部署架构</div>
        <h1>企业内网 AI 文档助手网络拓扑与备用接管图</h1>
        <div class="subtitle">机房服务器与外部互联网物理断开；员工电脑经登录网关访问主服务器，断电 3 分钟内切备用机</div>
      </div>
      <div class="content" style="gap:16px;">
        <div class="card" style="padding:18px 24px; background:#FFFFFF;">
          <svg width="1272" height="370" viewBox="0 0 1272 370" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <marker id="arrowGreen" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#1E6F50"/>
              </marker>
              <marker id="arrowBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#1D4ED8"/>
              </marker>
            </defs>

            <!-- Top-left: External Internet (Blocked) -->
            <rect x="16" y="18" width="290" height="132" rx="16" fill="#FFE4E6" stroke="#BE123C" stroke-width="2.5"/>
            <text x="40" y="60" font-size="23" font-weight="800" fill="#BE123C">外部互联网 / 公有云</text>
            <text x="40" y="96" font-size="18" font-weight="700" fill="#881337">状态：网线物理拔除（严禁外联）</text>
            <text x="40" y="126" font-size="17" fill="#9F1239">内部文档与提问记录绝不出网</text>

            <!-- Red Blocked Line + X -->
            <line x1="306" y1="84" x2="454" y2="84" stroke="#BE123C" stroke-width="4" stroke-dasharray="10,7"/>
            <circle cx="380" cy="84" r="22" fill="#BE123C"/>
            <text x="380" y="92" text-anchor="middle" font-size="24" font-weight="800" fill="#FFFFFF">X</text>
            <text x="380" y="128" text-anchor="middle" font-size="16" font-weight="700" fill="#BE123C">物理阻断</text>

            <!-- Bottom-left: Staff Laptop -->
            <rect x="16" y="204" width="290" height="146" rx="16" fill="#EFF6FF" stroke="#1D4ED8" stroke-width="2.5"/>
            <text x="40" y="246" font-size="23" font-weight="800" fill="#1E3A8A">员工办公电脑 / 办公本</text>
            <text x="40" y="282" font-size="19" font-weight="700" fill="#1D4ED8">办公网段：192.168.10.x</text>
            <text x="40" y="316" font-size="17" fill="#334155">浏览器直接打开内网问答网页</text>

            <!-- Arrow: Staff -> Login Gateway -->
            <line x1="306" y1="276" x2="446" y2="230" stroke="#1E6F50" stroke-width="4" marker-end="url(#arrowGreen)"/>
            <rect x="330" y="216" width="96" height="30" rx="8" fill="#E7F4EE"/>
            <text x="378" y="237" text-anchor="middle" font-size="16" font-weight="700" fill="#1E6F50">443 端口</text>

            <!-- Center: Intranet Login Gateway -->
            <rect x="450" y="106" width="276" height="196" rx="16" fill="#FEF3C7" stroke="#B45309" stroke-width="2.5"/>
            <text x="474" y="150" font-size="23" font-weight="800" fill="#92400E">内网登录网关</text>
            <text x="474" y="186" font-size="19" font-weight="700" fill="#0F172A">网关 IP：10.10.0.1</text>
            <text x="474" y="222" font-size="18" fill="#334155">• 企业工号扫码登录</text>
            <text x="474" y="254" font-size="18" fill="#334155">• 仅放行 HTTPS 443 端口</text>
            <text x="474" y="284" font-size="18" fill="#334155">• 自动记录查询日志</text>

            <!-- Arrow: Gateway -> Primary AI Server -->
            <line x1="726" y1="168" x2="848" y2="112" stroke="#1E6F50" stroke-width="4" marker-end="url(#arrowGreen)"/>
            <rect x="740" y="104" width="96" height="30" rx="8" fill="#E7F4EE"/>
            <text x="788" y="125" text-anchor="middle" font-size="16" font-weight="700" fill="#1E6F50">白名单放行</text>

            <!-- Top-right: Primary AI Server -->
            <rect x="858" y="18" width="400" height="148" rx="16" fill="#E7F4EE" stroke="#1E6F50" stroke-width="3"/>
            <text x="884" y="60" font-size="24" font-weight="800" fill="#14532D">机房 AI 主服务器（主力运行）</text>
            <text x="884" y="96" font-size="20" font-weight="800" fill="#1E6F50">服务器 IP：10.88.10.10</text>
            <text x="884" y="130" font-size="18" fill="#1E293B">配置：双卡 GPU · 模型与文档本地常驻</text>

            <!-- Vertical Arrow: Primary -> Backup Server -->
            <line x1="1058" y1="166" x2="1058" y2="210" stroke="#1D4ED8" stroke-width="4" marker-end="url(#arrowBlue)"/>
            <rect x="1076" y="173" width="168" height="30" rx="8" fill="#EFF6FF"/>
            <text x="1160" y="194" text-anchor="middle" font-size="16" font-weight="700" fill="#1D4ED8">每晚 02:00 自动备份</text>

            <!-- Bottom-right: Backup Server -->
            <rect x="858" y="218" width="400" height="136" rx="16" fill="#F1F5F9" stroke="#1D4ED8" stroke-width="2.5"/>
            <text x="884" y="258" font-size="23" font-weight="800" fill="#1E3A8A">机房备用服务器（热备接管）</text>
            <text x="884" y="292" font-size="20" font-weight="800" fill="#1D4ED8">备用 IP：10.88.20.20</text>
            <text x="884" y="326" font-size="18" font-weight="700" fill="#BE123C">主服断电或故障时，3 分钟内自动接管</text>
          </svg>
        </div>
        <div class="card" style="background:#0F172A; color:#F8FAFC; padding:16px 26px; display:grid; grid-template-columns:1fr 1fr; gap:24px; font-size:18.5px;">
          <div><strong>访问规则：</strong>严禁连外网，员工须经 <strong>10.10.0.1 网关（443 端口）</strong> 访问</div>
          <div><strong>容灾规则：</strong>主服（10.88.10.10）故障后 <strong>3 分钟内</strong> 切至备服（10.88.20.20）</div>
        </div>
      </div>
      <div class="footer">
        <span>星辰办公本Pro_产品定价与部署手册.pptx · 测试样例 (Apache 2.0)</span>
        <strong>第 2 / 3 页</strong>
      </div>
    </div>
    """
    if render_html_slide(html, out_path):
        return
    img = Image.new("RGB", (ZH_WIDTH, ZH_HEIGHT), BG)
    ImageDraw.Draw(img).text((64, 64), "企业内网 AI 拓扑图 10.88.10.10 -> 10.88.20.20 (3分钟接管)", fill=INK, font=_load_font(32, True, True))
    img.save(out_path)


def _draw_zh_page_3(out_path: Path) -> None:
    html = """
    <div class="slide" style="--accent:#1E6F50;">
      <div>
        <div class="kicker">星辰科技 · 季度经营数据图表</div>
        <h1>2026 第三季度四大区域销量与退货率统计图</h1>
        <div class="subtitle">Q3 全国累计售出 12,000 台；华东区以 4,800 台居首，全渠道平均退货率仅 2.1%</div>
      </div>
      <div class="content">
        <div style="display:grid; grid-template-columns:1.35fr 1fr; gap:24px; align-items:stretch;">
          <div class="card" style="display:flex; flex-direction:column; justify-content:space-between;">
            <div style="font-size:22px; font-weight:800; margin-bottom:14px;">各区域第三季度销量对比（总计 12,000 台）</div>
            <div style="display:flex; flex-direction:column; gap:22px; margin:8px 0;">
              <div>
                <div style="display:flex; justify-content:space-between; font-size:20px; font-weight:700; margin-bottom:8px;">
                  <span>华东区（销量第一）</span><span style="color:#1E6F50;">4,800 台（占 40%）</span>
                </div>
                <div style="height:28px; background:#E2E8F0; border-radius:8px; overflow:hidden;">
                  <div style="width:100%; height:100%; background:#1E6F50; border-radius:8px;"></div>
                </div>
              </div>
              <div>
                <div style="display:flex; justify-content:space-between; font-size:20px; font-weight:700; margin-bottom:8px;">
                  <span>华南区</span><span style="color:#1D4ED8;">3,360 台（占 28%）</span>
                </div>
                <div style="height:28px; background:#E2E8F0; border-radius:8px; overflow:hidden;">
                  <div style="width:70%; height:100%; background:#1D4ED8; border-radius:8px;"></div>
                </div>
              </div>
              <div>
                <div style="display:flex; justify-content:space-between; font-size:20px; font-weight:700; margin-bottom:8px;">
                  <span>华北区</span><span style="color:#B45309;">2,400 台（占 20%）</span>
                </div>
                <div style="height:28px; background:#E2E8F0; border-radius:8px; overflow:hidden;">
                  <div style="width:50%; height:100%; background:#D97706; border-radius:8px;"></div>
                </div>
              </div>
              <div>
                <div style="display:flex; justify-content:space-between; font-size:20px; font-weight:700; margin-bottom:8px;">
                  <span>西南区</span><span style="color:#475569;">1,440 台（占 12%）</span>
                </div>
                <div style="height:28px; background:#E2E8F0; border-radius:8px; overflow:hidden;">
                  <div style="width:30%; height:100%; background:#64748B; border-radius:8px;"></div>
                </div>
              </div>
            </div>
          </div>

          <div style="display:flex; flex-direction:column; gap:20px;">
            <div class="card" style="flex:1; background:#E7F4EE; border-color:#86EFAC; display:flex; flex-direction:column; justify-content:center;">
              <div style="font-size:19px; font-weight:700; color:#14532D;">全渠道平均退货率</div>
              <div style="font-size:48px; font-weight:800; color:#1E6F50; margin:6px 0;">2.1%</div>
              <div style="font-size:19px; color:#1E293B; line-height:1.5;">其中 <strong>旗舰版退货率最低（仅 0.8%）</strong>，客户满意度评分 4.9 / 5.0。</div>
            </div>
            <div class="card" style="flex:1; background:#FEF3C7; border-color:#FCD34D; display:flex; flex-direction:column; justify-content:center;">
              <div style="font-size:19px; font-weight:700; color:#92400E;">退换货原因统计</div>
              <div style="font-size:20px; color:#1E293B; line-height:1.6; margin-top:8px;">
                • <strong>65%</strong>：买家拍错内存版本（退低配换高配）<br/>
                • <strong>25%</strong>：外包装运输挤压破损换新<br/>
                • <strong>10%</strong>：硬件质量故障返厂
              </div>
            </div>
          </div>
        </div>
      </div>
      <div class="footer">
        <span>星辰办公本Pro_产品定价与部署手册.pptx · 测试样例 (Apache 2.0)</span>
        <strong>第 3 / 3 页</strong>
      </div>
    </div>
    """
    if render_html_slide(html, out_path):
        return
    img = Image.new("RGB", (ZH_WIDTH, ZH_HEIGHT), BG)
    ImageDraw.Draw(img).text((64, 64), "Q3 区域销量：华东 4800 台 (40%)，退货率 2.1%", fill=INK, font=_load_font(32, True, True))
    img.save(out_path)


def _draw_zh_page_4(out_path: Path) -> None:
    html = """
    <div class="slide" style="--accent:#BE123C;">
      <div>
        <div class="kicker">星辰科技 · 渠道法务与售后服务规范（已盖章）</div>
        <h1>门店供货协议与售后保修核心条款审查页</h1>
        <div class="subtitle">明确整机保修年限、人为摔碎换屏收费标准、延迟发货违约金上限及法务驳回批注</div>
      </div>
      <div class="content" style="gap:18px;">
        <div class="card" style="padding:10px 18px;">
          <table>
            <thead>
              <tr>
                <th style="width:24%;">条款项目</th>
                <th style="width:46%;">公司标准执行规则</th>
                <th style="width:30%;">例外与收费说明</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>整机免费保修期</strong></td>
                <td>自激活之日起享受 <strong>2 年官方免费质保</strong></td>
                <td>电池健康度低于 80% 免费换电池</td>
              </tr>
              <tr style="background:#F8FAFC;">
                <td><strong>7 天无理由退货</strong></td>
                <td>签收 <strong>7 天内未拆封</strong> 支持全额无理由退货</td>
                <td>已联网激活且无故障不支持退货</td>
              </tr>
              <tr>
                <td><strong>人为损坏维修</strong></td>
                <td style="color:#BE123C; font-weight:700;">屏幕摔碎、进水不在免费保修范围内</td>
                <td><strong>官方换屏统一收费 580 元</strong></td>
              </tr>
              <tr style="background:#F8FAFC;">
                <td><strong>延迟发货违约金</strong></td>
                <td>每逾期 1 天按未发货金额 <strong>0.5%</strong> 赔付</td>
                <td><strong>累计赔付最高不超过合同总额 10%</strong></td>
              </tr>
            </tbody>
          </table>
        </div>

        <div class="card" style="background:#FFE4E6; border:2px solid #BE123C; display:flex; justify-content:space-between; align-items:center; padding:18px 30px; position:relative;">
          <div style="max-width:1020px;">
            <div style="font-size:21px; font-weight:800; color:#BE123C; margin-bottom:8px;">法务审核批注（合同初稿退回修改结论）</div>
            <div style="font-size:19.5px; line-height:1.55; color:#0F172A;">
              经销商初稿拟定的「逾期违约金封顶 <strong>30%</strong>」超出公司风控上限，<strong>法务部已正式驳回</strong>；须改回 <strong>10% 封顶</strong> 方可用印签署（法务复核人：<strong>陈琳</strong>）。
            </div>
          </div>
          <svg width="136" height="136" viewBox="0 0 136 136" style="flex-shrink:0;">
            <circle cx="68" cy="68" r="61" fill="none" stroke="#BE123C" stroke-width="4.5" opacity="0.9"/>
            <circle cx="68" cy="68" r="53" fill="none" stroke="#BE123C" stroke-width="1.8" opacity="0.9"/>
            <text x="68" y="46" text-anchor="middle" font-size="14" font-weight="800" fill="#BE123C">星辰科技法务部</text>
            <text x="68" y="76" text-anchor="middle" font-size="26" font-weight="800" fill="#BE123C">★</text>
            <text x="68" y="100" text-anchor="middle" font-size="14" font-weight="800" fill="#BE123C">合同审核专用章</text>
          </svg>
        </div>
      </div>
      <div class="footer">
        <span>星辰办公本Pro_售后保修与上市计划.pdf · 测试样例 (Apache 2.0)</span>
        <strong>第 1 / 2 页</strong>
      </div>
    </div>
    """
    if render_html_slide(html, out_path):
        return
    img = Image.new("RGB", (ZH_WIDTH, ZH_HEIGHT), BG)
    ImageDraw.Draw(img).text((64, 64), "售后保修 2 年，摔碎换屏 580 元，违约金封顶 10% (陈琳)", fill=INK, font=_load_font(32, True, True))
    img.save(out_path)


def _draw_zh_page_5(out_path: Path) -> None:
    html = """
    <div class="slide" style="--accent:#1E6F50;">
      <div>
        <div class="kicker">星辰科技 · 新品发布与门店铺货进度</div>
        <h1>星辰办公本 Pro 上市三阶段排期与备货计划</h1>
        <div class="subtitle">从系统封版、工厂量产到全国 120 家门店正式开售的关键时间节点与各环节负责人</div>
      </div>
      <div class="content" style="gap:18px;">
        <div class="card" style="display:flex; align-items:center; gap:28px; padding:22px 28px;">
          <div style="min-width:190px; text-align:center; padding:18px 14px; border-radius:14px; background:#E7F4EE; border:2px solid #1E6F50; color:#1E6F50; font-size:26px; font-weight:800;">10 月 15 日</div>
          <div style="flex:1;">
            <div style="font-size:24px; font-weight:800; margin-bottom:6px;">阶段一：系统封版与内部员工试用</div>
            <div style="font-size:19px; color:#475569;">发放 <strong>200 台</strong> 工程样机完成续航与软件稳定性测试 · 负责人：<strong style="color:#0F172A;">周航（研发部）</strong></div>
          </div>
          <span class="pill" style="background:#E7F4EE; color:#1E6F50; font-size:18px; padding:8px 18px;">已完成</span>
        </div>

        <div class="card" style="display:flex; align-items:center; gap:28px; padding:22px 28px;">
          <div style="min-width:190px; text-align:center; padding:18px 14px; border-radius:14px; background:#EFF6FF; border:2px solid #1D4ED8; color:#1D4ED8; font-size:26px; font-weight:800;">11 月 01 日</div>
          <div style="flex:1;">
            <div style="font-size:24px; font-weight:800; margin-bottom:6px;">阶段二：工厂量产与全国总仓备货</div>
            <div style="font-size:19px; color:#475569;">首批现货入库 <strong>8,000 台</strong>（其中旗舰版占 3,000 台） · 负责人：<strong style="color:#0F172A;">林峰（供应链）</strong></div>
          </div>
          <span class="pill" style="background:#EFF6FF; color:#1D4ED8; font-size:18px; padding:8px 18px;">首批 8,000 台</span>
        </div>

        <div class="card" style="display:flex; align-items:center; gap:28px; padding:22px 28px;">
          <div style="min-width:190px; text-align:center; padding:18px 14px; border-radius:14px; background:#FEF3C7; border:2px solid #B45309; color:#B45309; font-size:26px; font-weight:800;">11 月 18 日</div>
          <div style="flex:1;">
            <div style="font-size:24px; font-weight:800; margin-bottom:6px;">阶段三：线上商城与线下门店同步开售</div>
            <div style="font-size:19px; color:#475569;">全国 <strong>120 家</strong> 线下直营体验店同步开放真机试玩与现货提货 · 负责人：<strong style="color:#0F172A;">苏晴（零售部）</strong></div>
          </div>
          <span class="pill" style="background:#FEF3C7; color:#B45309; font-size:18px; padding:8px 18px;">覆盖 120 家店</span>
        </div>
      </div>
      <div class="footer">
        <span>星辰办公本Pro_售后保修与上市计划.pdf · 测试样例 (Apache 2.0)</span>
        <strong>第 2 / 2 页</strong>
      </div>
    </div>
    """
    if render_html_slide(html, out_path):
        return
    img = Image.new("RGB", (ZH_WIDTH, ZH_HEIGHT), BG)
    ImageDraw.Draw(img).text((64, 64), "11月1日备货 8,000 台 (林峰)，11月18日 120 家门店开售 (苏晴)", fill=INK, font=_load_font(32, True, True))
    img.save(out_path)


# ---------------------------------------------------------------------------
# Pages 6-11: English Benchmark Suite (Charts, Footprint, Architecture, Donut)
# ---------------------------------------------------------------------------
def _new_en_slide(page_num: int, total_pages: int, section: str, title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (WIDTH, HEIGHT), "#F8FAF9")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, WIDTH, 8], fill="#2B6242")
    draw.text((64, 34), f"AURORA EDGE SYSTEMS  |  {section}", fill="#2B6242", font=FONT_KICKER)
    draw.text((64, 62), title, fill="#131C18", font=FONT_TITLE)
    draw.text((64, 110), subtitle, fill="#53645B", font=FONT_SUBTITLE)
    draw.line([(64, 148), (WIDTH - 64, 148)], fill="#D8E1DC", width=2)
    draw.line([(64, HEIGHT - 54), (WIDTH - 64, HEIGHT - 54)], fill="#D8E1DC", width=1)
    draw.text((64, HEIGHT - 40), "Q3 2026 Product & Architecture Review  •  Synthetic Sample Deck (Apache 2.0)", fill="#53645B", font=FONT_SMALL)
    page_label = f"Page {page_num} / {total_pages}"
    bbox = draw.textbbox((0, 0), page_label, font=FONT_SMALL)
    draw.text((WIDTH - 64 - (bbox[2] - bbox[0]), HEIGHT - 40), page_label, fill="#131C18", font=FONT_SMALL)
    return img, draw


def _card(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str = "#FFFFFF", outline: str = "#D8E1DC", radius: int = 12) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=2)


def _draw_page_1(out_path: Path) -> None:
    img, draw = _new_en_slide(1, 6, "EXECUTIVE SUMMARY", "Q3 2026 Revenue Growth & On-Device Latency", "Revenue rose 21.5% QoQ to $19.2M while p95 local inference latency fell to 185 ms.")
    _card(draw, (64, 174, 740, 626))
    draw.text((92, 198), "Quarterly Revenue ($ Millions)", fill="#131C18", font=FONT_H2)
    draw.text((92, 228), "On-device SDK licenses & edge appliance subscriptions", fill="#53645B", font=FONT_SMALL)
    quarters = [("Q4 2025", 9.6, "#88A996"), ("Q1 2026", 12.4, "#67957B"), ("Q2 2026", 15.8, "#477E5E"), ("Q3 2026", 19.2, "#2B6242")]
    base_y, max_val, chart_h = 550, 22.0, 260
    draw.line([(116, base_y), (700, base_y)], fill="#D8E1DC", width=2)
    for tick in (5, 10, 15, 20):
        ty = base_y - int((tick / max_val) * chart_h)
        draw.line([(116, ty), (700, ty)], fill="#EDF2EF", width=1)
        draw.text((78, ty - 10), f"${tick}M", fill="#53645B", font=FONT_SMALL)
    for idx, (label, val, color) in enumerate(quarters):
        x0 = 152 + idx * 138
        h = int((val / max_val) * chart_h)
        y0 = base_y - h
        draw.rounded_rectangle([x0, y0, x0 + 96, base_y], radius=8, fill=color)
        val_txt = f"${val:.1f}M"
        vb = draw.textbbox((0, 0), val_txt, font=FONT_BODY_BOLD)
        draw.text((x0 + (96 - (vb[2] - vb[0])) // 2, y0 - 28), val_txt, fill="#131C18", font=FONT_BODY_BOLD)
        lb = draw.textbbox((0, 0), label, font=FONT_SMALL)
        draw.text((x0 + (96 - (lb[2] - lb[0])) // 2, base_y + 14), label, fill="#53645B", font=FONT_SMALL)
    kpis = [
        ("Q3 2026 Revenue", "$19.2M", "+21.5% vs Q2 ($15.8M)", "#2B6242", "#E7F2EC"),
        ("p95 Local Latency", "185 ms", "Down from 420 ms in Q1 (-56%)", "#255C8A", "#E7F0F7"),
        ("Active Edge Devices", "148,500", "99.94% offline completion rate", "#C07114", "#FCF2E4"),
    ]
    for idx, (label, value, detail, color, bg_tint) in enumerate(kpis):
        y0 = 174 + idx * 156
        _card(draw, (768, y0, 1216, y0 + 140))
        draw.rounded_rectangle([788, y0 + 22, 800, y0 + 118], radius=4, fill=color)
        draw.text((818, y0 + 18), label, fill="#53645B", font=FONT_BODY_BOLD)
        draw.text((818, y0 + 46), value, fill=color, font=FONT_KPI)
        draw.rounded_rectangle([818, y0 + 102, 1188, y0 + 128], radius=6, fill=bg_tint)
        draw.text((828, y0 + 106), detail, fill="#131C18", font=FONT_SMALL)
    img.save(out_path, optimize=True)


def _draw_page_2(out_path: Path) -> None:
    img, draw = _new_en_slide(2, 6, "MEMORY EFFICIENCY", "Memory Footprint: 3-Model Stack vs Unified 4B", "Replacing separate Retriever + Reranker + VLM cuts resident weights by 66.7% in BF16.")
    _card(draw, (64, 174, 1216, 404))
    draw.text((92, 194), "Resident Model Weight Footprint (GB, Lower is Better)", fill="#131C18", font=FONT_H2)
    bars = [
        ("Legacy 3-Model Stack (Embed 7B + Rerank 4B + VLM 7B, BF16)", 24.6, "#B8343E"),
        ("Unified Pocket Model 4B (BF16, GPU)", 8.2, "#2B6242"),
        ("Unified Pocket Model 4B (GGUF Q4_K_M, CPU)", 3.2, "#255C8A"),
    ]
    for idx, (label, gb, color) in enumerate(bars):
        y = 236 + idx * 54
        draw.text((92, y), label, fill="#131C18", font=FONT_SMALL)
        draw.rounded_rectangle([92, y + 22, 1052, y + 44], radius=6, fill="#EDF2EF")
        w = int((gb / 28.0) * 960)
        draw.rounded_rectangle([92, y + 22, 92 + w, y + 44], radius=6, fill=color)
        draw.text((92 + w + 14, y + 23), f"{gb:.1f} GB", fill=color, font=FONT_BODY_BOLD)
    _card(draw, (64, 424, 1216, 626))
    headers = ["Deployment Mode", "Models Loaded", "Weight Memory", "Cold Start", "Capabilities Shared"]
    col_x = [88, 376, 560, 742, 896]
    draw.rectangle([66, 426, 1214, 472], fill="#E7F2EC")
    for x, h in zip(col_x, headers):
        draw.text((x, 440), h, fill="#2B6242", font=FONT_BODY_BOLD)
    rows = [
        ("3-Model Stack (BF16)", "3 separate", "24.6 GB", "18.4 s", "None (3 vision/LM backbones)"),
        ("Unified 4B (BF16 GPU)", "1 resident", "8.2 GB (-66.7%)", "4.1 s", "Embed + Decide + Generate"),
        ("Unified 4B (Q4 CPU)", "1 resident", "3.2 GB (-87.0%)", "2.8 s", "Embed + Decide + Generate"),
    ]
    for r_idx, row in enumerate(rows):
        y = 486 + r_idx * 44
        if r_idx > 0:
            draw.line([(84, y - 8), (1196, y - 8)], fill="#EDF2EF", width=1)
        for c_idx, (x, cell) in enumerate(zip(col_x, row)):
            draw.text((x, y), cell, fill="#2B6242" if (r_idx > 0 and c_idx in (1, 2)) else "#131C18", font=FONT_BODY_BOLD if (r_idx > 0 and c_idx == 2) else FONT_BODY)
    img.save(out_path, optimize=True)


def _draw_page_3(out_path: Path) -> None:
    img, draw = _new_en_slide(3, 6, "SYSTEM ARCHITECTURE", "Zero-Cloud On-Device Document Pipeline", "Every stage runs strictly on-device with one shared WePM backbone; zero user data leaves local storage.")
    draw.rounded_rectangle([64, 170, 1216, 224], radius=10, fill="#FCEBEC", outline="#B8343E", width=2)
    banner = "SECURITY BOUNDARY:  NO CLOUD UPLOAD  |  AIR-GAPPED LOCAL INFERENCE  |  AES-256 LOCAL VAULT"
    bb = draw.textbbox((0, 0), banner, font=FONT_BODY_BOLD)
    draw.text(((WIDTH - (bb[2] - bb[0])) // 2, 186), banner, fill="#B8343E", font=FONT_BODY_BOLD)
    stages = [
        ("1. Local Docs", "Slides, PDFs,\nScreenshots", "#EDF2EF", "#131C18"),
        ("2. Local Index", "WePM Embed\n(E-slot MRL)", "#E7F2EC", "#2B6242"),
        ("3. Evidence Gate", "WePM Decide\n(noul + choice)", "#FCF2E4", "#C07114"),
        ("4. Generator", "WePM Generate\n(Grounded QA)", "#E7F0F7", "#255C8A"),
        ("5. Local Vault", "Encrypted Audit\n& HTML Report", "#EDF2EF", "#131C18"),
    ]
    for idx, (title, desc, bg_c, fg_c) in enumerate(stages):
        x0 = 64 + idx * 238
        x1 = x0 + 200
        _card(draw, (x0, 264, x1, 444), fill=bg_c, outline=fg_c, radius=14)
        draw.text((x0 + 16, 288), title, fill=fg_c, font=FONT_BODY_BOLD)
        draw.line([(x0 + 16, 322), (x1 - 16, 322)], fill=fg_c, width=2)
        draw.multiline_text((x0 + 16, 342), desc, fill="#131C18", font=FONT_BODY, spacing=8)
        if idx < 4:
            draw.line([(x1 + 5, 354), (x1 + 31, 354)], fill="#2B6242", width=3)
            draw.polygon([(x1 + 35, 354), (x1 + 25, 348), (x1 + 25, 360)], fill="#2B6242")
    _card(draw, (64, 476, 1216, 626))
    draw.text((92, 498), "Key Architectural Guarantees", fill="#131C18", font=FONT_H2)
    for b_i, line in enumerate([
        "• MGVB compresses dense slide images into a fixed 512 visual token budget (~42% fewer tokens).",
        "• J-slot cross-encoder reranking filters false-positive slides in ~0.3s and abstains when evidence is absent.",
    ]):
        draw.text((92, 540 + b_i * 34), line, fill="#131C18", font=FONT_BODY)
    img.save(out_path, optimize=True)


def _draw_page_4(out_path: Path) -> None:
    img, draw = _new_en_slide(4, 6, "REGIONAL ADOPTION", "Q3 2026 Active Edge Deployments by Region", "Asia-Pacific leads with 46% share (68,310 devices, +34% YoY) across 148,500 total active units.")
    _card(draw, (64, 174, 560, 626))
    draw.text((92, 198), "Share of Active Devices", fill="#131C18", font=FONT_H2)
    cx, cy, r_out, r_in = 312, 424, 154, 84
    slices = [("Asia-Pacific", 46, "#2B6242"), ("North America", 29, "#255C8A"), ("Europe", 18, "#C07114"), ("Rest of World", 7, "#7A8E83")]
    angle = -90.0
    for _, pct, col in slices:
        span = pct * 3.6
        draw.pieslice([cx - r_out, cy - r_out, cx + r_out, cy + r_out], start=angle, end=angle + span, fill=col, outline="#FFFFFF", width=3)
        angle += span
    draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], fill="#FFFFFF")
    draw.text((cx - 48, cy - 22), "148.5K", fill="#131C18", font=FONT_H2)
    draw.text((cx - 42, cy + 8), "Total Units", fill="#53645B", font=FONT_SMALL)
    _card(draw, (588, 174, 1216, 626))
    draw.text((616, 198), "Regional Breakdown (Q3 2026)", fill="#131C18", font=FONT_H2)
    rows = [("Asia-Pacific (APAC)", "46%", "68,310", "+34% YoY", "#2B6242"), ("North America (NA)", "29%", "43,065", "+19% YoY", "#255C8A"), ("Europe (EMEA)", "18%", "26,730", "+22% YoY", "#C07114"), ("Rest of World (RoW)", "7%", "10,395", "+15% YoY", "#7A8E83")]
    for idx, (reg, share, units, yoy, col) in enumerate(rows):
        y = 264 + idx * 82
        draw.rounded_rectangle([616, y, 1188, y + 66], radius=10, fill="#F8FAF9", outline="#D8E1DC")
        draw.ellipse([634, y + 23, 654, y + 43], fill=col)
        draw.text((668, y + 20), reg, fill="#131C18", font=FONT_BODY_BOLD)
        draw.text((922, y + 20), share, fill=col, font=FONT_BODY_BOLD)
        draw.text((996, y + 20), units, fill="#131C18", font=FONT_BODY)
        draw.text((1092, y + 22), yoy, fill="#2B6242", font=FONT_SMALL)
    img.save(out_path, optimize=True)


def _draw_page_5(out_path: Path) -> None:
    img, draw = _new_en_slide(5, 6, "THERMAL & BATTERY BENCHMARK", "60-Minute Battery Drain: Unified 4B Pocket Model vs Legacy Stack", "Unified 4B pocket model consumes 9% battery over 60 minutes (peak 38°C) vs 21% for the legacy 3-model stack.")
    _card(draw, (64, 174, 820, 626))
    draw.text((92, 198), "Cumulative Battery Drain Over 60 Minutes (%)", fill="#131C18", font=FONT_H2)
    x0, y0, w, h = 136, 556, 630, 280
    draw.line([(x0, y0), (x0 + w, y0)], fill="#D8E1DC", width=2)
    draw.line([(x0, y0 - h), (x0, y0)], fill="#D8E1DC", width=2)
    pts_legacy = [(0, 0), (15, 5.2), (30, 10.6), (45, 15.8), (60, 21.0)]
    pts_unified = [(0, 0), (15, 2.1), (30, 4.4), (45, 6.7), (60, 9.0)]
    for pts, col, lbl in ((pts_legacy, "#B8343E", "Legacy 3-Model: 21%"), (pts_unified, "#2B6242", "Unified 4B: 9%")):
        xy = [(x0 + int((m / 60.0) * w), y0 - int((v / 25.0) * h)) for m, v in pts]
        draw.line(xy, fill=col, width=4)
        for px, py in xy:
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col)
        draw.text((xy[-1][0] - 150, xy[-1][1] - 30), lbl, fill=col, font=FONT_BODY_BOLD)
    _card(draw, (848, 174, 1216, 626))
    draw.text((876, 198), "Thermal Summary", fill="#131C18", font=FONT_H2)
    draw.text((876, 260), "Unified 4B Drain: 9%", fill="#2B6242", font=FONT_H2)
    draw.text((876, 304), "Peak Skin Temp: 38 °C", fill="#255C8A", font=FONT_BODY_BOLD)
    draw.text((876, 370), "Legacy Stack Drain: 21%", fill="#B8343E", font=FONT_H2)
    draw.text((876, 414), "Peak Skin Temp: 46 °C", fill="#B8343E", font=FONT_BODY_BOLD)
    img.save(out_path, optimize=True)


def _draw_page_6(out_path: Path) -> None:
    img, draw = _new_en_slide(6, 6, "ENGINEERING ROADMAP", "Q4 2026 Release Milestones & Owners", "Delivering Apple Silicon MLX Int4, LoRA task-slot adapters, and enterprise SDK v1.2.")
    milestones = [
        ("Oct 18, 2026", "M1: Apple Silicon MLX Int4 Runtime", "Owner: Maya Lin  •  Target: <2.4 GB RAM on M3 Air", "#2B6242", "#E7F2EC"),
        ("Nov 12, 2026", "M2: Per-Slot LoRA Fine-Tuning Kit", "Owner: Dr. Kenji Sato  •  Zero cross-task forgetting", "#255C8A", "#E7F0F7"),
        ("Dec 08, 2026", "M3: Air-Gapped Enterprise SDK v1.2", "Owner: Elena Rostova  •  Signed offline bundles", "#C07114", "#FCF2E4"),
    ]
    for idx, (dt, name, desc, col, tint) in enumerate(milestones):
        y0 = 180 + idx * 148
        _card(draw, (64, y0, 1216, y0 + 128))
        draw.rounded_rectangle([88, y0 + 24, 276, y0 + 104], radius=10, fill=tint, outline=col, width=2)
        draw.text((112, y0 + 52), dt, fill=col, font=FONT_BODY_BOLD)
        draw.text((304, y0 + 28), name, fill="#131C18", font=FONT_H2)
        draw.text((304, y0 + 70), desc, fill="#53645B", font=FONT_BODY)
    img.save(out_path, optimize=True)


def generate_all(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("zh_*.png"):
        old.unlink()

    zh_specs = [
        (
            "zh_01_product_pricing.png",
            "StarBook Pro Specs, Retail Price & Dealer Floor Table",
            "星辰办公本 Pro 型号配置、零售价与经销商拿货底价表",
            ["Pricing Table", "3,999-6,299 CNY", "Dealer Floor"],
            ["价格配置表", "底价3400-5300元", "折扣审批"],
            "StarBook_Pro_Pricing_Topology_Handbook.pptx",
            "星辰办公本Pro_产品定价与部署手册.pptx",
            1,
            3,
            _draw_zh_page_1,
        ),
        (
            "zh_02_network_topology.png",
            "Intranet AI Assistant Deployment Topology & 3-Min Backup Failover",
            "企业内网 AI 助手网络拓扑图（断网隔离与 3 分钟备用机接管）",
            ["Network Topology", "10.88.10.10", "3-Min Failover"],
            ["网络拓扑图", "10.88.10.10", "3分钟备用接管"],
            "StarBook_Pro_Pricing_Topology_Handbook.pptx",
            "星辰办公本Pro_产品定价与部署手册.pptx",
            2,
            3,
            _draw_zh_page_2,
        ),
        (
            "zh_03_regional_sales_chart.png",
            "Q3 2026 Regional Sales Bar Chart (12,000 Units) & 2.1% Return Rate",
            "2026 第三季度四大区域销量柱状图（华东 4,800 台）与退货率统计",
            ["Sales Chart", "East China 4,800", "Return 2.1%"],
            ["数据统计图", "华东4800台", "退货率2.1%"],
            "StarBook_Pro_Pricing_Topology_Handbook.pptx",
            "星辰办公本Pro_产品定价与部署手册.pptx",
            3,
            3,
            _draw_zh_page_3,
        ),
        (
            "zh_04_warranty_contract_stamped.png",
            "Stamped Dealer Warranty Policy, 580 CNY Screen Repair & 10% Late Cap",
            "门店供货与售后保修核心条款（换屏 580 元 · 违约金封顶 10% 已盖章）",
            ["Stamped Policy", "2-Year Warranty", "580 CNY Repair"],
            ["合同与售后", "保修2年/换屏580元", "法务盖章页"],
            "StarBook_Pro_Warranty_Launch_Plan.pdf",
            "星辰办公本Pro_售后保修与上市计划.pdf",
            1,
            2,
            _draw_zh_page_4,
        ),
        (
            "zh_05_launch_schedule.png",
            "3-Stage Product Launch Schedule (8,000 Units & 120 Stores on Nov 18)",
            "新品上市三阶段排期计划（首批备货 8,000 台 · 11 月 18 日 120 店开售）",
            ["Launch Schedule", "8,000 Units", "Nov 18"],
            ["排期计划表", "备货8000台", "11月18日开售"],
            "StarBook_Pro_Warranty_Launch_Plan.pdf",
            "星辰办公本Pro_售后保修与上市计划.pdf",
            2,
            2,
            _draw_zh_page_5,
        ),
    ]
    en_specs = [
        (
            "01_executive_kpi.png",
            "Executive Summary: Q3 2026 Revenue & Latency",
            "英文基准：Q3 2026 营收（$19.2M）与延迟（185ms）",
            ["Revenue", "Latency", "KPI"],
            ["营收 $19.2M", "延迟 185ms", "柱状图"],
            "Aurora_Edge_Q3_2026_Executive_Review.pdf",
            "Aurora_Edge_Q3_2026_Executive_Review.pdf",
            1,
            6,
            _draw_page_1,
        ),
        (
            "02_model_footprint.png",
            "Memory Efficiency: 3-Model Stack vs Unified Pocket Model",
            "英文基准：三模型显存（24.6GB）vs 统一 4B（8.2GB）",
            ["Memory", "BF16", "Q4"],
            ["显存对比", "8.2GB vs 24.6GB", "表格"],
            "Aurora_Edge_Q3_2026_Executive_Review.pdf",
            "Aurora_Edge_Q3_2026_Executive_Review.pdf",
            2,
            6,
            _draw_page_2,
        ),
        (
            "03_system_architecture.png",
            "System Architecture: Zero-Cloud On-Device Pipeline",
            "英文基准：零云端端侧五步文档流水线架构图",
            ["Architecture", "Privacy", "Evidence Gate"],
            ["零云端架构", "Evidence Gate", "流程图"],
            "Aurora_Edge_Q3_2026_Executive_Review.pdf",
            "Aurora_Edge_Q3_2026_Executive_Review.pdf",
            3,
            6,
            _draw_page_3,
        ),
        (
            "04_regional_sales.png",
            "Regional Adoption: Q3 2026 Active Deployments",
            "英文基准：亚太 APAC 占 46%（68,310 台）环形图",
            ["APAC", "Regions", "Donut Chart"],
            ["亚太 46%", "设备分布", "环形图"],
            "Aurora_Edge_Q3_2026_Executive_Review.pdf",
            "Aurora_Edge_Q3_2026_Executive_Review.pdf",
            4,
            6,
            _draw_page_4,
        ),
        (
            "05_battery_benchmark.png",
            "Thermal & Battery Benchmark: 60-Minute Continuous Test",
            "英文基准：60 分钟耗电 9% vs 21% 折线图",
            ["Battery", "Thermal", "60-min"],
            ["耗电 9% vs 21%", "温控 38°C", "折线图"],
            "Aurora_Edge_Q3_2026_Executive_Review.pdf",
            "Aurora_Edge_Q3_2026_Executive_Review.pdf",
            5,
            6,
            _draw_page_5,
        ),
        (
            "06_q4_roadmap.png",
            "Q4 2026 Engineering Roadmap & Milestones",
            "英文基准：Q4 2026 工程路线图与负责人",
            ["Roadmap", "MLX", "Milestones"],
            ["Q4 排期", "MLX Int4", "负责人"],
            "Aurora_Edge_Q3_2026_Executive_Review.pdf",
            "Aurora_Edge_Q3_2026_Executive_Review.pdf",
            6,
            6,
            _draw_page_6,
        ),
    ]

    manifest = {
        "deck_title": "StarBook Pro Product & Intranet Deployment Deck + Aurora EN Benchmark",
        "deck_title_zh": "星辰办公本 Pro 产品定价、内网拓扑与运营手册",
        "license": "Apache-2.0 (procedurally generated synthetic test fixtures)",
        "pages": [],
    }
    page_num = 1
    all_files: list[str] = []
    for deck_id, specs in (("product_cn", zh_specs), ("benchmark_en", en_specs)):
        for filename, title, title_zh, tags, tags_zh, doc_name, doc_name_zh, doc_page, doc_total, fn in specs:
            target = output_dir / filename
            fn(target)
            all_files.append(filename)
            manifest["pages"].append(
                {
                    "page": page_num,
                    "deck": deck_id,
                    "file": filename,
                    "doc_name": doc_name,
                    "doc_name_zh": doc_name_zh,
                    "doc_page": doc_page,
                    "doc_total_pages": doc_total,
                    "title": title,
                    "title_zh": title_zh,
                    "tags": tags,
                    "tags_zh": tags_zh,
                }
            )
            page_num += 1

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    total_kb = sum((output_dir / f).stat().st_size for f in all_files) / 1024.0
    print(f"Generated {len(all_files)} slides in {output_dir} ({total_kb:.1f} KiB total)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    generate_all(root / "sample_docs")
