<h1 align="center">UI 回归分诊工作台（UI Regression Triage Studio）</h1>

<p align="center"><sub><a href="README.md">English</a> · 简体中文</sub></p>

一个完全离线、零重框架、由**单个常驻 WePocketModel（WePM）实例**驱动的端侧视觉 UI 回归巡检工作台——在同一模型内完整串联 `E-slot` MRL 乱序视觉配对、多区域 Diff-ROI 局部聚焦、零解码 `J-slot`（`noul` / `choice` / `score`）缺陷分诊与按需视觉 `Generate` 缺陷报告。

<div align="center">
  <img src="docs/workbench-multi-roi-flagged.jpg" alt="多区域 UI 回归检出：顶栏模板泄露与底部按钮截断双 ROI 边界框及实际送入 WePM 的裁剪对" width="780">
  <p><sub>多区域缺陷分诊（英文界面）：空间分离的顶栏模板泄露（<code>{{ORG_TITLE_ERR}}</code>，ROI #2：<code>wrong_state_or_copy</code>）与底部主按钮截断（<code>Confirm Order</code>，ROI #1：<code>layout_overlap_or_clipping · P0</code>）在 Apple Silicon MLX 上被双双独立检出，界面同步叠加真实 Diff-ROI 边界框并展示实际送入 WePM 的前后裁剪对。</sub></p>
  <img src="docs/workbench-regression-flagged.jpg" alt="英文界面：Workspace revenue report 图表缺失回归与真实 ROI 裁剪对" width="780">
  <p><sub>单区域真实回归（英文界面）：营收柱状图缺失以 <code>NOUL 0.962</code>、<code>missing_or_broken_component 99.3%</code>、<code>P1 · BLOCK</code> 检出，下方直出送入 WePM 的 <code>662 × 352 px</code> 真实裁剪对。</sub></p>
  <img src="docs/workbench-early-exit-pass.jpg" alt="英文界面：Personal daily home feed 良性动态变化触发零解码早退" width="780">
  <p><sub>真·零解码早退（英文界面）：仅状态栏时间（<code>09:41 → 14:28</code>）、日期与未读角标变化，<code>NOUL 0.083 &lt; 0.15</code> 直接放行，跳过 <code>choice</code>、<code>score</code> 与 <code>generate</code>（<code>0.000 s</code> 解码）。</sub></p>
  <img src="docs/workbench-pricing-zh.jpg" alt="中文界面：Workspace subscription plans 模板变量泄露与真实 ROI 裁剪对" width="780">
  <p><sub>文案与状态缺陷（中文界面）：精准捕获未渲染模板占位符 <code>{{PLAN_PRICE_ERR}}</code> 与美元/欧元混用（<code>NOUL 0.520</code>、<code>wrong_state_or_copy 96.5%</code>、<code>P1 · BLOCK</code>），并在下方展示实际送入模型的放大裁剪对。</sub></p>
</div>

## 为什么 WePocketModel 在这里极具优势

发版前的产品界面截图往往涉及未上线设计，无法上传云端 VLM；而传统像素 Diff 遇到时钟、日期、未读角标等动态内容就会频繁误报。用**单个常驻 2B WePM**替代「图像检索 + 分类器 + VLM」三模型拼接，既省内存又保持完整端侧隐私：

1. **Stage 1 · `E-slot` 多粒度 MRL 乱序匹配（`256d` + `1024d`）与多区域 Diff-ROI 聚焦**：即便 `baseline/` 与 `candidate/` 文件名完全打乱（如 `screen_p2.png ↔ screen_v8.png`）也能自动配对并识别新增/缺失页；同时对像素差异区域做连通分量聚簇，提取最多 2 个空间不相邻的紧凑 Diff-ROI 裁剪对（`[before_roi, after_roi]`），并在工作台和离线 HTML 报告中直接绘制真实边界框与模型输入裁剪对（另提供 `--single-roi` 便于消融对比）。
2. **Stage 2 · 零解码 `J-slot` 三头联合分诊（`noul` → `choice` → `score`）**：
   - **`noul` 回归门控（0 token 解码）**：按 ROI 独立评估并聚合（`pair.noul = max(roi.noul)`）。当全部 ROI 均低于 `--gate-threshold`（默认 `0.15`）时直接 `early_exit=True`、`generate_s = 0.0`，跳过分类、评级与耗时的自回归生成。
   - **`choice` 分类与 `score` 评级（仅对触发门控的 ROI 运行）**：单次前向输出 5 类缺陷概率分布（`layout_overlap_or_clipping`、`missing_or_broken_component`、`contrast_or_readability`、`wrong_state_or_copy`、`benign_dynamic_change`）与有序严重度（`P3` → `P0`）。
3. **Stage 3 · 按需双图视觉 `Generate` 缺陷定位**：将所有触发门控的 ROI 前后裁剪对（最多 4 张图，满足 WePM 8 图上限）与分诊上下文一并送入 `generate()`，生成缺陷描述、疑似 CSS/布局根因与修复建议，支持导出 Markdown、GitHub Issue 草稿与内嵌全部截图及裁剪对的单文件离线 HTML 报告。

## 快速开始

### 依赖说明

本 Demo 自身 `requirements.txt` 仅需 Pillow（Web 工作台仅用 Python 标准库 `http.server`，零 Node/React/外部数据库依赖）。模型运行时按平台准备即可：

- **Apple Silicon MLX**：按 [`tencent/WePocketModel1.0-2B-MLX`](https://huggingface.co/tencent/WePocketModel1.0-2B-MLX) 官方 `requirements.txt` 安装依赖（`mlx==0.32.4`、`mlx-vlm==0.8.1`、`transformers==5.24.1`、`Pillow==12.3.0` 等）并将权重下载到本地目录。
- **Transformers（CUDA / CPU）** 或 **CPU GGUF**：参考仓库 [`inference/README.md`](../../inference/README.md)。

### 启动命令

在 `demos/ui-regression-triage/` 目录下执行：

```bash
# 1. 不加载模型，快速预检全部 7 组截图解码与目录有效性
./run.sh --check-inputs

# 2. 运行真实 Apple Silicon MLX 7 组巡检（默认多 ROI）并启动本地工作台
./run.sh \
  --model /path/to/WePocketModel1.0-2B-MLX \
  --backend mlx \
  --gate-threshold 0.15 \
  --output output \
  --serve

# 可选：开启 --single-roi 做消融对比，或用 4-bit MLX 降低 16 GB 机型内存占用
./run.sh \
  --model /path/to/WePocketModel1.0-2B-MLX \
  --backend mlx \
  --mlx-quantize-bits 4 \
  --single-roi \
  --gate-threshold 0.15 \
  --output output \
  --serve

# 离线视觉回退预览（无需模型权重）
./run.sh --output output --no-generate --serve
```

本 Demo 不自动联网下载权重、不访问远端服务、仅监听 `127.0.0.1` 回环地址，生成产物（`output/result.json`、`output/report.md`、`output/issue.md`、`output/report.html`、`output/roi_crops/`）均已被 `.gitignore` 排除。

## 真机 Apple Silicon MLX 实测结果

端到端实测环境：**macOS arm64 · Apple M6（16 GB 统一内存）**，Python 3.12，**`tencent/WePocketModel1.0-2B-MLX`**（BF16，revision `e414eab36749b8a8592e6a5122d0f26a4585af9f`），`mlx==0.32.4`、`mlx-vlm==0.8.1`、`transformers==5.24.1`、`Pillow==12.3.0`，默认 `--gate-threshold 0.15`。

按维护者在 Issue #28 中的评审建议，下表将 **Choice 分类准确率（仅统计进入 Choice 的门控样本，排除提前退出样本）** 与 **整体 Triage 准确率（包含提前退出样本）** 分开统计：

| 评测集与策略 | 乱序 `E-slot` 配对 | 二元门控（`noul >= 0.15`） | Choice 分类准确率 *（排除早退）* | 整体 Triage 准确率 *（含早退）* | 全链路总耗时 |
| --- | :---: | :---: | :---: | :---: | :---: |
| **当前 7 组套件 · 多 ROI（`max_regions=2`）** | **7 / 7（100%）** | 6 / 7（85.7%） | **5 / 5（100.0%）** *（6/6 门控 ROI）* | **6 / 7（85.7%）** | **`41.60 s`** *（加载 `1.11 s`）* |
| 原 6 组基线 · 单 ROI（`max_regions=1`） | 6 / 6（100%） | 6 / 6（100%） | **4 / 5（80.0%）** | **5 / 6（83.3%）** | `48.51 s` *（加载 `1.23 s`）* |

在 7 组多 ROI 实测中（单实例常驻复用 `40` 次）：Stage 1 `embed` 共 `6.29 s`（`14` 次，约 `0.45 s`/图），Stage 2 零解码 `J-slot` 共 `3.82 s`（`22` 次，约 `0.17 s`/次），Stage 3 视觉 `generate` 共 `29.91 s`（`5` 份报告；良性页早退耗时 `0.000 s`）。

### 第 7 组空间分离多缺陷消融（`multi_region_header_and_cta`）

`screen_p2.png → screen_v8.png` 同时包含**两处空间不相邻的缺陷**——顶栏左侧模板泄露 `{{ORG_TITLE_ERR}}` 与底部右侧 `Confirm Order` 主按钮截断，中间约 70% 内容完全一致：

| 策略 | 提取 ROI 数 | 顶栏缺陷（`{{ORG_TITLE_ERR}}`） | 底部按钮缺陷（`Confirm Order`） | 耗时 |
| --- | :---: | --- | --- | :---: |
| **`--single-roi`（`max_regions=1`）** | 1（`[514, 460, 960, 640]`） | **漏检** *（未落入单裁剪框）* | 检出：`noul=0.623`，`layout_overlap_or_clipping`，`P0 · BLOCK` ✅ | `8.35 s` |
| **默认多 ROI（`max_regions=2`）** | 2（`[514, 460, 960, 640]` + `[12, 0, 372, 180]`） | **检出**：`noul=0.424`，`wrong_state_or_copy`，`P2` ✅ | **检出**：`noul=0.593`，`layout_overlap_or_clipping`，`P0 · BLOCK` ✅ | *（含于 7 组全链路）* |

### 7 组样例逐项实测表（多 ROI 实测）

| 用例（乱序基线 → 候选） | `E-slot` `1024d` | ROI 数 | `noul`（最大） | 零解码早退 | `choice` 分类（预期） | `score` / 发布建议 | `generate` |
| --- | :---: | :---: | :---: | :---: | --- | :---: | :---: |
| `analytics_chart_missing`（`screen_b4 → screen_n6`） | `0.9995` ✅ | 1 | `0.962` | 否 | `missing_or_broken_component`（`99.3%`）✅ | `P1 · BLOCK` ✅ | `6.50 s` |
| `multi_region_header_and_cta`（`screen_p2 → screen_v8`） | `0.9923` ✅ | **2** | `0.593` | 否 | ROI #1 `layout_overlap_or_clipping` ✅ + ROI #2 `wrong_state_or_copy` ✅ | `P0 · BLOCK` ✅ | `6.55 s` |
| `pricing_wrong_currency_copy`（`screen_f5 → screen_r9`） | `0.9997` ✅ | 1 | `0.521` | 否 | `wrong_state_or_copy`（`96.5%`）✅ | `P1 · BLOCK` ✅ | `7.00 s` |
| `checkout_cta_clipped`（`screen_k7 → screen_c3`） | `0.9992` ✅ | 1 | `0.425` | 否 | `layout_overlap_or_clipping` ✅ | `P2 · HOLD`（预期 `P0`） | `5.36 s` |
| `profile_header_overlap`（`screen_m1 → screen_g4`） | `0.9985` ✅ | 1 | `0.305` | 否 | `layout_overlap_or_clipping` ✅ | `P2 · HOLD`（预期 `P1`） | `4.50 s` |
| `dark_mode_low_contrast`（`screen_q8 → screen_a2`） | `0.9989` ✅ | 2 | `0.128` | 是 *（漏报）* | *低于 `0.15` 跳过*（单 ROI 下为 `0.169` 检出） | `P3 · PASS`（预期 `P1`） | `0.00 s` |
| `home_feed_dynamic_time_pass`（`screen_d9 → screen_j5`） | `0.9997` ✅ | 2 | `0.083` | **是** ✅ | *门控跳过* ✅ | `P3 · PASS` ✅ | **`0.00 s`** ✅ |

## 已知局限性

- **大面积微弱暗色对比度缺陷在多 ROI 下的权衡（`dark_mode_low_contrast`）**：当仅次级灰色正文跨多卡片变暗时，拆分为 2 个较小 ROI 会使最高 `noul` 从单 ROI 的 `0.169` 降至 `0.128`，在默认 `0.15` 阈值下提前退出（将 `--gate-threshold` 调至 `0.12` 可检出，同时仍对 `home_feed_dynamic_time_pass` 的 `0.083` 保持零解码早退）。
- **多 ROI 报告覆盖与严重度偏保守**：在 `multi_region_header_and_cta` 上，`J-slot` 准确检出并分类了两处缺陷，但 2B 模型在 220 token 预算内的 `generate` 报告更聚焦于高严重度的底部按钮截断；此外 `checkout_cta_clipped` 与 `profile_header_overlap` 的 `score` 仍偏保守（`P2`）。
- **其他后端实测范围**：`--backend transformers`（`UniModelTransformers`）、`--backend gguf`（`UniModelGGUF`）、`--mlx-quantize-bits 4` 与 WePM-4B 已按官方接口接入并通过离线测试，但目前仅完成了 `WePocketModel1.0-2B-MLX`（BF16）真机端到端基准。

## 离线测试验证

```bash
python3 -m unittest discover -s demos/ui-regression-triage/tests -p 'test_*.py' -v
PYTHONPATH=inference python3 -m unittest inference/test_runtime_contracts.py -v
bash -n demos/ui-regression-triage/run.sh
```

## 许可与素材声明

Demo 代码遵循仓库 [Apache-2.0](../../LICENSE) 许可证。`sample_screens/` 下 14 张样例截图（7 组）均为原创 Pillow 程序化渲染的 UI 夹具，在 [`sample_screens/manifest.json`](sample_screens/manifest.json) 中标记为 `CC0-1.0`；系统字体仅做栅格渲染、不随仓库再分发。WePocketModel 权重与运行时遵循其上游条款。
