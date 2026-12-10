<h1 align="center">UI 回归分诊工作台（UI Regression Triage Studio）</h1>

<p align="center"><sub><a href="README.md">English</a> · 简体中文</sub></p>

一个完全离线、零重框架、由**单个常驻 WePocketModel（WePM）实例**驱动的端侧视觉 UI 回归巡检工作台——在同一模型内完整串联 `E-slot` MRL 乱序视觉配对、Diff-ROI 局部聚焦、零解码 `J-slot`（`noul` / `choice` / `score`）缺陷分诊与按需视觉 `Generate` 缺陷报告。

<div align="center">
  <img src="docs/workbench-regression-flagged.jpg" alt="英文界面：Workspace revenue report 图表缺失回归被 WePM MLX 检出" width="780">
  <p><sub>真实回归检出（英文界面）：Apple Silicon MLX 检出营收柱状图缺失（<code>NOUL 0.962</code>、<code>missing_or_broken_component 99.3%</code>、<code>P1 · BLOCK</code>），含 3×3 区域漂移热力叠加与视觉定位报告。</sub></p>
  <img src="docs/workbench-early-exit-pass.jpg" alt="英文界面：Personal daily home feed 良性动态变化触发零解码早退" width="780">
  <p><sub>真·零解码早退（英文界面）：仅状态栏时间（<code>09:41 → 14:28</code>）、日期与未读角标变化，<code>NOUL 0.039 &lt; 0.15</code> 直接放行，跳过 <code>choice</code>、<code>score</code> 与 <code>generate</code>（<code>0.000 s</code> 解码）。</sub></p>
  <img src="docs/workbench-pricing-zh.jpg" alt="中文界面：Workspace subscription plans 模板变量泄露与价格冲突" width="780">
  <p><sub>文案与状态缺陷（中文界面）：精准捕获未渲染模板占位符 <code>{{PLAN_PRICE_ERR}}</code> 与美元/欧元混用（<code>NOUL 0.520</code>、<code>wrong_state_or_copy 96.5%</code>、<code>P1 · BLOCK</code>）。</sub></p>
</div>

## 为什么 WePocketModel 在这里极具优势

发版前的产品界面截图往往涉及未上线设计，无法上传云端 VLM；而传统像素 Diff 遇到时钟、日期、未读角标等动态内容就会频繁误报。用**单个常驻 2B WePM**替代「图像检索 + 分类器 + VLM」三模型拼接，既省内存又保持完整端侧隐私：

1. **Stage 1 · `E-slot` 多粒度 MRL 乱序匹配（`256d` + `1024d`）与 Diff-ROI 聚焦**：即便 `baseline/` 与 `candidate/` 文件名完全打乱（如 `screen_k7.png ↔ screen_c3.png`）也能自动配对并识别新增/缺失页；同时计算 3×3 区域漂移热力图，并提取变化区域的紧凑裁剪对（`[before_roi, after_roi]`），让 WePM 的 MGVB 以原生清晰度看清细微缺陷，而非在两张 99% 相同的整屏图里被稀释。
2. **Stage 2 · 零解码 `J-slot` 三头联合分诊（`noul` → `choice` → `score`）**：
   - **`noul` 回归门控（0 token 解码）**：优先过滤良性动态更新。低于 `--gate-threshold`（默认 `0.15`）的页面直接 `early_exit=True`、`generate_s = 0.0`，跳过后续分类、评级和耗时的自回归生成。
   - **`choice` 分类与 `score` 评级（仅对检出回归运行）**：单次前向输出 5 类缺陷概率分布（`layout_overlap_or_clipping`、`missing_or_broken_component`、`contrast_or_readability`、`wrong_state_or_copy`、`benign_dynamic_change`）和有序发布严重度（`P3` → `P0`）。
3. **Stage 3 · 按需双图视觉 `Generate` 缺陷定位**：仅对检出回归的页面（或工作台手动触发）送入 `BEFORE`/`AFTER` 聚焦区域图与分诊上下文，生成结构化缺陷描述、疑似 CSS/布局根因与修复验证步骤，支持一键导出 Markdown、GitHub Issue 草稿和内嵌全部截图的单文件离线 HTML 报告。

## 快速开始

### 依赖说明

本 Demo 自身 `requirements.txt` 仅需 Pillow（Web 工作台仅用 Python 标准库 `http.server`，零 Node/React/外部数据库依赖）。模型运行时按平台准备即可：

- **Apple Silicon MLX**：按 [`tencent/WePocketModel1.0-2B-MLX`](https://huggingface.co/tencent/WePocketModel1.0-2B-MLX) 官方 `requirements.txt` 安装依赖（`mlx==0.32.4`、`mlx-vlm==0.8.1`、`transformers==5.24.1`、`Pillow==12.3.0` 等）并将权重下载到本地目录。
- **Transformers（CUDA / CPU）** 或 **CPU GGUF**：参考仓库 [`inference/README.md`](../../inference/README.md)。

### 启动命令

在 `demos/ui-regression-triage/` 目录下执行：

```bash
# 1. 不加载模型，快速预检截图解码与目录有效性
./run.sh --check-inputs

# 2. 运行真实 Apple Silicon MLX 6 组巡检并启动本地工作台
./run.sh \
  --model /path/to/WePocketModel1.0-2B-MLX \
  --backend mlx \
  --gate-threshold 0.15 \
  --output output \
  --serve

# 低内存 4-bit 量化选项（适合 16 GB Mac 并行日常办公）
./run.sh \
  --model /path/to/WePocketModel1.0-2B-MLX \
  --backend mlx \
  --mlx-quantize-bits 4 \
  --gate-threshold 0.15 \
  --output output \
  --serve

# 离线视觉回退预览（无需模型权重）
./run.sh --output output --no-generate --serve
```

本 Demo 不自动联网下载权重、不访问任何远端服务、仅监听 `127.0.0.1` 回环地址，生成产物（`output/result.json`、`output/report.md`、`output/issue.md`、`output/report.html`）均已被 `.gitignore` 排除。

## 真机 Apple Silicon MLX 实测结果

端到端实测环境：**macOS arm64 · Apple M6（16 GB 统一内存）**，Python 3.12，**`tencent/WePocketModel1.0-2B-MLX`**（BF16，revision `e414eab36749b8a8592e6a5122d0f26a4585af9f`），`mlx==0.32.4`、`mlx-vlm==0.8.1`、`transformers==5.24.1`、`Pillow==12.3.0`，默认 `--gate-threshold 0.15`：

| 指标 | 实测数据（`WePocketModel1.0-2B-MLX`，BF16） |
| --- | --- |
| 单实例常驻加载 | `1.23 s`（共 `32` 次常驻复用，每次调用后执行 `mx.clear_cache()`） |
| Stage 1 · `E-slot` MRL（`256d`+`1024d`）乱序匹配 | **6 / 6（100%）** 全部准确配对，`6.18 s`（`12` 次嵌入，约 `0.51 s`/图） |
| Stage 2 · `J-slot` 二元回归门控（`noul >= 0.15`） | **6 / 6（100%）**（`5/5` 真缺陷检出，`1/1` 良性页早退） |
| Stage 2 · `J-slot` 零解码总耗时（`16` 次调用） | `5.66 s`（约 `0.35 s`/次，`0` token 解码） |
| Stage 2 · `choice` 细粒度分类准确率 | **5 / 6（83.3%）** |
| Stage 3 · 视觉 `Generate` 缺陷报告（`5` 组标记用例） | `34.76 s`（约 `6.95 s`/份；良性页早退耗时 `0.000 s`） |
| 6 组全链路总墙钟耗时（33 次常驻调用） | **`48.51 s`** |

### Diff-ROI 局部聚焦消融发现

由于基线与候选 UI 截图通常有 98%–99.9% 像素完全相同，直接送两张整屏图给 `noul` 时，5 个真实回归的概率仅 `0.038–0.487`（良性页 `0.088`）。引入 Stage 1 差分 ROI 局部双图裁剪 `[before_roi, after_roi]` 后，5 个真实回归的 `noul` 提升至 **`0.169–0.962`**，而良性动态页反而降至 **`0.039`**，最低回归与良性页拉开 **4.3 倍** 清晰边界。

### 6 组样例逐项实测表（`sample_screens/`）

| 用例（乱序基线 → 候选） | E-slot `1024d` | 像素差异 | `noul` | 零解码早退 | `choice` 分类（预期） | `score` / 发布建议 | `generate` |
| --- | :---: | :---: | :---: | :---: | --- | :---: | :---: |
| `analytics_chart_missing`（`screen_b4 → screen_n6`） | `0.9995` ✅ | `1.29%` | `0.962` | 否 | `missing_or_broken_component`（`99.3%`）✅ | `P1 · BLOCK` ✅ | `8.55 s` |
| `pricing_wrong_currency_copy`（`screen_f5 → screen_r9`） | `0.9997` ✅ | `0.33%` | `0.521` | 否 | `wrong_state_or_copy`（`96.5%`）✅ | `P1 · BLOCK` ✅ | `7.87 s` |
| `checkout_cta_clipped`（`screen_k7 → screen_c3`） | `0.9992` ✅ | `1.77%` | `0.425` | 否 | `layout_overlap_or_clipping` ✅ | `P2 · HOLD`（预期 `P0`） | `6.03 s` |
| `profile_header_overlap`（`screen_m1 → screen_g4`） | `0.9985` ✅ | `0.37%` | `0.305` | 否 | `layout_overlap_or_clipping` ✅ | `P2 · HOLD`（预期 `P1`） | `5.05 s` |
| `dark_mode_low_contrast`（`screen_q8 → screen_a2`） | `0.9989` ✅ | `0.47%` | `0.169` | 否 | `benign_dynamic_change`（预期 `contrast_or_readability`） | `P2 · HOLD`（预期 `P1`） | `7.52 s` |
| `home_feed_dynamic_time_pass`（`screen_d9 → screen_j5`） | `0.9997` ✅ | `0.05%` | `0.039` | **是** ✅ | *门控跳过* ✅ | `P3 · PASS` ✅ | **`0.00 s`** ✅ |

## 已知局限性

- **深色模式次级文字变暗（`dark_mode_low_contrast`）**：`noul` 门控成功检出回归（`0.169 >= 0.15`），但由于主标题与按钮保持高亮、仅次级灰色正文变暗，2B 零样本 `choice` 偏保守归为 `benign_dynamic_change`，`generate` 亦未精准点出对比度问题。
- **严重度偏保守与细节生成边界**：2B 零样本下 `score` 对 `checkout_cta_clipped`、`profile_header_overlap` 给出偏保守的 `P2` 评级（预期 `P0`/`P1`）；`profile_header_overlap` 的生成报告指出了姓名/徽章变化，但未稳定描述徽章与右侧按钮的重叠碰撞。
- **其他后端实测范围**：`--backend transformers`（`UniModelTransformers`）、`--backend gguf`（`UniModelGGUF`）、`--mlx-quantize-bits 4` 与 WePM-4B 已按官方接口接入并通过离线路由测试，但目前仅完成了 `WePocketModel1.0-2B-MLX`（BF16）真机端到端基准。

## 离线测试验证

```bash
python3 -m unittest discover -s demos/ui-regression-triage/tests -p 'test_*.py' -v
PYTHONPATH=inference python3 -m unittest inference/test_runtime_contracts.py -v
bash -n demos/ui-regression-triage/run.sh
```

## 许可与素材声明

Demo 代码遵循仓库 [Apache-2.0](../../LICENSE) 许可证。`sample_screens/` 下 12 张样例截图均为原创 Pillow 程序化渲染的 UI 夹具，在 [`sample_screens/manifest.json`](sample_screens/manifest.json) 中标记为 `CC0-1.0`；系统字体仅做栅格渲染、不随仓库再分发。WePocketModel 权重与运行时遵循其上游条款。
