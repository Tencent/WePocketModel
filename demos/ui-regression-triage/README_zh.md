<h1 align="center">UI 回归分诊工作台（UI Regression Triage Studio）</h1>

<p align="center"><sub><a href="README.md">English</a> · 简体中文</sub></p>

把上个版本和这个版本的截图各放进一个目录，文件名和顺序可以不同。工作台先找出同一页的两张图，再框出变化区域。接入 WePocketModel 后，可以在本地判断哪些变化值得检查，并生成缺陷草稿。

[快速开始](#快速开始) · [配对算法](docs/matching/README_zh.md) · [实测结果](#实测结果) · [离线测试](#离线测试验证)

<div align="center">
  <img src="docs/workbench-multi-roi-flagged.jpg" alt="多区域 UI 回归检出：顶栏模板泄露与底部按钮截断双 ROI 边界框及实际送入 WePM 的裁剪对" width="780">
  <p><sub>同一页有两处缺陷。顶栏露出了模板变量 <code>{{ORG_TITLE_ERR}}</code>，底部 <code>Confirm Order</code> 按钮被截断。下方两组裁图分别送入模型。</sub></p>
</div>

<details>
<summary>再看三个例子，包括一组正常更新</summary>

<div align="center">
  <img src="docs/workbench-regression-flagged.jpg" alt="英文界面：Workspace revenue report 图表缺失回归与真实 ROI 裁剪对" width="780">
  <p><sub>营收图表消失。裁图保留了原图中柱状图所在的区域。</sub></p>
  <img src="docs/workbench-early-exit-pass.jpg" alt="英文界面：Personal daily home feed 良性动态变化触发零解码早退" width="780">
  <p><sub>时间、日期和未读计数变化。模型放行，跳过分类、定级和文本生成。</sub></p>
  <img src="docs/workbench-pricing-zh.jpg" alt="中文界面：Workspace subscription plans 模板变量泄露与真实 ROI 裁剪对" width="780">
  <p><sub>订阅页出现未渲染的 <code>{{PLAN_PRICE_ERR}}</code> 和混用的货币符号。</sub></p>
</div>

</details>

## 快速开始

### 先看配对和差异，无需权重

在仓库根目录执行。预览只依赖 Python 和 Pillow。

```bash
cd demos/ui-regression-triage
python3 -m pip install -r requirements.txt
./run.sh --check-inputs
./run.sh --no-generate --output output/preview
```

打开 `output/preview/report.html`。预检应读到两侧各 7 张图。预览用灰度缩略图配出 6 对，旧版 `screen_k7.png` 和新版 `screen_c3.png` 留在未配对列表中。先检查它们是否属于同一页，再判断是否真的新增或删除了页面。

### 用 2B 模型做完整分诊

在 Apple Silicon 上使用 Python 3.12 环境，从 Demo 目录执行以下命令。将 `MODEL` 指向已下载的 [2B MLX 快照](https://huggingface.co/tencent/WePocketModel1.0-2B-MLX)。若需要下载，可先用 Hugging Face CLI 执行下面的可选命令。

```bash
MODEL=.cache/models/WePocketModel1.0-2B-MLX
# 已有快照可跳过下面两条命令
python3 -m pip install huggingface_hub==2.4.0
hf download tencent/WePocketModel1.0-2B-MLX \
  --revision e414eab36749b8a8592e6a5122d0f26a4585af9f --local-dir "$MODEL"
python3 -m pip install -r "$MODEL/requirements.txt"
./run.sh --model "$MODEL" --backend mlx --output output/full-mlx --serve
```

在浏览器打开终端打印的地址，默认是 `http://127.0.0.1:8765/`。去掉 `--serve` 可在写完报告后退出。加 `--no-generate` 仍会执行模型配对和缺陷判断。`--single-roi` 将每页限制为一个变化区域。其他后端参见 [Transformers 和 GGUF 推理说明](../../inference/README.md)。

### 换成自己的截图

在 Demo 目录下创建以下两个文件夹，放入截图后执行。

```bash
./run.sh --baseline output/inputs/baseline --candidate output/inputs/candidate \
  --model "$MODEL" --backend mlx --no-generate --output output/custom
```

每个目录只扫描第一层，支持 1–80 张 PNG、JPEG、WebP、GIF 或 BMP。每张最多 12 MiB、2,000 万像素，宽高至少各 3 像素。命令行可以读取 Demo 目录外的输入，此时 HTML 会省略外部原图，仍可查看差异裁图。

| 先看什么 | 在哪里看 |
| --- | --- |
| 页面是否配对正确 | `result.json` 中的 `pairs[].match`、`unmatched_baseline`、`unmatched_candidate` |
| 哪个位置发生了变化 | `report.html` 中的框选区域及 `roi_crops/` 下的前后裁图 |
| 哪些问题需要跟进 | `report.md` 摘要和 `issue.md` 本地草稿，程序不会自动发帖 |

分享前请检查截图、裁图和报告内容。JSON 中可能包含本机路径。

## 实测结果

**配对和缺陷检出是两件事。** 同一批 [7 组样例](sample_screens/manifest.json) 中，2B 模型找齐了 7 对截图。随后有 5 对触发缺陷提示，1 对正常更新被放行，另有 1 对低对比度缺陷漏检。

| 运行模式 | 配对数 | 提示复核的页面对 | 生成说明 | 引擎单次耗时 |
| --- | ---: | ---: | ---: | ---: |
| 无模型预览 | 6/7 | 1 | 0 | — |
| 2B MLX，`--no-generate` | 7/7 | 5 | 0 | 10.97 秒 |
| 2B MLX，完整流程 | 7/7 | 5 | 5 | 39.79 秒 |

完整流程只加载一次模型。`E-slot` 提取 14 次嵌入后做一对一配对。每对最多选两个差异区域（ROI）。`J-slot` 对 10 个区域执行 `noul`，其中 6 个达到 `--gate-threshold 0.15`，分别调用 `choice` 和 `score`，共 22 次判断。最后按页面对生成说明。

- **检出和分类**。是否需要复核判对 6/7。触发复核的 5 对分类均正确（6/6 个区域）。把放行也计入，检出和分类合计正确 6/7，未计严重度。
- **漏检与低估**。`dark_mode_low_contrast` 的最高分为 0.128，低于 0.15。结算按钮截断和个人页标题重叠均被评为 P2，样例预期分别为 P0、P1。多处问题可能只在区域结果中列全，复核时请查看每组裁图。
- **使用边界**。`0.70` 是配对相似度下限，与缺陷门槛独立。重复页面、大幅改版或整批内容互换仍可能造成误配或漏配。详见[配对示例、复杂度和验证方法](docs/matching/README_zh.md)。

本次运行环境为 Apple M6（32 GiB 统一内存）、macOS arm64、Python 3.12、2B MLX BF16，使用上面的快照版本和默认多区域配置。结果仅代表这些合成样例。其他后端、`--mlx-quantize-bits 4` 和 4B 未做本次真机对照。

<details>
<summary>历史对照 · 16 GB 设备上的单区域与多区域实验（独立运行）</summary>

端到端实测环境：**macOS arm64 · Apple M6（16 GB 统一内存）**，Python 3.12，**`tencent/WePocketModel1.0-2B-MLX`**（BF16，revision `e414eab36749b8a8592e6a5122d0f26a4585af9f`），`mlx==0.32.4`、`mlx-vlm==0.8.1`、`transformers==5.24.1`、`Pillow==12.3.0`，默认 `--gate-threshold 0.15`。


| 评测集与策略 | 乱序 `E-slot` 配对 | 二元门控（`noul >= 0.15`） | Choice 分类准确率 *（排除早退）* | 整体 Triage 准确率 *（含早退）* | 全链路总耗时 |
| --- | :---: | :---: | :---: | :---: | :---: |
| **7 组套件 · 多 ROI（`max_regions=2`）** | **7 / 7（100%）** | 6 / 7（85.7%） | **5 / 5（100.0%）** *（6/6 门控 ROI）* | **6 / 7（85.7%）** | **`41.60 s`** *（加载 `1.11 s`）* |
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

</details>

## 离线测试验证

从仓库根目录执行。Demo 测试仅需 Pillow。运行时契约测试还需要安装包含 PyTorch 的[推理依赖](../../inference/requirements.txt)。

```bash
python3 -m unittest discover -s demos/ui-regression-triage/tests -p 'test_*.py' -v
PYTHONPATH=inference python3 -m unittest inference/test_runtime_contracts.py -v
bash -n demos/ui-regression-triage/run.sh
```

## 许可与素材声明

Demo 代码遵循仓库 [Apache-2.0](../../LICENSE) 许可证。`sample_screens/` 下 14 张样例截图（7 组）均为原创 Pillow 程序化渲染的 UI 夹具，在 [`sample_screens/manifest.json`](sample_screens/manifest.json) 中标记为 `CC0-1.0`。系统字体仅做栅格渲染、不随仓库再分发。WePocketModel 权重与运行时遵循其上游条款。
