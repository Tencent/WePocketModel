<h1 align="center">AirGapDocRAG：WePocketModel 端侧多模态文档检索引擎</h1>

<p align="center"><sub>中文 · <a href="README.md">English</a></sub></p>

**AirGapDocRAG** 是一个**零额外第三方 Web/向量库依赖、单模型常驻内存**的端侧多模态文档检索引擎，完全基于 **WePocketModel（WePM）** 统一视觉语言主干构建，已在 **Linux NVIDIA CUDA（Transformers）** 与 **macOS Apple Silicon（MLX，零 PyTorch）** 双端完成实机验证。

<div align="center">
  <img src="docs/demo-grounded-qa.jpg" alt="内网拓扑图离线检索问答与同屏原图核验" width="760">
  <p><sub>图解溯源问答：直接看图解析内网拓扑，正文内嵌可点击 <code>[Page 2]</code> 标签联动右侧可拖拽高清原图，同步展示单模型 J-slot 核对得分（<code>91.7%</code>）、路由结果（<code>单页直答 · L2 充分</code>）与 MGVB 压缩率（<code>-53%</code>），总耗时 <code>4.416s</code>。</sub></p>
  <img src="docs/demo-abstain-guard.jpg" alt="无依据查询触发 J-slot 自动扩窗与零解码熔断拒答" width="760">
  <p><sub>防幻觉零解码拒答：针对文档库中不存在的问题，自动扩窗复核 8 页候选（最高相关性仅 <code>0.5%</code>），由 J-slot 在进入解码前直接熔断拒答，生成耗时 <code>0.0s</code>（总耗时 <code>3.211s</code>）。</sub></p>
  <img src="docs/demo-screenshot-lookup.jpg" alt="局部截图反查所属 PPTX 文件名与具体页码" width="760">
  <p><sub>局部截图反查原件：拖入裁掉标题与页码的拓扑局部截图，<code>0.169s</code> 精准定位源 PPTX 文件名与第 <code>2/3</code> 页（视觉相似度 <code>99.6%</code>），下方支持直接执行双页版本差异对比。</sub></p>
</div>

## 为什么选择 WePocketModel：单模型核心机制详解

在端侧搭建一套能真正读懂**复杂价格表、网络拓扑图、柱状图与红章合同**的离线文档 RAG，传统做法通常需要串联 **4 套独立模型**（OCR 引擎 + 视觉 Embedding + Cross-Encoder 精排 + VLM 生成），不仅显存占用动辄十几到数十 GB，且跨模型调度与维护链路极重。

**WePocketModel（`WePocketModel1.0-2B`）以仅约 4.5 GB 的紧凑体量原生统一了「表征、决策、生成」三大核心能力**，非常契合端侧高密度文档检索与防幻觉核验场景：

1. **单模型三合一常驻，彻底告别多模型拼接**：
   只需加载一份 2B 权重常驻内存，即可在同一个视觉编码器与语言主干上无缝复用 `E-slot`（多模态向量）、`J-slot`（结构化决策）与视觉问答生成，显存占用低、零切换开销。
2. **原生 MGVB（多粒度视觉瓶颈）高压缩且保细节**：
   面对高分辨率中文幻灯片（`1440×810`）与英文图表页（`1280×720`），WePM 内置的 MGVB 机制将每页 `880–992` 个原生视觉 Token 稳定压缩至 **`512` 个紧凑 Token（压缩率 `-41.8% ~ -54.5%`）**；同时清晰保留表格单价、角落网段 IP（如 `10.88.10.10`）、红章文字与图例数字，无需外挂 OCR 即可直接像素级精准作答。
3. **原生 `J-slot` 免解码直出决策头（`noul` / `choice` / `score`）**：
   相比传统大模型依赖 Prompt 拼装 JSON、需要自回归解码数十个不稳定 Token，WePM 的 `J-slot` 专用决策头只需**单次前向（`0 token` 解码）**即可输出经过校准的概率分布，在本项目中一举承担了三大关键职责：
   - **`noul`（跨编码器视觉精排与门控）**：逐页看图核对相关性，精准提拔被初筛排在后面的小字页（`初筛 #N -> 精排 #1`），无达标页时直接短路早退；
   - **`choice`（多页执行路由 + 入库自动贴标）**：自动决策单页直答、跨页综合对比或拒答；同时在用户上传新 PDF/PPTX 时自动完成页面语义分类贴标（`价格配置表` / `网络拓扑图` / `数据统计图` / `条款与制度` / `排期计划表`）；
   - **`score`（4 档证据充分度评分）**：在进入生成前完成 `L0–L3` 证据审计，遇到文档库无依据的问题直接触发 **0.0s 零解码拒答**，从根源遏制幻觉。
4. **MRL 弹性维度向量（`E-slot`）+ 高质量跨平台官方运行时**：
   `1024` 维 MRL 向量既支持每页 5 区域重叠分块检索（结合原生文本 BM25 RRF 融合，彻底消除角落小字稀释），又让局部裁剪截图在 **`0.169s` 内以 `99.6%` 相似度精准定位原件 PPTX/PDF 与页码**；配合官方维护的 `Transformers` 与 Apple Silicon `MLX` 运行时，同一份 2B 架构在 Linux NVIDIA GPU 与 18 GB Apple M3 Pro 笔记本（冷启动 `4.80s` / 热启动 `1.62s`）上均能稳定落地。

### 单模型全链路工作流

```text
本地 PDF / PPTX / DOCX / 幻灯片图像
   │
   ├─► 阶段 1 · E-slot 多区域视觉索引（5 视图/页 · 1024d MRL）+ 原生文本 BM25 RRF 融合
   │      └─► 复用同一向量空间实现 0.17s 局部截图反查原件文件名与页码
   │
   ├─► 阶段 2 · J-slot 免解码核对与路由（0 token 解码）
   │      ├─► noul:   逐页视觉精排纠错 + 未命中时自动扩窗复核
   │      ├─► choice: 单页直答 / 跨页对比路由（+ 上传入库自动分类贴标）
   │      └─► score:  L0–L3 证据充分度评估 ──► 无依据时直接短路拒答（生成 0.0s）
   │
   └─► 阶段 3 · 共享主干多图交错视觉生成（叠加 MGVB 压缩）
          └─► 输出带可点击 [Page N] 标签的溯源回答、V1/V2 版本差异对比、复杂表格转 Markdown
```

## 已验证权重、硬件与网络说明

| 权重版本 | 运行时 | 权重体积 | 已验证硬件与系统 | 验证状态 |
| --- | --- | --- | --- | --- |
| [`tencent/WePocketModel1.0-2B`](https://huggingface.co/tencent/WePocketModel1.0-2B) | `UniModelTransformers` (BF16) | 约 4.5 GB | Ubuntu Linux (aarch64)、NVIDIA GB10（121 GiB 统一内存，CUDA 13.0）、Python 3.12.3、PyTorch `2.10.0+cu130` | **已实测通过** |
| [`tencent/WePocketModel1.0-2B-MLX`](https://huggingface.co/tencent/WePocketModel1.0-2B-MLX) | `WePMRuntime` (MLX BF16，零 PyTorch) | 约 4.5 GB | macOS 26.6.2、Apple M3 Pro（11 核 CPU / 14 核 GPU，18 GB 统一内存）、Python 3.13.4、`mlx 0.32.4` | **已实测通过** |
| `WePocketModel1.0-4B` / CPU `GGUF` / MLX `int4` | `UniModelTransformers` / `UniModelGGUF` / `--mlx-quantize-bits 4` | 约 3–8.5 GB | 本次提交未在实机单独完成基准测试 | 已在 `wepm_backend.py` 接线（未实测） |

- **内存与磁盘**：建议预留约 6 GB 空闲磁盘（存放 2B 权重与本地向量缓存）。运行期 NVIDIA CUDA BF16 约占 5–6 GB 显存；Apple Silicon MLX BF16 实测**物理内存峰值约 9.0 GiB**（建议 16–18 GB 及以上内存运行 BF16）。
- **外部服务与网络依赖**：仅在**首次下载模型权重**时需要访问 Hugging Face（`huggingface.co`）；下载完成后配合 `--local-files-only` 参数即可 **100% 断网离线运行**，推理期无任何外部网络请求。
- **依赖项**：无额外 Web 框架或向量库依赖，仅用 Python 标准库 + NumPy + Pillow + 官方运行时（Linux/CUDA 复用根目录 [`inference/requirements.txt`](../../inference/requirements.txt)，macOS MLX 使用权重目录自带 `requirements.txt`）。

## 完整安装与运行步骤

以下命令均在仓库根目录（`WePocketModel/`）下执行。

### 第 0 步：克隆仓库与可选 Office/PDF 拆页工具

```bash
git clone https://github.com/Tencent/WePocketModel.git
cd WePocketModel
```

可选——仅当你需要直接在 Web 界面上传 `.pdf`、`.pptx`、`.ppt`、`.docx` 自动拆页时安装（直接运行内置 11 页测试集无需安装）：
- **Ubuntu / Debian：** `sudo apt-get install -y poppler-utils libreoffice-impress libreoffice-writer`
- **macOS (Homebrew)：** `brew install poppler && brew install --cask libreoffice`

---

### 方式一：Linux + NVIDIA GPU（`Transformers` BF16）

**1. 创建 Python 3.10–3.13 虚拟环境并安装 PyTorch 与官方推理依赖：**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip

# 按本机 CUDA 版本安装 PyTorch（示例为 CUDA 12.8，其他版本可参考仓库根 README）
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r inference/requirements.txt
```

**2. 首次下载 `WePocketModel1.0-2B` 模型权重至本地（约 4.5 GB，下载后即可断网运行）：**

```bash
# 如国内拉取 Hugging Face 较慢或触发限流，可先取消下一行注释：
# export HF_ENDPOINT=https://hf-mirror.com
hf download tencent/WePocketModel1.0-2B --local-dir ./checkpoints/WePocketModel1.0-2B
```

**3. 离线启动本地 Web 端侧引擎：**

```bash
python demos/airgap-doc-rag/app.py serve \
  --model ./checkpoints/WePocketModel1.0-2B \
  --local-files-only \
  --port 7860
```

也可直接使用一键脚本启动（自动识别 `./checkpoints/WePocketModel1.0-2B` 与 `.venv`）：

```bash
./demos/airgap-doc-rag/run.sh
```

---

### 方式二：macOS Apple Silicon（`MLX` BF16，无需安装 PyTorch）

**1. 创建独立的 MLX 虚拟环境（与 PyTorch 环境分开）：**

```bash
python3 -m venv .venv-mlx
source .venv-mlx/bin/activate
python -m pip install -U pip huggingface_hub
```

**2. 下载 `WePocketModel1.0-2B-MLX`（内含官方 `runtime/`）并安装其自带依赖：**

```bash
# 如国内拉取较慢，可先设置镜像：
# export HF_ENDPOINT=https://hf-mirror.com
hf download tencent/WePocketModel1.0-2B-MLX --local-dir ./checkpoints/WePocketModel1.0-2B-MLX
python -m pip install -r ./checkpoints/WePocketModel1.0-2B-MLX/requirements.txt
```

**3. 离线启动本地 Web 端侧引擎（`wepm_backend.py` 自动识别 MLX 并启用单线程 Metal 串行队列）：**

```bash
python demos/airgap-doc-rag/app.py serve \
  --model ./checkpoints/WePocketModel1.0-2B-MLX \
  --local-files-only \
  --port 7860
```

或直接执行：

```bash
./demos/airgap-doc-rag/run.sh
```

---

### Web 界面使用说明

浏览器访问 **`http://127.0.0.1:7860`**：
1. **`检索与核验`**：支持直接提问、搜两字短词（`拓扑`、`换屏`）或角落网段 IP（`10.88.10.10`）；推理时实时流式推送阶段进度（`/api/ask-stream`），正文中点击 `[Page N]` 秒切右侧高清原图（支持左右拖拽分栏、`150%` 页内放大与全屏查看），并同步展示 J-slot 精排条与 MGVB 压缩指标。
2. **`截图溯源与对比`**：拖入局部截图（或直接点顶部高亮的「一键试测：拓扑图 / 价格表局部截图」）约 `0.17s` 反查原件 PPTX/PDF 文件名与页码；下方支持任选两页做 V1/V2 版本差异对比。
3. **`单页提取`**：针对任意文档页一键执行「表格转 Markdown」、「提炼规则条款」、「要点摘要」或自定义追问。
4. **本地导入与自动贴标**：拖入 `.pdf` / `.pptx` / `.docx` / 图片（或导入左侧自带的 V2 调价 PPTX 与差旅报销 PDF），后台自动离线拆页、构建 5 区域视觉索引并通过 `J-slot (choice)` 完成页面分类贴标。

---

### 命令行单次提问、双语评测与离线单元测试

```bash
# 1. 命令行单次提问（Apple Silicon Mac 请将 --model 改为 ./checkpoints/WePocketModel1.0-2B-MLX）
python demos/airgap-doc-rag/app.py ask \
  --model ./checkpoints/WePocketModel1.0-2B \
  --local-files-only \
  --query "10.88.10.10"

# 2. 运行内置 9 题中英文评测套件并导出离线交互式 HTML 报告
python demos/airgap-doc-rag/app.py eval \
  --model ./checkpoints/WePocketModel1.0-2B \
  --local-files-only \
  --json-out output/airgap_doc_rag_eval.json \
  --html-out output/airgap_doc_rag_report.html

# 3. 运行离线单元测试（无需 GPU 或模型权重）
python -m unittest discover -s demos/airgap-doc-rag/tests -v
```

#### 最小样例输入与预期终端输出

执行上方单次提问命令（`--query "10.88.10.10"`）后，终端预期输出如下：

```text
[WePM Ready] model=./checkpoints/WePocketModel1.0-2B backend=transformers device=cuda:0 precision=torch.bfloat16 load=25.0s | indexed=11 pages (encoded=0, cached=11, 0.006s)

=== Query Result ===
Query:   10.88.10.10
Route:   single_page_qa | Sufficiency: L2 Sufficient
Stage 1+2a Candidates (Coarse -> J-Slot Rerank):
  - Page 02 [KEEP] #1->#1 | sim=0.69 | noul=0.9672 | 企业内网 AI 助手网络拓扑图
MGVB:    992 -> 512 visual tokens (-48.4%)
Answer:  10.88.10.10 是企业内网 AI 主服务器（主力运行）的 IP 地址，员工经网关 10.10.0.1（443 端口）访问，每晚 02:00 自动备份至备用服务器 10.88.20.20，主服故障后 3 分钟内自动接管 [Page 2]。
```

### 本地缓存与临时数据目录

- **多区域向量缓存**：默认按页面图片 SHA-256 缓存在 `~/.cache/wepm-airgap-doc-rag/`（可用 `--index-cache <目录>` 自定义，删除该目录即可清空重建）。
- 在支持的 MLX 运行时中，单次问答最多同时复用 4 张页图的视觉编码结果。每个提示仍独立完成视觉压缩和模型判断。问答结束即释放特征。
- **上传文档临时文件**：Web 端上传的 PDF/PPTX/图片拆页保存在进程级临时目录，`serve` 退出时自动清理。

> **未实测的可选路径**：`app.py` 同时按官方接口支持 `WePocketModel1.0-4B`、CPU `GGUF`（`--device cpu --gguf-variant q4`）与 `--mlx-quantize-bits 4`，这三项在本次提交中未在实机单独完成完整基准测试。

## 目录结构

```text
demos/airgap-doc-rag/
├── .gitignore
├── README.md                           # 英文说明文档
├── README_zh.md                        # 中文说明文档
├── run.sh                              # 一键启动脚本（自动识别本地权重目录与虚拟环境）
├── app.py                              # 统一 CLI（ask | eval | serve），含加载模型前输入前置校验
├── engine.py                           # 多区域混合检索 + 自适应 J-slot 精排/门控/自动贴标引擎
├── wepm_backend.py                     # 单模型常驻适配层（自动识别 CUDA/CPU Transformers、GGUF 与 Apple MLX）
├── report.py                           # 单文件交互式 HTML 评测报告渲染器
├── server.py                           # 零依赖本地 HTTP 服务（含 `/api/ask-stream` 实时流式阶段推送）
├── docs/                               # README 实机运行效果图（合计约 940 KB）
│   ├── demo-grounded-qa-en.jpg
│   ├── demo-grounded-qa.jpg
│   ├── demo-abstain-guard.jpg
│   └── demo-screenshot-lookup.jpg
├── templates/
│   ├── report.html                     # 离线单文件 HTML 评测报告模板
│   └── workbench.html                  # 3 视图桌面端界面（常驻模型规格栏 + 可拖拽分栏高清预览）
├── sample_docs/                        # 11 页高可读性合成测试集（Apache-2.0，约 1.24 MiB）
├── sample_office_docs/                 # WPS/PowerPoint 兼容上传测试件与裁剪截图（约 574 KiB）
├── sample_queries.json                 # 9 条中英文黄金测试用例
├── scripts/
│   ├── generate_sample_deck.py         # 复现 sample_docs/ 的高可读性幻灯片生成脚本
│   └── generate_sample_office_docs.py  # 生成标准 OOXML .pptx、.pdf 与裁剪图脚本
└── tests/
    ├── test_page_features.py           # MLX 视觉特征复用与请求隔离
    └── test_pipeline.py                # 多视图缓存、流式接口、前置校验与 MLX 识别
```

## 双端实测指标对比（`WePocketModel1.0-2B` BF16）

### 平台总览：NVIDIA GB10（CUDA） vs. Apple M3 Pro（MLX）

| 对比维度 | NVIDIA GB10（CUDA BF16） | Apple M3 Pro 18 GB（MLX BF16） |
| --- | --- | --- |
| **单模型常驻加载** | 约 `25.0s` | **`4.80s`** 冷启动 / **`1.62s`** 二次热启动 |
| **11 页 × 5 视图建库（55 组 1024d）** | `12.1s` 冷 / `<0.01s` 缓存命中 | **`53.1s`** 冷 / **`0.007s`** 缓存命中 |
| **单题端到端总耗时** | `3.2s – 5.3s` | `14.2s – 36.7s`（均值 `20.5s`） |
| **运行期内存/显存占用** | 约 5–6 GiB 显存 | 峰值 **`~9.0 GiB`** 统一内存（权重 4.47 GB） |
| **MGVB 视觉 Token 压缩** | `-41.8% ~ -53.0%` | 完全一致（中文 `-54.5%` / 英文 `-41.8%`） |
| **9 题黄金测试集命中率** | **`9 / 9`**（`gate=0.50`） | **`8 / 9`**（`gate=0.50`，详见下方 `cross_page_compare` 说明） |

### 9 题逐项实测明细

| 测试场景 | GB10 CUDA（`noul` / 耗时） | M3 Pro MLX（`noul` / 耗时） | 实测输出摘要 |
| --- | --- | --- | --- |
| **中1. 三档价格与底价审批表**（P1） | **P1 `98.8%`**（`4.93s`） | **P1 `98.9%`**（`17.53s`） | 专业版 `4,999/4,200 元`、旗舰版 `6,299/5,300 元`，销售+财务总监双签 |
| **中2. 内网拓扑图与故障接管**（P2） | **P2 `91.7%`**（`4.42s`） | **P2 `91.8%`**（`15.91s`） | 禁连外网、经 `10.10.0.1` 网关、`3 分钟内`切备机 |
| **中3. 四大区域销量柱状图**（P3） | **P3 `97.7%`**（`4.33s`） | **P3 `97.7%`**（`16.25s`） | 华东区 `4,800 台（40%）`居首，平均退货率 `2.1%`、旗舰版 `0.8%` |
| **中4. 盖章保修与违约金条款**（P4） | **P4 `95.9%`**（`4.49s`） | **P4 `95.6%`**（`16.99s`） | 保修 `2 年`、换屏 `580 元`、驳回 `30%` 初稿改按 `10%` 封顶 |
| **中5. 中文越界防幻觉拒答** | `abstain` 最高 `0.5%`，解码 `0.0s`（`3.21s`） | `abstain` 最高 `0.18%`，解码 `0.0s`（`14.21s`） | 无依据零解码早退拒答 |
| **英1. 英文图表 KPI 问答**（P6） | **P6 `98.6%`**（`3.26s`） | **P6 `98.5%`**（`36.69s`\*） | 准确读出 `$19.2M` 与 `185 ms`（\*偶发 Metal 路由调度抖动 `17.4s`） |
| **英2. 中搜英跨语言图表**（P9） | **P9 `95.7%`**（`3.9s`） | **P9 `95.4%`**（`21.31s`） | 亚太 APAC 占 `46%`、`68,310 台`、同比 `+34%` |
| **英3. 跨页显存与续航对比**（P7+P10） | **P7+P10** `cross_page_compare`（`5.26s`） | `abstain` — P7 得 `0.4971`（`16.69s`） | PyTorch 与 MLX 的 BF16 微小数值差（差 `0.0029` 未过 `0.50`），`--gate-threshold 0.45` 可复现跨页综合 |
| **英4. 英文越界防幻觉拒答** | `abstain` 最高 `3.8%`，解码 `0.0s` | `abstain` 最高 `3.87%`，解码 `0.0s`（`30.00s`） | 6 页扩窗复核后零解码早退 |

### 扩展工作流实测（NVIDIA GB10 CUDA）

- **短词 / 细粒度角落 IP 检索**：`拓扑` -> P2（`97.5%`）、`10.88.10.10` -> P2（`96.7%`）、`苏晴` -> P5（`#2->#1 ↑1`，`2.67s–3.71s`）。
- **局部截图反查原件（`embed(image)`）**：拖入拓扑图局部裁剪片段，耗时 **`0.169s`** 即以 **`99.6%`** 锁定 `星辰办公本Pro_产品定价与部署手册.pptx · 第 2/3 页`（见图 3）。
- **Office 自动拆页 + `J-slot` 入库自动贴标 + 双页对比**：一键导入 2 页 `双十一调价通知_V2版.pptx` 自动贴标为 **`[价格配置表 / 排期计划表]`**，并与 `Page 1` 准确对比出专业版直降 `300 元`（`4,999 -> 4,699 元`）及底价门槛下调（`50 台 -> 30 台`）。

## 已知限制

- **Apple Silicon MLX 耗时分布**：在 M3 Pro 上端到端耗时主要集中在逐页 J-slot 门控核对（`6.1s–20.9s`），而非向量召回（`0.06s–0.21s`）或生成（`4.0s–6.3s`）；在笔记本端可将 `--top-k` 调为 `2–3` 按比例提速。（当所有候选页均未通过门控时，引擎已直接短路跳过路由与充分度两轮视觉前向。）
- **跨后端 BF16 边界差异**：PyTorch CUDA 与 MLX 的 BF16 计算存在极小数值差，可能导致临界分值页（如 `cross_page_compare` 中 P7 在 MLX 得 `0.4971`）卡在 `0.50` 阈值边缘，调至 `--gate-threshold 0.45` 即可恢复。
- **单次图像上限**：WePM `decide()` 单次最多接收 8 张图像，本工程将单轮多图路由与生成控制在 3–4 张过筛页，单文件拆页上限默认 30 页。
- **密集极小字号扫描件**：建议先裁切区域以适配单页固定 MGVB 视觉 Token 预算。

## 授权说明

`demos/airgap-doc-rag/` 下所有代码、模板、运行截图与程序化生成的测试文档均为原创实现，按本仓库 [Apache License 2.0](../../LICENSE) 公开分发，不含任何第三方版权素材、非公开商业数据、密钥或个人信息。
