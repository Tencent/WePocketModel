# 朋友圈智能九宫格（Moments Grid）

[English](README.md)

**Moments Grid** 在浏览器里模拟微信朋友圈从选图到发表的流程。旅行或聚会后，从朋友圈右上角的相机进入 **WePM 智能选片**，选入一批照片，写下想分享的主题。WePocketModel（WePM）会帮你合并连拍、挑选照片、安排顺序并生成中文配文。

你可以选择 **9、6、4、3 或 1 张**，也可以选 **自动**，让应用根据可用素材推荐张数。例如，想发一组海边周末的九宫格，可以指定保留 2 张人像、避开日落。想精简成四张时，选择 4 格即可预览 2×2 排版。

点击 **发表** 可在本地模拟时间线上预览动态。要分享到微信，请导出照片包，按编号选图并粘贴配文。

---

## 使用场景与 WePM 能力协同

应用在单个本地 Python 进程中常驻加载一次 WePM 权重，串联协同 WePM 的全部三类原生能力：

| WePM 能力 | 在本 Demo 中的作用 |
| --- | --- |
| **`embed`（1024 维 L2 向量）** | 对经过 EXIF 方向校正的完整画幅、用户主题、避开词及 5 类锚点文本编码；支撑防链式漂移连拍聚类、批次内 min-max 归一化主题打分、显式排除词惩罚、零样本类别初筛，以及供多样性与排布使用的视觉相似度矩阵。 |
| **`decide`（J-slot `choice` + `score`）** | 采用两级漏斗控制串行耗时：仅对零样本 top1/top2 差距 `< 0.03` 的模糊照片调用 `choice` 复核类别；对连拍组代表图调用 0–4 档有序 `score` 打分并计算期望适合度 `qualityScore`。 |
| **`generate`** | 将排布好的最终网格拼为单张长边 `≤ 1500px` 的联系表送入模型，按 4 套文风（松弛日常 / 极简金句 / 旅行记录 / 幽默俏皮）生成 1–2 句中文短配文；通过注入 `avoidText` 与轮换视角提示，减少「换一句」时的重复表达。 |

---

## 界面展示与基础操作指南

桌面宽屏采用**左栏仿微信手机模拟器 + 右栏 WePM 实时推理透视面板**双栏布局（手机/窄屏浏览器访问自动全屏呈现手机界面）。

### 1. 入口页与相机 ActionSheet
打开页面即进入仿微信朋友圈时间线。点击右上角相机图标 `📷` 弹出底部弹窗，点击 **`WePM 智能选片`** 进入选片工作台（也可直接点击右侧 3 个快捷演示场景一键体验）。右上角徽章实时显示当前模型与推理精度（如 `WePocketModel1.0-2B · CUDA BF16`）。

![朋友圈入口与相机弹窗](docs/01_feed_actionsheet.jpg)

### 2. 选片相册与意图配置
在 4 列可滚动正方形相册网格中勾选待选照片（内置 45 张样例，也可点击顶部相册名下拉**导入本地照片**；点击图片本体可放大预览），并在底部配置条填写：
- **主题输入框（上方）**：用自然语言描述本次想发的主题，如 `海边周末，风景为主`、`美食打卡`（下方 3 个快捷胶囊可一键填入），同时驱动向量召回、适合度打分与最终配文。
- **目标格数**：支持 `自动` / `9格` / `6格` / `4格` / `3格` / `1格`（独立优质场景不足时自动提示合适格数，不硬凑糊片）。
- **人像数量（`人像 - 2 +`）**：指定希望包含的人物主体照片张数（`0–9`，纯风景/美食可设为 `0`）。
- **避开词（右下方，选填）**：不想入选的画面元素，支持逗号/顿号/空格分隔多个词（如 `日落`），通过显式惩罚压低或过滤，避免写在主题框里反而召回否定词。

点击绿色 **`智能选片`** 按钮开始通过 SSE 实时推送进度并执行选片（过程中随时可取消）。

![45张可滚动选片与意图配置](docs/02_select_intent.jpg)

### 3. 照片排布与 `Embed` 实时透视
Python 服务会先考虑锁片，再确定能排几格。每组连拍优先选代表图。若张数不足或人像数量不符，可用组内其他清晰、未被排除的照片补足，尽量接近设定的人像数。模型未直接评分的连拍组也会先估算代表图的分数，再按清晰度给组内其他照片估分，避免勾选顺序影响结果。手动锁片优先。没有可用照片时仍会保留一张。

选片采用贪心策略，随后尝试替换一张。只有整组总分提高且最佳排布的相邻重复度不增加，才会接受替换。**选片固定后**，保持锁位和九宫格 C 位不动，比较最多 8! 种排法，使所有横竖相邻照片的重复度之和最小。每对的重复度为余弦相似度，同类再加 0.15。并列时优先选择更接近拍摄时间顺序的排法。
- 支持**拖拽任意未锁定格直接换位**，顶部支持**撤销（Undo）**。
- 右侧 **`Embed` 透视 Tab** 展示连拍分组、组内相似度和整批照片的主题分分布。

![九宫格编辑页与 Embed 实时透视](docs/03_compose_embed.jpg)

### 4. 锁定 C 位、单格定向替换与 `Decide` 评分拆解
点击任意一张入选照片，弹出底部半屏操作抽屉：
- 查看**未裁切原比例大图**、拍摄时间与适合度评分，并支持通过类别下拉框**手动修正照片分类**（即时同步后端）。
- **锁定 / 取消锁定（`锁定此格`）**：固定心仪照片（如 C 位合照），后续拖拽与替换均不会改动。
- **单格定向替换（`换一张`）**：支持 `默认推荐`、`换街景`、`换人像`、`换风景`、`换美食` 或 `同组连拍`，直接复用缓存向量与相似度矩阵返回最多 3 张候选。点选后仅替换当前格。
- 右侧 **`Decide` 透视 Tab** 同步展示当前格的 `0–4` 档位概率柱状图及 4 项候选分拆解（主题分、评分、重复度惩罚、排除惩罚）。

![单格操作抽屉与 Decide 评分拆解](docs/04_slot_drawer_decide.jpg)

### 5. 多文风联系表配文（`Generate`）与顺序发圈包导出
- 点击文风胶囊（`松弛日常` / `极简金句` / `旅行记录` / `幽默俏皮`）或 **`✨ 换一句`** 尝试生成另一版中文短配文；若手动修改过文案，换图后不会静默覆盖，仅给出轻量核对提示。
- 点击底栏 **`导出真实发圈包`**（或右侧 **`导出顺序原图包`**），预览从 `01` 开始、按所选张数编号的参考图，一键复制配文并下载 `WePM-Moments.zip`（内含 按顺序编号的照片（Python 服务会校正 EXIF 方向并输出 JPEG）、`reference.jpg` 与 UTF-8 编码 `caption.txt`，解决微信相册默认按时间倒序导致选图错乱的问题）。
- 右侧 **`Generate` 透视 Tab** 展示当前排布的联系表及配文生成耗时。

![发圈包导出与 Generate 联系表透视](docs/05_export_generate.jpg)

### 6. 一键发表闭环预览
点击右上角的 **发表**，所选照片和配文会置顶显示在本地模拟的朋友圈时间线上。点击照片可浏览原图，也可以模拟点赞和评论。

![发表后置顶的朋友圈时间线](docs/06_published_feed.jpg)

---

## 环境依赖与安装

- **Python 版本**：3.10–3.13
- **依赖说明**：直接复用仓库根目录 [`inference/requirements.txt`](../../inference/requirements.txt)（`torch`、`transformers`、`Pillow`、`pillow-heif`、`numpy`、`safetensors`），**无需安装任何额外第三方 Web 框架**（HTTP/SSE 服务端、multipart 解析与 ZIP 打包均基于 Python 标准库实现）。
- **离线与隐私**：权重就绪后加 `--local-files-only` 可完全断网离线运行，不调用任何外部 API 或云服务；默认仅监听 `127.0.0.1`，用户上传照片存放在临时目录，按 TTL 及进程退出自动清理。

如尚未安装仓库推理依赖，请在仓库根目录执行：

```bash
pip install -r inference/requirements.txt
```

---

## 运行步骤

以下命令均在**仓库根目录**下执行：

### 方式一：真实 WePM Transformers 权重（本地离线推荐）

```bash
# 自动识别 CUDA (BF16)，无 GPU 自动回退 CPU (FP32)
python demos/moments-grid/app.py \
  --model checkpoints/WePocketModel1.0-2B \
  --device auto \
  --local-files-only \
  --port 8000
```

也可将 `--model` 替换为 `checkpoints/WePocketModel1.0-4B`，或去掉 `--local-files-only` 直接传入 Hugging Face 仓库 ID（如 `tencent/WePocketModel1.0-2B`）。

### 方式二：CPU GGUF 量化权重（检测 `bundle.json` 自动选用）

```bash
python demos/moments-grid/app.py \
  --model checkpoints/WePocketModel1.0-2B-GGUF \
  --device cpu \
  --gguf-variant q4 \
  --threads 8 \
  --host 0.0.0.0 \
  --port 8000
```

*（设置 `--host 0.0.0.0` 后，同一局域网下的手机浏览器可直接访问体验全屏移动端界面。）*

### 方式三：零权重 `--mock` 模式（秒启体验与接口联调）

```bash
python demos/moments-grid/app.py --mock --port 8000
```

启动任一模式后，打开 [本地演示](http://127.0.0.1:8000/)。`--mock` 使用 Python 模拟后端，仍会经过 HTTP 和 SSE 接口。打开 [浏览器 Mock](http://127.0.0.1:8000/?mode=mock) 可在浏览器内模拟选片，跳过后端推理请求。

### CLI 启动参数一览

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model` | `tencent/WePocketModel1.0-2B` | 本地权重目录、GGUF 目录（含 `bundle.json`）或 HF 仓库 ID |
| `--device` | `auto` | `auto`（优先 CUDA BF16，否则 CPU FP32）、`cuda` 或 `cpu` |
| `--gguf-variant` | `q4` | GGUF 语言权重精度（`q4` / `bf16`） |
| `--threads` | `8` | CPU 推理线程数 |
| `--local-files-only` | `false` | 严格离线加载本地权重 |
| `--trust-model-code` | `false` | 执行权重目录内的 `runtime_sources/` 代码 |
| `--mock` | `false` | 启用零权重确定性 `MockBackend` |
| `--no-cache` | `false` | 关闭内存与 `.cache/` 磁盘二级缓存 |
| `--host` | `127.0.0.1` | 绑定地址（局域网手机访问改为 `0.0.0.0`） |
| `--port` | `8000` | 服务端口 |
| `--sample-dir` | `demos/moments-grid/sample_photos` | 内置样例目录（需含 `manifest.json`） |

---

## 实测环境、样例输入与预期输出

已验证运行环境：**Windows + NVIDIA GeForce RTX 5080（16 GiB VRAM）**、**Python 3.12.15**、**PyTorch 2.10.0+cu128**、权重 **`WePocketModel1.0-2B`**（`CUDA BF16`，离线加载）。

### 样例输入
- **内置样例集**：`demos/moments-grid/sample_photos/` 共 45 张脱敏照片与 `manifest.json`（涵盖海岸风景、人像、街景、美食、动物、夜景/极光、3 组连拍、2 张日落干扰图及 1 张模糊废片）。
- **典型请求**：主题 `海边周末，风景为主`、避开词 `日落`、目标 `9` 格、人像 `2` 张、文风 `casual`、地点 `青岛 · 小麦岛`。

### 实测耗时与输出（`--no-cache` 冷推理，24 张海边子集）

| 阶段 / 接口 | 实测耗时 | 实测输出摘要 |
| --- | --- | --- |
| 模型加载（`WePocketModel1.0-2B`） | 冷启 `21.56 s` / 热缓存 `9.52 s` | `CUDA BF16`，可用显存 `14.63/15.92 GiB` |
| 完整选片（`POST /api/curate` + SSE） | **`6.88 s`** | 实时推送 44 条 SSE 进度事件，`0` 告警 |
| ↳ `embed`（24 图 + 7 文本） | `4.20 s` | 精准折叠 24 → 16 组独立场景（全部 3 组连拍准确聚类） |
| ↳ `decide`（16 张代表图） | `1.45 s` | 准确选出 2 张人像，避开 2 张日落（排除惩罚 `0.935` / `1.000`），过滤模糊图（清晰度 `0.186`），自动将海边灯塔置入 C 位 |
| ↳ `generate`（3×3 联系表配文） | `1.14 s` | `周末去青岛小麦岛，海风很温柔，阳光很好，和闺蜜在海边吹着风，拍了好多照片。` |
| 单格定向替换（`/api/slot/candidates`） | **`15.0 ms`** | 直接复用缓存向量与相似度矩阵，零模型推理 |
| 防重复「换一句」（传 `avoidText`） | `1.14 s` | `阳光把海风揉成碎金，铺在青石巷和船头。 小麦岛的风，是海与光私藏的温柔。` |
| 切换 `minimal` 无地点配文 | `0.75 s` | `海风把日子吹成糖，把心情吹成海。`（不编造未提供地名） |
| ZIP 发圈包导出（`/api/export`） | **`78.0 ms`** | `1.14 MB` ZIP，含 `01_*.jpg … 09_*.jpg`、`reference.jpg`、`caption.txt` |

默认缓存会复用已编码的照片。同一模型、照片和主题下可复用适合度评分。更换主题后，系统会按新主题查找缓存或重新打分。

---

## 自动化测试与样例脱敏工具

单元测试和 `--mock` 服务集成测试均无需模型权重，覆盖五种格数的独立穷举对照。

```bash
python -m unittest discover -s demos/moments-grid/tests -v
```

校验或用自己的外拍照片制作脱敏样例集（自动 `exif_transpose`、长边缩放 `≤ 1200px`、彻底清除 GPS/设备 EXIF 并校验总大小）：

```bash
# 校验现有 sample_photos/
python demos/moments-grid/scripts/prepare_samples.py --check demos/moments-grid/sample_photos

# 将自有或已获授权的照片写入单独的空目录。脚本会清除输出目录中已有的 JPG。
# 分享前请核对新清单中的来源和授权信息。
python demos/moments-grid/scripts/prepare_samples.py --input-dir /path/to/raw_photos --output-dir /path/to/empty_sample_dir
```

---

## 目录结构

```text
demos/moments-grid/
├── README.md / README_zh.md   # 中英文说明文档
├── app.py                     # CLI 入口与标准库 HTTP/SSE 服务
├── wepm_backend.py            # Transformers / GGUF / Mock / MLX(预留) 适配层
├── media.py                   # EXIF 方向校正、清晰度估计、缩略图与联系表拼接
├── pipeline.py                # 连拍聚类、两级漏斗、约束选片、精确排布与配文
├── cache_store.py             # 内存 + .cache/ 磁盘二级缓存与临时会话管理
├── export_pack.py             # 01–09 顺序原图 + 参考图 + 文案 ZIP 打包
├── scripts/prepare_samples.py # 样例缩放、EXIF 脱敏与体检脚本
├── sample_photos/             # 内置 45 张脱敏样例与 manifest.json
├── web/                       # 零构建原生 ES Module 前端
├── docs/                      # 文档演示截图
└── tests/                     # 管线、媒体导出与 --mock 服务自动化测试
```

---

## 已知限制

- **不做人脸身份识别**：人像配额按「以人物为主体的照片」统计；如需确保包含特定合照或本人照片，点击对应格手动锁定即可。
- **单请求串行推理**：`WePMRuntime` 当前为 `batch_size=1` 并通过全局互斥锁串行执行；大相册在纯 CPU FP32 下耗时较长（推荐使用 CUDA、GGUF，并保持默认 `.cache/` 开启）。
- **浏览器直发限制**：桌面/移动浏览器无法直接拉起微信原生多图发圈界面，因此通过按序编号的照片 ZIP 包 + 编号参考图 + 一键复制文案提供稳定可靠的发布闭环。

---

## 授权说明与素材来源

- **代码与文档**：遵循本仓库 [Apache-2.0 许可证](../../LICENSE)。
- **内置样例图片（`sample_photos/`）**：全部图片均已缩放并彻底清除 EXIF/GPS 隐私信息，逐张出处与许可记录在 [`sample_photos/manifest.json`](sample_photos/manifest.json)：
  - **`01`–`36`**（源自 `web/travel.jpg` 与 `web/life.jpg`，OpenAI ImageGen 生成）：**Apache-2.0**。
  - **`37`–`45`**（Wikimedia Commons 公开摄影作品）：**CC0-1.0**（公共领域奉献）：
    - `37_elephant.jpg` — Swethasakthivel（[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Elephant_animal.jpg)）
    - `38_red_panda.jpg` — Mathias Appel（[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Red_Panda_(24685085159).jpg)）
    - `39_hot_air_balloons.jpg` — Bonnie Moreland（[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Hot_Air_Balloon_over_Lake.jpg)）
    - `40_tulip_field.jpg` — Alabama Extension（[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Field_of_yellow_and_pink_tulips_in_bloom.jpg)）
    - `41_waterfall_iceland.jpg` — Netha Hussain（[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Reykjafoss_Waterfall,_Iceland_01.jpg)）
    - `42_steam_locomotive.jpg` — Tuskönils（[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:FE_Steam_locomotive_no_18,_Ecuador,_2016.jpg)）
    - `43_sushi_platter.jpg` — Mojmir Churavy（[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Sushi_Plate_in_Organic_Sushi_Prague_4.jpg)）
    - `44_windmills_netherlands.jpg` — Alf van Beem（[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Dutch_windmill_at_Kinderdijk_pic26.JPG)）
    - `45_northern_lights_norway.jpg` — Sebastian Kowalski（[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Northern_Lights_at_Lauklines_Norway.jpg)）
