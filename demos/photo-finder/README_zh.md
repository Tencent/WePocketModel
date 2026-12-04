<h1 align="center">PhotoFinder：本地图像检索 Demo</h1>

<p align="center"><sub>中文 · <a href="README.md">English</a></sub></p>

本地部署的图像检索 Demo。给定一个图片目录，自动扫描其中所有图像文件，用 WePocketModel 提取图像表征，按 MD5 去重后构建 FAISS 索引。前端左侧展示已入库图片，右侧对话可以用自然语言检索 top-k 相似图片，也可以针对检索结果继续追问。

<div align="center">
  <img src="docs/screenshot-1.jpg" alt="PhotoFinder 检索示例一" width="720">
  <p><sub>检索示例：在 val2017 库中查询「哪些图像出现了滑雪的人」，返回带相似度分数的 top-k 结果</sub></p>
  <img src="docs/screenshot-2.jpg" alt="PhotoFinder 检索示例二" width="720">
  <p><sub>检索示例：查询「哪些图像中有 stop」，召回交通标志图片</sub></p>
  <img src="docs/screenshot-3.jpg" alt="PhotoFinder 检索示例三" width="720">
  <p><sub>检索示例：查询「找 5 张和水果相关的图片」，返回水果图片</sub></p>
</div>

## 使用场景与 WePM 能力

- 检索：用一句话在本地图片库中召回相似图片，向量空间为 WePM 多模态 embedding（L2 归一化，内积等价余弦相似度）
- 生成：模型提取检索关键词，生成结果说明，介绍检索到的图片内容
- 决策：模型判断用户消息是「检索新图」还是「针对已有结果的追问」
- 多能力协同：关键词提取、文本与图像 embedding、图像问答、对话历史复用

## WePM 权重版本

支持 WePM 1.0 的 2B 和 4B 两种规格（MLX 运行时），启动时自动检测已下载的模型。

| 规格 | 仓库 | 权重体积（约） |
| --- | --- | --- |
| 2B | `tencent/WePocketModel1.0-2B-MLX` | 约 4.3GB |
| 4B | `tencent/WePocketModel1.0-4B-MLX` | 约 8.5GB |

模型规格的默认选择规则：

- 本地只下载了一个规格 → 自动使用该规格
- 两个规格都已下载 → 默认使用 4b，也可在页面右上角下拉切换
- 都未下载 → 默认 4b，下载后使用

也可通过环境变量 `PHOTOFINDER_MODEL` 显式指定初始规格：

```bash
PHOTOFINDER_MODEL=2b ./run.sh
```

两个规格都下载后，可在页面右上角的下拉框里随时切换 2B / 4B，切换时自动卸载旧模型并加载新模型。

运行时随模型仓库自带的 `requirements.txt` 安装，包含 `mlx`、`mlx-lm`、`mlx-vlm` 等，当前验证版本见 `model_requirements.txt`。

## 已验证的系统与硬件

- Apple Silicon Mac（M 系列芯片），macOS 14+
- Python 3.12 及以上，已在 Python 3.14 上验证
- 内存建议 24GB 以上；可设置 4-bit 量化把模型常驻内存降到约 4.3GB
- 磁盘约 20GB 空闲（模型约 8.5GB）

## 依赖

应用依赖见 `requirements.txt`（fastapi、uvicorn、faiss-cpu、numpy、pillow、huggingface_hub），
模型运行时代码与依赖在模型下载后从模型仓库自带文件安装，本地镜像见 `model_requirements.txt`。

## 安装与运行

```bash
cd demos/photo-finder
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

下载模型，两种方式任选其一。

方式一：启动服务后在页面右上角点击「模型」按钮下载，进度实时显示在右上角。

方式二：命令行下载：

```bash
.venv/bin/hf download tencent/WePocketModel1.0-4B-MLX \
  --local-dir data/checkpoints/WePocketModel1.0-4B-MLX
```

下载完成后安装模型自带的运行时依赖：

```bash
.venv/bin/pip install -r data/checkpoints/WePocketModel1.0-4B-MLX/requirements.txt
```

启动：

```bash
./run.sh
```

浏览器打开 http://127.0.0.1:8787

## 使用步骤

1. 左侧输入图片目录的绝对路径，点击「扫描」查看文件数量
2. 选择嵌入维度（默认 1024，可选 64/128/256/512/1024/2048），点击「开始建索引」
3. 右上角进度条显示扫描与提取表征进度，完成后左侧网格展示已入库图片
4. 右侧输入一句话，例如「夕阳下的海边沙滩」，模型先提取关键词再召回 top-k 图片
5. 点击任意图片查看大图与相似度分数，也可以追问「第一张图里有什么」

同一目录重复建索引只会处理新增图片；勾选「重建全部」可强制重算。

## 样例数据与预期输出

`samples/` 目录包含 5 张由脚本程序生成的小型样例图，可直接用于验证：

| 样例查询 | 预期召回 |
| --- | --- |
| 夕阳下的海边 | `sunset_beach.jpg` |
| 雪山 | `mountain_snow.jpg` |
| 森林 / 绿色植物 | `green_forest.jpg` |
| 夜晚的城市高楼 | `city_night.jpg` |
| 红色的花 | `red_flower.jpg` |

预期行为：右侧返回回复文字、提取的关键词，以及按相似度排序的 top-k 图片，检索分数为内积相似度，取值约 0 到 1，越高越相似。每张图片的表征提取耗时约 1 到数秒。

## 外部服务与网络依赖

- 模型首次下载需要访问 Hugging Face（huggingface.co 及其 CDN），之后完全本地运行
- 运行时不访问任何网络服务，图片与索引数据均保留在本机

## 数据目录

所有产物都在应用目录下的 `data/` 文件夹中：

```text
data/
├── checkpoints/WePocketModel1.0-4B-MLX/   # 本地模型（含官方运行时代码）
├── libraries/<库id>/                       # 每个项目库的索引与元数据
│   ├── index_1024.faiss                    # FAISS 索引文件
│   ├── embeddings_1024.npy                 # 嵌入矩阵
│   └── embmeta_1024.json                   # 行号到 MD5 的映射
├── thumbs/                                 # 缩略图
└── progress.json                           # 任务进度状态
```

## 配置

环境变量：

- `PHOTOFINDER_DATA_DIR`：数据目录位置，默认 `./data`
- `PHOTOFINDER_MODEL`：模型规格，`2b` 或 `4b`，默认 `4b`
- `PHOTOFINDER_MODEL_REPO`：模型仓库，默认按规格取 `tencent/WePocketModel1.0-4B-MLX` 或 `tencent/WePocketModel1.0-2B-MLX`
- `PHOTOFINDER_QUANTIZE_BITS`：设为 `4` 或 `8` 启用权重量化，默认不量化（bf16）

## 说明与已知限制

- 模型首次加载约需数十秒，之后常驻内存
- 大目录建索引较慢，中途退出可在下次启动后继续（检查点机制）
- 本项目运行在 Apple Silicon 上使用官方 MLX 版模型。若要在 NVIDIA GPU 服务器部署，可改用 `tencent/WePocketModel1.0-4B` 仓库并参考官方 `inference/runtime.py` 的 `UniModelTransformers` 接口调整 `engine.py`

## 授权

本 Demo 代码为原创实现，`samples/` 目录的样例图由脚本程序生成，不含第三方素材，可按与 WePocketModel 仓库 LICENSE 兼容的条款公开分发。
