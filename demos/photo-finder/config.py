"""PhotoFinder 全局配置。"""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "photofinder"
APP_DIR = Path(__file__).resolve().parent

# 所有应用数据都保存在应用名称下的 data 目录中，可用环境变量改到别处。
DATA_DIR = Path(os.environ.get("PHOTOFINDER_DATA_DIR", str(APP_DIR / "data"))).resolve()

# WePM 模型：Apple Silicon 使用官方 MLX 版本（无需 PyTorch）。
# 支持 2B / 4B 两种规格，可通过环境变量 PHOTOFINDER_MODEL 指定初始规格，
# 也可在运行中通过 /api/model/switch 接口切换。
# 每个规格有独立的仓库名与本地目录名。
MODEL_SPECS = {
    "2b": {
        "repo": "tencent/WePocketModel1.0-2B-MLX",
        "dirname": "WePocketModel1.0-2B-MLX",
    },
    "4b": {
        "repo": "tencent/WePocketModel1.0-4B-MLX",
        "dirname": "WePocketModel1.0-4B-MLX",
    },
}

def model_spec(size: str) -> dict:
    """返回某规格的仓库名与本地目录名。"""
    if size not in MODEL_SPECS:
        raise ValueError(f"未知模型规格：{size!r}")
    return MODEL_SPECS[size]


def is_size_downloaded(size: str) -> bool:
    """判断某规格的模型是否已下载完整（基于本地目录 + 权重分片）。"""
    import json

    model_dir = DATA_DIR / "checkpoints" / model_spec(size)["dirname"]
    runtime_dir = model_dir / "runtime"
    if not model_dir.is_dir() or not (runtime_dir / "wepm_mlx").is_dir():
        return False
    idx_file = model_dir / "model.safetensors.index.json"
    if not idx_file.is_file():
        return False
    try:
        data = json.loads(idx_file.read_text(encoding="utf-8"))
        shards = {model_dir / name for name in data.get("weight_map", {}).values()}
        return bool(shards) and all(p.is_file() for p in shards)
    except (OSError, ValueError):
        return False


def _detect_initial_model_size() -> str:
    """自动决定初始模型规格。

    优先级：
    1. 环境变量 PHOTOFINDER_MODEL 显式指定（合法值直接采用）。
    2. 本地只下载了一个规格 → 自动用那一个。
    3. 两个都下载或都没下载 → 默认 4b。
    """
    env = os.environ.get("PHOTOFINDER_MODEL", "").strip().lower()
    if env:
        if env not in MODEL_SPECS:
            raise ValueError(
                f"PHOTOFINDER_MODEL 必须是 {' / '.join(MODEL_SPECS)} 之一，实际为 {env!r}"
            )
        return env

    downloaded = [size for size in MODEL_SPECS if is_size_downloaded(size)]
    if len(downloaded) == 1:
        return downloaded[0]
    return "4b"


# 当前模型规格（运行时可被 switch_model_size 修改）。
CURRENT_MODEL_SIZE = _detect_initial_model_size()


def current_model_size() -> str:
    """返回当前模型规格（2b 或 4b）。"""
    return CURRENT_MODEL_SIZE


def switch_model_size(size: str) -> None:
    """运行时切换模型规格（调用方需先卸载旧模型再重新加载）。"""
    global CURRENT_MODEL_SIZE
    if size not in MODEL_SPECS:
        raise ValueError(f"未知模型规格：{size!r}")
    CURRENT_MODEL_SIZE = size


def current_model_repo() -> str:
    """返回当前规格对应的仓库名，允许 PHOTOFINDER_MODEL_REPO 覆盖。"""
    override = os.environ.get("PHOTOFINDER_MODEL_REPO", "").strip()
    if override:
        return override
    return model_spec(CURRENT_MODEL_SIZE)["repo"]


def current_model_dir() -> Path:
    """返回当前规格对应的本地模型目录。"""
    return DATA_DIR / "checkpoints" / model_spec(CURRENT_MODEL_SIZE)["dirname"]


def current_runtime_dir() -> Path:
    """返回当前规格模型自带的运行时目录。"""
    return current_model_dir() / "runtime"


# 兼容旧代码的别名：默认指向当前规格。
MODEL_SIZE = CURRENT_MODEL_SIZE
MODEL_REPO = current_model_repo()
MODEL_DIR = current_model_dir()
RUNTIME_DIR = current_runtime_dir()

INDEX_DIR = DATA_DIR / "index"
THUMB_DIR = DATA_DIR / "thumbs"
PROGRESS_FILE = DATA_DIR / "progress.json"

DEFAULT_EMB_DIM = 1024
ALLOWED_DIMS = (64, 128, 256, 512, 1024, 2048)
DEFAULT_TOP_K = 5
MAX_TOP_K = 200

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic", ".heif",
}

THUMB_SIZE = (320, 320)
CHECKPOINT_EVERY = 10

# 4-bit 量化可把内存占用降到约 4.3GB，默认 bf16（约 9GB）。
_quantize = os.environ.get("PHOTOFINDER_QUANTIZE_BITS", "").strip()
QUANTIZE_BITS = int(_quantize) if _quantize else None

# 图像侧 embedding 的引导文本，与官方示例的做法一致（图在前、文在后）。
IMG_EMBED_PROMPT = "Describe the key visual features of this image in a few words."

KEYWORD_PROMPT_TEMPLATE = (
    "Extract the key visual search keywords from the query below. "
    "Reply with keywords only, separated by spaces, without any explanation.\n"
    "Query: {query}"
)

REPLY_PROMPT_TEMPLATE = (
    "You are PhotoFinder, a local photo retrieval assistant.\n"
    "The user searched: {query}\n"
    "Top matching image filenames: {names}\n"
    "Briefly tell the user what you found, in the same language as the query."
)

INTENT_PROMPT_TEMPLATE = (
    "判断用户这条消息的意图：\n"
    "- 如果用户想搜索、查找或检索图片，回复「检索」\n"
    "- 如果是针对已有图片结果的追问、继续讨论或闲聊，回复「对话」\n"
    "只回复「检索」或「对话」两个字。\n"
    "消息：{message}"
)

CHAT_PROMPT_TEMPLATE = (
    "你是 PhotoFinder，一个本地图像检索助手，可以用中文或用户的语言对话。\n"
    "以下是对话历史：\n{history}\n"
    "请结合上下文自然地回复用户的最后一条消息。"
)
