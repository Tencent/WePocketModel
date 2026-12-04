"""PhotoFinder 全局配置。"""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "photofinder"
APP_DIR = Path(__file__).resolve().parent

# 所有应用数据都保存在应用名称下的 data 目录中，可用环境变量改到别处。
DATA_DIR = Path(os.environ.get("PHOTOFINDER_DATA_DIR", str(APP_DIR / "data"))).resolve()

# WePM 模型：Apple Silicon 使用官方 MLX 版本（无需 PyTorch）。
MODEL_REPO = os.environ.get("PHOTOFINDER_MODEL_REPO", "tencent/WePocketModel1.0-4B-MLX")
MODEL_DIR = DATA_DIR / "checkpoints" / "WePocketModel1.0-4B-MLX"
RUNTIME_DIR = MODEL_DIR / "runtime"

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
