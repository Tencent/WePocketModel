"""目录扫描、MD5 去重、图像 embedding、FAISS 索引构建（按项目库隔离）。"""

from __future__ import annotations

import hashlib
import threading
import time
import traceback
from pathlib import Path

import numpy as np

import config
from engine import get_engine
from store import (
    embeddings_path,
    index_path,
    load_embmeta,
    load_metadata,
    save_embmeta,
    save_metadata,
    set_progress,
    thumb_path,
    update_library,
)

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

_job_thread: threading.Thread | None = None


def is_running() -> bool:
    return bool(_job_thread and _job_thread.is_alive())


def start_index(path: str, dim: int, lib_id: str, force: bool = False) -> bool:
    global _job_thread
    if is_running():
        return False
    _job_thread = threading.Thread(target=_guard, args=(path, dim, lib_id, force), daemon=True)
    _job_thread.start()
    return True


def _guard(path, dim, lib_id, force):
    try:
        _run_index(path, dim, lib_id, force)
    except Exception as e:
        traceback.print_exc()
        set_progress(running=False, stage="error", error=f"{type(e).__name__}: {e}")


def list_images(root) -> list[Path]:
    root = Path(root).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(f"路径不存在或不是目录: {root}")
    return [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in config.IMAGE_EXTS
    ]


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(256 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_thumbnail(path: Path, md5: str) -> bool:
    from PIL import Image, ImageOps

    dst = thumb_path(md5)
    if dst.is_file():
        return True
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
            im.thumbnail(config.THUMB_SIZE)
            im.save(dst, "JPEG", quality=82)
        return True
    except Exception:
        return False


def _run_index(path: str, dim: int, lib_id: str, force: bool):
    engine = get_engine()
    # 先写入进度再加载模型，否则模型加载期间前端轮询不到任何变化
    set_progress(
        job="index", running=True, stage="loading", total=0, done=0,
        current="", message="正在加载模型，首次加载可能需要一些时间…", error=None,
        percent=0.0, started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    engine.load()

    set_progress(stage="scanning", message="正在扫描目录并计算 MD5…")
    files = list_images(path)
    meta = load_metadata(lib_id)
    embmeta = load_embmeta(lib_id, dim)
    prev_md5s = list(embmeta.get("md5s", []))
    emb_path = embeddings_path(lib_id, dim)
    md5s: list[str] = []
    vectors: list[np.ndarray] = []

    if force:
        save_embmeta(lib_id, dim, [])
        emb_path.unlink(missing_ok=True)
        index_path(lib_id, dim).unlink(missing_ok=True)
    elif emb_path.is_file():
        prev = np.load(emb_path, mmap_mode="r")
        if len(prev_md5s) == prev.shape[0]:
            # 旧索引可能包含重复的 MD5，每个只保留一行
            rows = dict(zip(prev_md5s, prev))
            md5s = list(rows)
            vectors = [np.array(v) for v in rows.values()]
        else:
            save_embmeta(lib_id, dim, [])
            emb_path.unlink(missing_ok=True)

    # 先确定可复用的向量再挑选待提取图片，缓存失效时才会全部重新提取
    done_md5s = set(md5s)
    pending = []
    for p in files:
        md5 = md5_of(p)
        info = meta.get(md5)
        if info is None:
            info = {"paths": [], "name": p.name, "size": p.stat().st_size, "ext": p.suffix.lower()}
            meta[md5] = info
        if str(p) not in info["paths"]:
            info["paths"].append(str(p))
        if md5 in done_md5s:
            continue
        done_md5s.add(md5)
        pending.append((md5, p))
    save_metadata(lib_id, meta)
    update_library(lib_id, dirs=[str(Path(path).expanduser())])

    total = len(pending)
    set_progress(
        stage="embedding", total=total, done=0,
        message=f"共 {len(files)} 个图片文件，MD5 去重后 {len(meta)} 张，本次待提取 {total} 张",
    )

    for idx, (md5, p) in enumerate(pending, start=1):
        set_progress(
            stage="embedding", done=idx, current=p.name,
            percent=round(idx / total, 4) if total else 1.0,
        )
        vec = engine.embed_image(p, dim)
        vectors.append(np.asarray(vec, dtype=np.float32).reshape(-1))
        md5s.append(md5)
        make_thumbnail(p, md5)
        if idx % config.CHECKPOINT_EVERY == 0:
            _persist(lib_id, dim, md5s, vectors)
            set_progress(message=f"待提取 {total} 张，已入库 {len(md5s)} 张（已保存检查点）")

    if pending or 0 < len(md5s) < len(prev_md5s):
        _persist(lib_id, dim, md5s, vectors)
    set_progress(
        running=False, stage="done", total=total, done=total, current="",
        percent=1.0,
        message=f"完成：本次提取 {total} 张，该维度索引共 {len(md5s)} 张",
        finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )


def _persist(lib_id: str, dim: int, md5s: list[str], vectors: list[np.ndarray]):
    embeddings_path(lib_id, dim).parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path(lib_id, dim), np.asarray(vectors, dtype=np.float32))
    save_embmeta(lib_id, dim, md5s)
    _build_index(lib_id, dim, vectors)


def _build_index(lib_id: str, dim: int, vectors: list[np.ndarray]):
    import faiss

    mat = np.asarray(vectors, dtype=np.float32)
    idx = faiss.IndexFlatIP(int(mat.shape[1]))
    idx.add(mat)
    faiss.write_index(idx, str(index_path(lib_id, dim)))
