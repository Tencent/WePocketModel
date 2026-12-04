"""数据目录、项目库、元数据与进度状态的读写。"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from config import DATA_DIR, INDEX_DIR, PROGRESS_FILE, THUMB_DIR

LIBRARIES_FILE = DATA_DIR / "libraries.json"


def ensure_dirs() -> None:
    for d in (DATA_DIR, THUMB_DIR, DATA_DIR / "libraries"):
        d.mkdir(parents=True, exist_ok=True)


def _load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return default


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


# ---------------------------------------------------------------- 项目库
def lib_dir(lib_id: str) -> Path:
    return DATA_DIR / "libraries" / lib_id


def list_libraries() -> list[dict]:
    ensure_dirs()
    data = _load_json(LIBRARIES_FILE, {"libraries": []})
    libs = data.get("libraries", [])
    # 统计每库数量
    for lib in libs:
        em = load_embmeta(lib["id"], _default_dim_of(lib))
        lib["count"] = len(em.get("md5s", [])) if em else 0
    return libs


def get_library(lib_id: str) -> dict | None:
    for lib in list_libraries():
        if lib["id"] == lib_id:
            return lib
    return None


def create_library(name: str, dirs: list[str] | None = None) -> dict:
    ensure_dirs()
    data = _load_json(LIBRARIES_FILE, {"libraries": []})
    lib_id = uuid.uuid4().hex[:12]
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    lib = {
        "id": lib_id,
        "name": (name or "新项目库")[:40],
        "dirs": dirs or [],
        "created_at": now,
        "updated_at": now,
    }
    data.setdefault("libraries", []).append(lib)
    _save_json(LIBRARIES_FILE, data)
    lib_dir(lib_id).mkdir(parents=True, exist_ok=True)
    return lib


def delete_library(lib_id: str) -> bool:
    data = _load_json(LIBRARIES_FILE, {"libraries": []})
    before = len(data.get("libraries", []))
    data["libraries"] = [l for l in data.get("libraries", []) if l["id"] != lib_id]
    _save_json(LIBRARIES_FILE, data)
    d = lib_dir(lib_id)
    if d.is_dir():
        shutil.rmtree(d, ignore_errors=True)
    return len(data["libraries"]) < before


def update_library(lib_id: str, *, dirs: list[str] | None = None) -> None:
    data = _load_json(LIBRARIES_FILE, {"libraries": []})
    for lib in data.get("libraries", []):
        if lib["id"] == lib_id:
            if dirs is not None:
                merged = list(lib.get("dirs", []))
                for d in dirs:
                    if d not in merged:
                        merged.append(d)
                lib["dirs"] = merged
            lib["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_json(LIBRARIES_FILE, data)


def _default_dim_of(lib: dict) -> int:
    # 库未记录维度，用全局默认维度
    from config import DEFAULT_EMB_DIM

    return DEFAULT_EMB_DIM


# ---------------------------------------------------------------- 元数据
def metadata_path(lib_id: str) -> Path:
    return lib_dir(lib_id) / "metadata.json"


def load_metadata(lib_id: str) -> dict[str, dict]:
    return _load_json(metadata_path(lib_id), {})


def save_metadata(lib_id: str, meta: dict[str, dict]) -> None:
    ensure_dirs()
    _save_json(metadata_path(lib_id), meta)


def _model_subdir() -> str:
    """索引按模型规格隔离，返回当前规格对应的子目录名。"""
    import config

    return config.current_model_size()


def embmeta_path(lib_id: str, dim: int) -> Path:
    return lib_dir(lib_id) / _model_subdir() / f"embmeta_{dim}.json"


def embeddings_path(lib_id: str, dim: int) -> Path:
    return lib_dir(lib_id) / _model_subdir() / f"embeddings_{dim}.npy"


def index_path(lib_id: str, dim: int) -> Path:
    return lib_dir(lib_id) / _model_subdir() / f"index_{dim}.faiss"


def load_embmeta(lib_id: str, dim: int) -> dict:
    return _load_json(embmeta_path(lib_id, dim), {"dim": dim, "md5s": [], "updated_at": None})


def save_embmeta(lib_id: str, dim: int, md5s: list[str]) -> None:
    ensure_dirs()
    _save_json(
        embmeta_path(lib_id, dim),
        {"dim": dim, "md5s": md5s, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")},
    )


def thumb_path(md5: str) -> Path:
    return THUMB_DIR / f"{md5}.jpg"


# ---------------------------------------------------------------- 进度
def default_progress() -> dict:
    return {
        "job": None,
        "running": False,
        "stage": "idle",
        "total": 0,
        "done": 0,
        "current": "",
        "message": "",
        "error": None,
        "percent": 0.0,
        "started_at": None,
        "finished_at": None,
        "model": {"done_bytes": 0, "total_bytes": None, "files": 0, "files_done": 0},
    }


def progress() -> dict:
    return _load_json(PROGRESS_FILE, default_progress())


def set_progress(**fields: Any) -> None:
    ensure_dirs()
    p = progress()
    p.update(fields)
    _save_json(PROGRESS_FILE, p)


# ---------------------------------------------------------------- 迁移
def migrate_legacy_if_needed() -> None:
    """把旧版单库数据迁移到默认库。"""
    if LIBRARIES_FILE.is_file():
        return
    legacy_meta = DATA_DIR / "metadata.json"
    legacy_index = INDEX_DIR
    if not legacy_meta.is_file() and not legacy_index.is_dir():
        return

    lib = create_library("默认库")
    dst = lib_dir(lib["id"])
    dst.mkdir(parents=True, exist_ok=True)
    if legacy_meta.is_file():
        shutil.move(str(legacy_meta), str(dst / "metadata.json"))
    if legacy_index.is_dir():
        for f in legacy_index.iterdir():
            if f.is_file():
                shutil.move(str(f), str(dst / f.name))
        shutil.rmtree(legacy_index, ignore_errors=True)
