"""PhotoFinder 本地 Web 服务。"""

from __future__ import annotations

import mimetypes
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from download import is_downloaded, is_size_downloaded, start_download
from engine import EngineError, get_engine
from indexer import is_running as index_is_running
from indexer import list_images, start_index
import sessions
from search import (
    _batch_introduce_flow,
    _wants_batch_introduce,
    ask_about_results,
    chat_reply,
    detect_intent,
    parse_requested_top_k,
    search,
    try_pick_image,
)
from store import (
    create_library,
    delete_library,
    ensure_dirs,
    get_library,
    index_path,
    list_libraries,
    load_embmeta,
    load_metadata,
    migrate_legacy_if_needed,
    progress,
    set_progress,
    thumb_path,
)

app = FastAPI(title="PhotoFinder")
ensure_dirs()
migrate_legacy_if_needed()
app.mount("/static", StaticFiles(directory=str(config.APP_DIR / "static")), name="static")


@app.middleware("http")
async def no_cache_entry(request, call_next):
    """入口 HTML 永不缓存：保证版本引用（?v=N）始终指向最新代码。"""
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path == "/index.html":
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response


@app.get("/")
def page():
    return FileResponse(config.APP_DIR / "static" / "index.html")


class ScanRequest(BaseModel):
    path: str


class IndexRequest(BaseModel):
    path: str
    dim: int = config.DEFAULT_EMB_DIM
    force: bool = False
    lib_id: str | None = None


class ChatRequest(BaseModel):
    message: str
    top_k: int = config.DEFAULT_TOP_K
    session_id: str | None = None
    mode: str = "search"
    lib_ids: list[str] | None = None


class LibraryCreate(BaseModel):
    name: str


# ---------------------------------------------------------------- 状态
@app.get("/api/status")
def status():
    engine = get_engine()
    p = progress()
    libs = list_libraries()
    busy = bool(p.get("running") and p.get("job") in ("model_download", "model_load"))
    total_images = sum(lib.get("count", 0) for lib in libs)
    model_specs = [
        {
            "size": size,
            "repo": spec["repo"],
            "downloaded": is_size_downloaded(size),
        }
        for size, spec in config.MODEL_SPECS.items()
    ]
    return {
        "app": config.APP_NAME,
        "allowed_dims": list(config.ALLOWED_DIMS),
        "default_dim": config.DEFAULT_EMB_DIM,
        "model": {
            "downloaded": is_downloaded(),
            "loaded": engine.loaded,
            "size": config.current_model_size(),
            "repo": config.current_model_repo(),
            "dir": str(config.current_model_dir()),
            "quantize_bits": config.QUANTIZE_BITS,
            "busy": busy,
        },
        "model_specs": model_specs,
        "libraries": libs,
        "stats": {"known_images": total_images, "indexing": index_is_running()},
        "progress": p,
    }


@app.get("/api/progress")
def get_progress():
    return progress()


# ---------------------------------------------------------------- 项目库
@app.get("/api/libraries")
def api_libraries():
    return {"libraries": list_libraries()}


@app.post("/api/libraries")
def api_create_library(req: LibraryCreate):
    return create_library(req.name)


@app.delete("/api/libraries/{lib_id}")
def api_delete_library(lib_id: str):
    if not delete_library(lib_id):
        raise HTTPException(status_code=404, detail="项目库不存在")
    return {"ok": True}


# ---------------------------------------------------------------- 扫描 / 建索引
@app.post("/api/scan")
def scan(req: ScanRequest):
    try:
        files = list_images(req.path)
    except NotADirectoryError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"path": req.path, "total_files": len(files)}


@app.post("/api/index")
def api_index(req: IndexRequest):
    if req.dim not in config.ALLOWED_DIMS:
        raise HTTPException(status_code=400, detail=f"维度必须是 {list(config.ALLOWED_DIMS)} 之一")
    if not Path(req.path).expanduser().is_dir():
        raise HTTPException(status_code=400, detail="目录不存在")
    if not is_downloaded():
        raise HTTPException(status_code=400, detail="模型尚未下载，请先在右上角下载模型")

    lib_id = req.lib_id
    if lib_id and get_library(lib_id) is None:
        raise HTTPException(status_code=400, detail="项目库不存在")
    if not lib_id:
        lib = create_library(Path(req.path).expanduser().name)
        lib_id = lib["id"]

    if not start_index(req.path, req.dim, lib_id, req.force):
        raise HTTPException(status_code=409, detail="已有任务在运行")
    return {"ok": True, "lib_id": lib_id}


# ---------------------------------------------------------------- 图片
@app.get("/api/images")
def images(
    offset: int = 0,
    limit: int = 100,
    dim: int = config.DEFAULT_EMB_DIM,
    lib_id: str | None = None,
):
    libs = list_libraries()
    if lib_id and lib_id != "all":
        libs = [l for l in libs if l["id"] == lib_id]

    items = []
    total = 0
    for lib in libs:
        md5s = load_embmeta(lib["id"], dim).get("md5s", [])
        meta = load_metadata(lib["id"])
        if offset >= total + len(md5s):
            total += len(md5s)
            continue
        start = max(0, offset - total)
        end = min(len(md5s), start + limit)
        for md5 in md5s[start:end]:
            info = meta.get(md5, {})
            items.append({
                "md5": md5,
                "lib_id": lib["id"],
                "lib_name": lib["name"],
                "name": info.get("name", md5),
                "path": (info.get("paths") or ["?"])[0],
                "size": info.get("size"),
                "thumb": f"/api/thumb/{md5}",
                "file": f"/api/file/{md5}",
            })
        total += len(md5s)
        if len(items) >= limit:
            break
    return {"total": total, "offset": offset, "limit": limit, "items": items}


@app.get("/api/thumb/{md5}")
def thumb(md5: str):
    p = thumb_path(md5)
    if not p.is_file():
        raise HTTPException(status_code=404, detail="无缩略图")
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/file/{md5}")
def file(md5: str):
    for lib in list_libraries():
        info = load_metadata(lib["id"]).get(md5)
        if not info:
            continue
        for path in info.get("paths", []):
            p = Path(path)
            if p.is_file():
                media = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
                return FileResponse(p, media_type=media)
    raise HTTPException(status_code=404, detail="原文件已不存在")


# ---------------------------------------------------------------- 模型
@app.post("/api/model/download")
def model_download():
    if is_downloaded():
        return {"started": False, "downloaded": True}
    if not start_download():
        raise HTTPException(status_code=409, detail="模型正在下载中")
    return {"started": True, "downloaded": False}


@app.post("/api/model/load")
def model_load():
    if not is_downloaded():
        raise HTTPException(status_code=400, detail="模型尚未下载")
    engine = get_engine()
    if engine.loaded:
        return {"loaded": True}

    def run():
        try:
            set_progress(
                job="model_load", running=True, stage="loading", total=0, done=0,
                message="正在加载模型（约 8.5GB，首次需数十秒）…", error=None,
            )
            get_engine().load()
            set_progress(running=False, stage="done", percent=1.0, message="模型已就绪")
        except Exception as e:
            set_progress(running=False, stage="error", error=f"{type(e).__name__}: {e}")

    threading.Thread(target=run, daemon=True).start()
    return {"loaded": False, "loading": True}


@app.post("/api/model/unload")
def model_unload():
    get_engine().unload()
    return {"loaded": False}


class ModelSwitchRequest(BaseModel):
    size: str


@app.post("/api/model/switch")
def model_switch(req: ModelSwitchRequest):
    """切换模型规格（2b / 4b）：先卸载旧模型，再切换目录并加载新模型。"""
    size = req.size.strip().lower()
    if size not in config.MODEL_SPECS:
        raise HTTPException(
            status_code=400,
            detail=f"模型规格必须是 {' / '.join(config.MODEL_SPECS)} 之一",
        )
    if not is_size_downloaded(size):
        raise HTTPException(
            status_code=400,
            detail=f"{size} 模型尚未下载，请先下载后再切换",
        )

    engine = get_engine()
    engine.unload()
    config.switch_model_size(size)

    def run():
        try:
            set_progress(
                job="model_load", running=True, stage="loading", total=0, done=0,
                message=f"正在加载 {size} 模型…", error=None,
            )
            get_engine().load()
            set_progress(
                running=False, stage="done", percent=1.0,
                message=f"{size} 模型已就绪",
            )
        except Exception as e:
            set_progress(running=False, stage="error", error=f"{type(e).__name__}: {e}")

    threading.Thread(target=run, daemon=True).start()
    return {"switched": True, "size": size, "loading": True}


# ---------------------------------------------------------------- 会话
@app.get("/api/sessions")
def api_sessions():
    return {"sessions": sessions.list_sessions()}


@app.post("/api/sessions")
def api_create_session():
    return sessions.create_session()


@app.delete("/api/sessions/{sid}")
def api_delete_session(sid: str):
    if not sessions.delete_session(sid):
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"ok": True}


@app.get("/api/sessions/{sid}/messages")
def api_session_messages(sid: str):
    if sessions.get_session(sid) is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"messages": sessions.get_messages(sid)}


# ---------------------------------------------------------------- 对话
@app.post("/api/chat")
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="请输入查询内容")
    if not is_downloaded():
        raise HTTPException(status_code=400, detail="模型尚未下载，请先下载模型")

    message = req.message.strip()
    mode = req.mode if req.mode in ("search", "ask", "auto") else "auto"
    sid = req.session_id
    if not sid or sessions.get_session(sid) is None:
        sid = sessions.create_session()["id"]

    history = sessions.get_messages(sid)
    last_results = sessions.get_last_results(sid)
    title = None
    try:
        # 自适应判断意图：检索新图 还是 继续对话
        if mode == "auto":
            intent = detect_intent(message, history, bool(last_results))
        elif mode == "search":
            intent = "search"
        else:
            intent = "chat"

        if intent == "chat":
            pick = try_pick_image(message, last_results)
            if pick:
                img, n = pick
                r = {
                    "mode": "ask",
                    "reply": f"这是第 {n} 张图片：{img['name']}（相似度 {img['score']}，来自「{img['lib_name']}」）",
                    "images": [img],
                }
            elif last_results and _wants_batch_introduce(message):
                r = _batch_introduce_flow(message, last_results, history)
            elif last_results:
                r = ask_about_results(message, last_results, history)
            else:
                r = {"mode": "ask", "reply": chat_reply(message, history), "images": []}
            meta = sessions.get_session(sid)
            if meta and meta["title"] == "新对话":
                title = message
            sessions.append_message(
                sid,
                {"role": "user", "text": message},
                {"role": "assistant", "mode": "ask", "reply": r["reply"], "images": r["images"]},
                None,
                title,
            )
        else:
            if mode == "auto":
                top_k = parse_requested_top_k(message) or config.DEFAULT_TOP_K
            else:
                top_k = req.top_k
            r = search(message, top_k, req.lib_ids, history)
            meta = sessions.get_session(sid)
            if meta and meta["title"] == "新对话":
                title = message
            sessions.append_message(
                sid,
                {"role": "user", "text": message},
                {
                    "role": "assistant",
                    "mode": "search",
                    "keywords": r["keywords"],
                    "reply": r["reply"],
                    "results": r["results"],
                    "images": r.get("images", []),
                },
                r["results"],
                title,
            )
        return {**r, "session_id": sid}
    except HTTPException:
        raise
    except (EngineError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"查询失败：{type(e).__name__}: {e}")
