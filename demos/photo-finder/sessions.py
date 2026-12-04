"""对话会话的存储管理，数据落盘在 data/sessions.json。"""

from __future__ import annotations

import time
import uuid

from config import DATA_DIR
from store import _load_json, _save_json, ensure_dirs

SESSIONS_FILE = DATA_DIR / "sessions.json"


def _load() -> dict:
    data = _load_json(SESSIONS_FILE, {"sessions": [], "data": {}})
    data.setdefault("sessions", [])
    data.setdefault("data", {})
    return data


def _save(data: dict) -> None:
    ensure_dirs()
    _save_json(SESSIONS_FILE, data)


def list_sessions() -> list[dict]:
    data = _load()
    sessions = data.get("sessions", [])
    for s in sessions:
        s["msg_count"] = len(data.get("data", {}).get(s["id"], {}).get("messages", []))
    sessions.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
    return sessions


def create_session(title: str | None = None) -> dict:
    data = _load()
    sid = uuid.uuid4().hex[:12]
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    meta = {"id": sid, "title": (title or "新对话")[:30], "created_at": now, "updated_at": now}
    data["sessions"].insert(0, meta)
    data["data"][sid] = {"messages": [], "last_results": []}
    _save(data)
    return meta


def get_session(sid: str) -> dict | None:
    for s in _load()["sessions"]:
        if s["id"] == sid:
            return s
    return None


def delete_session(sid: str) -> bool:
    data = _load()
    before = len(data["sessions"])
    data["sessions"] = [s for s in data["sessions"] if s["id"] != sid]
    data["data"].pop(sid, None)
    _save(data)
    return len(data["sessions"]) < before


def get_messages(sid: str) -> list[dict]:
    return _load()["data"].get(sid, {}).get("messages", [])


def get_last_results(sid: str) -> list[dict]:
    return _load()["data"].get(sid, {}).get("last_results", [])


def append_message(
    sid: str,
    user_msg: dict,
    assistant_msg: dict,
    results: list[dict] | None,
    title: str | None = None,
) -> None:
    data = _load()
    bucket = data["data"].setdefault(sid, {"messages": [], "last_results": []})
    bucket["messages"].append(user_msg)
    bucket["messages"].append(assistant_msg)
    if results is not None:
        bucket["last_results"] = results
    for s in data["sessions"]:
        if s["id"] == sid:
            s["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            if title:
                s["title"] = title[:30]
    _save(data)
