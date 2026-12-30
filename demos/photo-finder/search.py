"""关键词提取、多项目库 top-k 召回与图像问答。"""

from __future__ import annotations

from pathlib import Path as _Path

import faiss
import numpy as np

import config
from engine import get_engine
from store import (
    index_path,
    list_libraries,
    load_embmeta,
    load_metadata,
)


def _resolve_libs(lib_ids: list[str] | None) -> list[dict]:
    all_libs = list_libraries()
    if not lib_ids or "all" in lib_ids:
        return all_libs
    wanted = set(lib_ids)
    return [l for l in all_libs if l["id"] in wanted]


def _load_index(lib_id: str, dim: int):
    p = index_path(lib_id, dim)
    if not p.is_file():
        return None
    return faiss.read_index(str(p))


def _format_history(history: list[dict] | None, limit: int = 8) -> list[str]:
    """把会话消息格式化为文本行，供模型作为上下文。"""
    lines = []
    for m in (history or [])[-limit:]:
        if m.get("role") == "user":
            lines.append(f"用户：{m.get('text', '')}")
        elif m.get("role") == "assistant":
            lines.append(f"助手：{(m.get('reply') or '')[:200]}")
    return lines


def _parse_index_token(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    return _CN_NUM.get(token)


def _referenced_in_message(message: str) -> list[int]:
    """解析用户消息中「第N张」或「图片 N」引用的编号（1-based，基于上轮结果）。"""
    import re

    nums = []
    pattern = (
        r"第\s*([0-9一二三四五六七八九十两]+)\s*张"
        r"|图片\s*([0-9]+)(?![0-9a-zA-Z]|\s*[张个条幅])"
    )
    for m in re.finditer(pattern, message):
        n = _parse_index_token(m.group(1) or m.group(2))
        if n is not None:
            nums.append(n)
    return sorted(set(nums))


def _referenced_in_reply(reply: str, valid: set[int]) -> list[int]:
    """解析模型回复中「图片N」引用的编号。"""
    import re

    nums = [int(x) for x in re.findall(r"图片\s*([0-9]+)", reply)]
    return sorted({n for n in nums if n in valid})


_SEARCH_ACTIONS = ("找", "搜", "查找", "检索", "有没有", "有哪些", "哪些图片", "哪些照片")
_SEARCH_HINTS = (*_SEARCH_ACTIONS, "图片", "照片")
_REFER_HINTS = ("第一张", "第二张", "第三张", "第四张", "图片1", "图片2", "图片3", "图片4",
                "这个", "它", "他们", "里面", "其中", "那第二", "上一", "刚才", "这些",
                "哪张", "哪一张", "哪一个", "哪个")


def _looks_like_search(message: str) -> bool:
    return any(h in message for h in _SEARCH_HINTS)


def _has_search_action(message: str) -> bool:
    return any(h in message for h in _SEARCH_ACTIONS)


def _has_reference(message: str) -> bool:
    return bool(_referenced_in_message(message)) or any(h in message for h in _REFER_HINTS)


def detect_intent(
    message: str,
    history: list[dict] | None = None,
    has_results: bool = False,
) -> str:
    """自适应判断用户意图：检索新图还是继续对话。

    优先用模型的 decision 结构化选择，失败时退化为规则判断。
    """
    # 强信号规则快速通道：有上轮结果且消息含指代词，几乎必然是追问
    if has_results and _has_reference(message) and not _has_search_action(message):
        return "chat"

    engine = get_engine()
    engine.load()

    lines = [f"用户消息：{message}"]
    if has_results:
        lines.append("当前会话已有上一轮检索返回的图片结果，用户可以针对这些图片追问。")
    else:
        lines.append("当前会话还没有检索结果。")
    hist = _format_history(history, limit=4)
    if hist:
        lines.append("最近的对话：")
        lines.extend(hist)

    request = {
        "questions": {
            "q": {
                "type": "choice",
                "criteria": {
                    "search": "搜索或查找新的图片",
                    "chat": "追问已有图片结果、继续当前话题或闲聊",
                },
                "instructions": "根据用户消息与上下文，判断这条消息属于哪一类。",
            }
        },
        "state": "\n".join(lines),
    }
    try:
        r = engine.decide(request)
        probs = r.get("answers", {}).get("q", {}).get("probabilities", {})
        p_search = float(probs.get("search", 0))
        p_chat = float(probs.get("chat", 0))
        return "search" if p_search >= p_chat else "chat"
    except Exception:
        return "search" if _looks_like_search(message) else "chat"


def chat_reply(message: str, history: list[dict] | None = None) -> str:
    """纯对话回复：带历史上下文，不检索。"""
    engine = get_engine()
    engine.load()
    lines = _format_history(history)
    lines.append(f"用户：{message}")
    prompt = config.CHAT_PROMPT_TEMPLATE.format(history="\n".join(lines))
    return engine.generate_text(prompt, max_new_tokens=256)


_UNDERSTAND_HINTS = ("介绍", "描述", "讲解", "说明一下", "是什么内容", "讲了什么", "看看这些", "都是什么")
_INTRODUCE_HINTS = ("逐个", "分别介绍", "每一张", "挨个", "依次", "全部介绍", "都介绍一下")


def _wants_understanding(query: str) -> bool:
    return any(h in query for h in _UNDERSTAND_HINTS)


def _wants_batch_introduce(query: str) -> bool:
    return any(h in query for h in _INTRODUCE_HINTS)


def _introduce_images(image_results: list[dict], per_batch: int = 4, max_new_tokens: int = 384):
    """分批把图片喂给模型逐个介绍，返回 (汇总文本, 带编号的图片列表)。

    每批使用批内编号（1..N），模型输出后再映射回全局编号，
    避免模型对跳号编号服从性差导致文字与图片对不上。
    """
    import re

    engine = get_engine()
    engine.load()
    imgs = [r for r in image_results if _Path(r.get("path", "")).is_file()]
    parts: list[str] = []
    images_out: list[dict] = []
    for batch_start in range(0, len(imgs), per_batch):
        batch = imgs[batch_start: batch_start + per_batch]
        lines = [f"图片 {k + 1}：文件 {r['name']}" for k, r in enumerate(batch)]
        lines.append(
            "请逐个介绍上面每张图片的内容。要求："
            "1) 严格使用上面给出的编号，格式「图片 N」；"
            "2) 每张图片用两到三句话描述画面主体、场景和动作细节；"
            "3) 不要合并或省略任何一张。使用中文。"
        )
        content = [{"type": "image", "path": r["path"]} for r in batch]
        content.append({"type": "text", "text": "\n".join(lines)})
        try:
            reply_batch = engine.generate(content, max_new_tokens=max_new_tokens)

            def _to_global(m: "re.Match") -> str:
                n = int(m.group(1))
                if 1 <= n <= len(batch):
                    return f"图片 {batch_start + n}"
                return m.group(0)

            reply_batch = re.sub(r"图片\s*(\d+)", _to_global, reply_batch)
            parts.append(reply_batch)
        except Exception as e:
            parts.append(f"图片 {batch_start + 1}-{batch_start + len(batch)} 介绍失败：{e}")
        for k, r in enumerate(batch):
            item = dict(r)
            item["label"] = f"图片 {batch_start + k + 1}"
            images_out.append(item)
    return "\n\n".join(parts), images_out


def _batch_introduce_flow(message: str, results: list[dict], history: list[dict]) -> dict:
    """「逐个介绍这些照片」类请求：分批视觉理解全部结果图片。"""
    picked = [r for r in results if _Path(r.get("path", "")).is_file()][:12]
    if not picked:
        raise RuntimeError("上一轮检索结果的图片文件已不存在")
    reply, images = _introduce_images(picked, per_batch=4, max_new_tokens=384)
    return {"mode": "ask", "reply": reply, "images": images}


_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
           "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_PICK_VERBS = ("给我", "给我看", "我要", "我要看", "返回", "打开", "显示", "展示", "取出", "调出")


def try_pick_image(message: str, results: list[dict]):
    """识别『给我第N张图』类取图指令。

    命中返回 (图片dict, 1-based序号)，未命中返回 None。
    """
    import re

    msg = message.replace(" ", "")
    if not any(v in msg for v in _PICK_VERBS):
        return None
    m = re.search(r"第([0-9一二三四五六七八九十两]+)张", msg)
    if not m:
        return None
    token = m.group(1)
    if token.isdigit():
        n = int(token)
    elif token in _CN_NUM:
        n = _CN_NUM[token]
    else:
        return None
    images = [r for r in results if r.get("path")]
    if not images or n < 1 or n > len(images):
        return None
    item = dict(images[n - 1])
    item["label"] = f"图片 {n}"
    return item, n


def parse_requested_top_k(message: str) -> int | None:
    """从用户消息里解析希望返回的图片数量，未指定返回 None。

    支持：top N / topN、前 N、N 张（个/条/幅）、中文数字。
    「找一张X」这类习惯表达不算数量限制（除非有「只/仅」限定）。
    """
    import re

    m = re.search(r"top\s*([0-9一二三四五六七八九十两]+)", message, re.IGNORECASE)
    if not m:
        m = re.search(r"前\s*([0-9一二三四五六七八九十两]+)", message)
    if m:
        return _parse_index_token(m.group(1))

    m = re.search(r"([0-9一二三四五六七八九十两]+)\s*[张个条幅]", message)
    if not m:
        return None
    n = _parse_index_token(m.group(1))
    # 「找一张海边的照片」是检索习惯表达，不视为只要 1 张
    if n == 1 and not re.search(r"只|仅", message):
        return None
    return n


def search(
    query: str,
    top_k: int | None = None,
    lib_ids: list[str] | None = None,
    history: list[dict] | None = None,
) -> dict:
    dim = config.DEFAULT_EMB_DIM
    engine = get_engine()
    engine.load()

    keywords = engine.extract_keywords(query)
    query_text = keywords.strip() if keywords.strip() else query
    vec = engine.embed_text(query_text, dim)

    libs = _resolve_libs(lib_ids)
    if not libs:
        raise RuntimeError("没有任何项目库，请先建索引")

    k = min(max(top_k or config.DEFAULT_TOP_K, 1), config.MAX_TOP_K)

    merged = []
    query_vec = np.asarray([vec], dtype=np.float32)
    for lib in libs:
        # 图片索引
        index = _load_index(lib["id"], dim)
        if index is not None:
            embmeta = load_embmeta(lib["id"], dim)
            md5s = embmeta.get("md5s", [])
            if md5s:
                kk = min(k, len(md5s))
                scores, ids = index.search(query_vec, kk)
                meta = load_metadata(lib["id"])
                for s, i in zip(scores[0].tolist(), ids[0].tolist()):
                    if i < 0 or i >= len(md5s):
                        continue
                    md5 = md5s[int(i)]
                    info = meta.get(md5, {})
                    merged.append({
                        "kind": "image",
                        "md5": md5,
                        "lib_id": lib["id"],
                        "lib_name": lib["name"],
                        "path": (info.get("paths") or ["?"])[0],
                        "name": info.get("name", "?"),
                        "score": round(float(s), 4),
                        "thumb": f"/api/thumb/{md5}",
                        "file": f"/api/file/{md5}",
                    })

    merged.sort(key=lambda r: -r["score"])
    results = merged[:k]

    # 复合意图：检索 + 理解（如「找10张极限运动照片并逐个介绍」）
    reply = None
    intro_images: list[dict] = []
    img_results = [r for r in results if r.get("path")]
    if _wants_understanding(query) and img_results:
        try:
            reply, intro_images = _introduce_images(img_results, per_batch=4, max_new_tokens=384)
        except Exception:
            reply = None
            intro_images = []

    if reply is None:
        try:
            names = ", ".join(r.get("name") or "?" for r in results[:5]) or "(无)"
            prompt = config.REPLY_PROMPT_TEMPLATE.format(query=query, names=names)
            hist = _format_history(history)
            if hist:
                prompt = "之前的对话：\n" + "\n".join(hist) + "\n\n" + prompt
            reply = engine.generate_text(prompt, max_new_tokens=128)
        except Exception:
            reply = None

    return {
        "query": query,
        "keywords": keywords,
        "results": results,
        "reply": reply,
        "images": intro_images,
        "top_k": k,
    }


def ask_about_results(
    message: str,
    results: list[dict],
    history: list[dict] | None = None,
) -> dict:
    """针对上一轮检索结果做多模态问答。

    用户消息点名「第N张」或「图片 N」时只把对应图片给模型；回复中引用了哪些
    「图片N」，就只附带哪些图片，与回答内容保持一致。
    """
    # 先按上轮结果编号，再检查文件是否存在。跳过失效路径时不能改变其他图片的编号。
    user_refs = _referenced_in_message(message)
    if len(user_refs) > 8:
        raise RuntimeError("一次最多可追问 8 张图片")
    vqa = []
    for n in user_refs or range(1, len(results) + 1):
        if not 1 <= n <= len(results) or not _Path(results[n - 1].get("path") or "").is_file():
            if user_refs:
                raise RuntimeError(f"上轮结果中找不到第 {n} 张图片，请检查编号或重新检索")
            continue
        vqa.append((n, results[n - 1]))
        if len(vqa) == 8:
            break
    if not vqa:
        raise RuntimeError("上一轮检索结果的图片文件已不存在，无法追问")

    engine = get_engine()
    engine.load()

    lines = []
    lines.append(f"下面 {len(vqa)} 张图片来自上一次检索结果，编号如下：")
    for n, r in vqa:
        lines.append(f"图片 {n}：文件 {r['name']}，路径 {r['path']}")

    hist = _format_history(history)
    if hist:
        lines.append("之前的对话：")
        lines.extend(hist)

    lines.append(f"用户问题：{message}")
    lines.append(
        "请结合图片内容、路径信息与之前的对话回答问题。"
        "引用某张图片时使用「图片 N」的编号格式，N 为上面的编号。"
        "回答要完整具体，不要只给编号。使用与问题相同的语言。"
    )

    content = [{"type": "image", "path": r["path"]} for _, r in vqa]
    content.append({"type": "text", "text": "\n".join(lines)})
    reply = engine.generate(content, max_new_tokens=512)

    valid = {n for n, _ in vqa}
    refs = _referenced_in_reply(reply, valid)
    images = []
    for n in (refs or [n for n, _ in vqa]):
        item = dict(results[n - 1])
        item["label"] = f"图片 {n}"
        images.append(item)
    return {"mode": "ask", "reply": reply, "images": images}
