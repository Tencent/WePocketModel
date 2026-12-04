"use strict";

const state = {
  dim: 1024,
  lastJob: null,
  lastRunning: false,
  status: null,
  libs: [],
  openLib: null,
  view: "libs",
  indexLibId: null,
  modelSize: null,
  modelSwitched: false,
};

const $ = (id) => document.getElementById(id);

async function api(url, opts) {
  const res = await fetch(url, opts);
  let data = null;
  try { data = await res.json(); } catch (_) { /* ignore */ }
  if (!res.ok) {
    const detail = (data && data.detail) ? String(data.detail) : `HTTP ${res.status}`;
    throw new Error(detail);
  }
  return data;
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

/* ---------- 左侧图片库（按文件夹分组 + 虚拟滚动） ---------- */
const GRID = {
  data: [],        // 图片数据
  items: [],       // 展平显示项：header / img
  layout: [],      // 每项绝对位置
  totalH: 0,
  cols: 1,
  colW: 128,
  rowH: 162,
  gap: 10,
  nameH: 24,
  headH: 34,
  lastSig: "",
  byMd5: new Map(),
};

function dirOf(p) {
  const s = p || "";
  const i = s.lastIndexOf("/");
  return i > 0 ? s.slice(0, i) : (s || "/");
}

function dirDisplay(d) {
  const parts = d.split("/").filter(Boolean);
  return parts.slice(-2).join("/") || d;
}

function computeGridMetrics() {
  const grid = $("grid");
  const contentW = grid.clientWidth - 24;
  GRID.cols = Math.max(1, Math.floor((contentW + GRID.gap) / (128 + GRID.gap)));
  GRID.colW = (contentW - (GRID.cols - 1) * GRID.gap) / GRID.cols;
  GRID.rowH = GRID.colW + GRID.nameH + GRID.gap;
}

function buildItems() {
  const sorted = [...GRID.data].sort((a, b) => {
    const da = dirOf(a.path), db = dirOf(b.path);
    if (da !== db) return da < db ? -1 : 1;
    return (a.name || "").localeCompare(b.name || "");
  });
  const items = [];
  let lastDir = null;
  let currentHead = null;
  GRID.byMd5 = new Map();
  for (const it of sorted) {
    const dir = dirOf(it.path);
    if (dir !== lastDir) {
      currentHead = { type: "header", dir, name: dirDisplay(dir), count: 0 };
      items.push(currentHead);
      lastDir = dir;
    }
    currentHead.count++;
    items.push({ type: "img", ...it });
    GRID.byMd5.set(it.md5, it);
  }
  GRID.items = items;
  rebuildLayout();
}

function rebuildLayout() {
  const cw = GRID.colW, gap = GRID.gap;
  const imgH = Math.round(cw + GRID.nameH);
  const rowH = imgH + gap;
  const headH = GRID.headH;
  const contentW = Math.round(($("grid").clientWidth || 800) - 24);
  const layout = [];
  let rowY = 12, col = 0;
  for (const it of GRID.items) {
    if (it.type === "header") {
      if (col !== 0) { rowY += rowH; col = 0; }
      layout.push({ type: "header", top: rowY, left: 12, w: contentW, h: headH, item: it });
      rowY += headH + gap;
    } else {
      layout.push({
        type: "img", top: rowY,
        left: 12 + Math.round(col * (cw + gap)),
        w: Math.round(cw), h: imgH, item: it,
      });
      col++;
      if (col >= GRID.cols) { col = 0; rowY += rowH; }
    }
  }
  GRID.layout = layout;
  GRID.totalH = rowY + 12 + (col !== 0 ? rowH : 0);
}

function renderGridWindow() {
  const grid = $("grid");
  if (!GRID.items.length) {
    // 判断当前库是否有目录但当前模型尚未建索引
    const lib = (state.libs || []).find((l) => l.id === state.openLib);
    const hasDirs = lib && Array.isArray(lib.dirs) && lib.dirs.length > 0;
    const modelSize = (state.status && state.status.model && state.status.model.size) || "";
    if (hasDirs) {
      grid.innerHTML =
        '<div class="grid-empty">' +
          `当前模型（${esc(modelSize.toUpperCase())}）尚未为这个库建索引。<br>` +
          '已记录的图片目录：<br>' +
          lib.dirs.map((d) => `<span class="dir-chip">${esc(d)}</span>`).join("") +
          '<br><button id="btn-reindex" class="btn accent">用当前模型重新建索引</button>' +
        '</div>';
      const btn = grid.querySelector("#btn-reindex");
      if (btn) btn.onclick = () => reindexCurrentLib();
    } else {
      grid.innerHTML = '<div class="grid-empty">尚无已提取表征的图片。<br>请在上方输入目录，先扫描再开始建索引。</div>';
    }
    GRID.lastSig = "";
    return;
  }
  const scrollTop = grid.scrollTop;
  const viewH = grid.clientHeight || 400;
  const winTop = scrollTop - 300;
  const winBottom = scrollTop + viewH + 300;
  const visible = [];
  for (const L of GRID.layout) {
    if (L.top > winBottom) break;
    if (L.top + L.h < winTop) continue;
    visible.push(L);
  }
  const sig = (visible[0] ? visible[0].top : -1) + "@" + visible.length + "@" + GRID.data.length;
  if (sig === GRID.lastSig) return;
  GRID.lastSig = sig;

  const parts = [`<div style="height:${Math.round(GRID.totalH)}px"></div>`];
  for (const L of visible) {
    if (L.type === "header") {
      parts.push(`<div class="dir-head" style="top:${Math.round(L.top)}px;left:${L.left}px;width:${L.w}px;height:${L.h}px">` +
        `<span class="dir-name">${esc(L.item.name)}</span>` +
        `<span class="dir-count">${L.item.count} 张</span></div>`);
    } else {
      const it = L.item;
      const imgH = Math.max(1, L.h - GRID.nameH - 2);
      parts.push(`<div class="grid-item" data-md5="${it.md5}" ` +
        `style="top:${Math.round(L.top)}px;left:${L.left}px;width:${L.w}px;height:${L.h}px">` +
        `<img src="${it.thumb}" style="height:${imgH}px" alt="">` +
        `<div class="name">${esc(it.name)}</div></div>`);
    }
  }
  grid.innerHTML = parts.join("");
}

async function loadAllImages(libId) {
  const id = libId === undefined
    ? (state.openLib || "")
    : (libId === "all" ? "" : libId);
  const q = id ? `&lib_id=${encodeURIComponent(id)}` : "";
  const data = await api(`/api/images?offset=0&limit=100000&dim=${state.dim}${q}`);
  GRID.data = data.items;
  computeGridMetrics();
  buildItems();
  renderGridWindow();
  if (state.status) updateChatStatus(state.status);
}

/* 索引进行中：按检查点进度增量补充新入库的图片 */
async function syncIndexGrid(p) {
  if (!(p.job === "index" && p.running && p.stage === "embedding")) return;
  $("dim-select").disabled = true;
  const target = p.done;
  const have = GRID.data.length;
  if (target <= have) return;
  try {
    const libQ = state.indexLibId ? `&lib_id=${encodeURIComponent(state.indexLibId)}` : "";
    const data = await api(
      `/api/images?offset=${have}&limit=${target - have}&dim=${state.dim}${libQ}`
    );
    if (data.items.length) {
      GRID.data.push(...data.items);
      buildItems();
      renderGridWindow();
    }
  } catch (_) { /* 检查点尚未落盘，下一轮轮询补上 */ }
}

/* ---------- 右上角进度 ---------- */
const STAGE_LABEL = {
  idle: "就绪",
  scanning: "扫描中",
  embedding: "提取表征中",
  pulling: "拉取数据中",
  downloading: "模型下载中",
  loading: "模型加载中",
  done: "完成",
  error: "出错",
};

function globalStatText() {
  const libs = (state.status && state.status.libraries) || [];
  const total = libs.reduce((s, l) => s + (l.count || 0), 0);
  return total ? `共 ${total} 张 · ${libs.length} 个库` : "";
}

function updateProgress(p) {
  const card = $("progress-card");
  const label = STAGE_LABEL[p.stage] || p.stage;
  $("progress-label").textContent = p.running ? label : (p.stage === "error" ? "出错" : "就绪");
  card.classList.toggle("error", p.stage === "error" && !p.running);

  if (p.running) {
    let num = "";
    if (p.stage === "downloading") {
      num = `${p.done + 1}/${p.total} 个文件`;
      const m = p.model || {};
      if (m.done_bytes > 0) {
        num += ` · ${(m.done_bytes / 1048576).toFixed(0)} MB`;
        if (m.total_bytes) num += ` / ${(m.total_bytes / 1073741824).toFixed(1)} GB`;
      }
      const pct = p.total ? (p.done / p.total) * 100 : 0;
      $("progress-bar").style.width = pct + "%";
    } else if (p.total > 0) {
      num = `${p.done}/${p.total}`;
      $("progress-bar").style.width = (p.percent * 100).toFixed(1) + "%";
    } else {
      $("progress-bar").style.width = "100%";
    }
    $("progress-num").textContent = num;
    $("progress-file").textContent = p.stage === "downloading"
      ? p.message
      : (p.current ? `当前：${p.current}` : (p.message || ""));
  } else {
    $("progress-bar").style.width = p.stage === "error" ? "100%" : "0%";
    $("progress-num").textContent = p.stage === "error" ? "" : globalStatText();
    $("progress-file").textContent = p.error
      ? `错误：${p.error}`
      : (p.message || "");
  }

  if (p.running && !state.lastRunning) {
    state.lastJob = p.job;
    if (p.job === "index") {
      /* 新索引任务开始：清空网格，等检查点数据流入 */
      GRID.data = [];
      GRID.renderedOnce = false;
      GRID.lastStart = -1;
      GRID.lastEnd = -1;
      renderGridWindow();
    }
  }
  if (!p.running && state.lastRunning) {
    const job = state.lastJob;
    state.lastJob = null;
    // 任务完成后的刷新放在异步里执行，避免阻塞轮询
    onJobFinished(job).catch((e) => console.error("onJobFinished 出错:", e));
  }
  state.lastRunning = p.running;
  syncIndexGrid(p);
}

async function onJobFinished(job) {
  $("dim-select").disabled = false;
  state.indexLibId = null;
  await refreshStatus();
  if (state.view === "library" && (job === "index" || job === "model_load")) {
    await loadLibraries();
    await loadAllImages();
  }
}

async function refreshStatus() {
  const st = await api("/api/status");
  state.status = st;
  updateModelChip(st);
  updateChatStatus(st);
  return st;
}

function updateModelChip(st) {
  const sel = $("model-select");
  const btn = $("btn-model-action");
  const m = st.model;
  const specs = st.model_specs || [];

  // 填充模型规格下拉（选项变化时重建）
  const sig = specs.map((s) => s.size + (s.downloaded ? "1" : "0")).join(",");
  if (specs.length && sel.dataset.sig !== sig) {
    sel.innerHTML = "";
    for (const s of specs) {
      const opt = document.createElement("option");
      opt.value = s.size;
      opt.textContent = s.size.toUpperCase() + (s.downloaded ? "" : "（未下载）");
      sel.appendChild(opt);
    }
    sel.dataset.sig = sig;
  }
  if (specs.length && m.size) {
    sel.value = m.size;
  }

  // 更新加载/卸载按钮文字
  if (m.busy) btn.textContent = "处理中…";
  else if (m.loaded) btn.textContent = "卸载";
  else if (m.downloaded) btn.textContent = "加载";
  else btn.textContent = "下载";

  // 记录当前规格，供切换判断
  state.modelSize = m.size;
}

function updateChatStatus(st) {
  const chip = $("chat-status");
  const btnIndexAll = $("btn-index-all");
  // 优先用最新的 state.libs（loadLibraries 已更新），否则回退到传入的 st.libraries
  const libs = (state.libs && state.libs.length) ? state.libs : ((st && st.libraries) || []);
  const ids = collectLibIds();
  let count = 0;
  if (ids == null) {
    count = libs.reduce((s, l) => s + (l.count || 0), 0);
  } else {
    count = libs.filter((l) => ids.includes(l.id)).reduce((s, l) => s + (l.count || 0), 0);
  }
  chip.textContent = count > 0 ? `可检索 ${count} 张` : "暂无索引";
  chip.className = "chip " + (count > 0 ? "ok" : "warn");

  // 至少一个库有已记录的目录才可能显示重建按钮
  const hasDirs = libs.some((l) => Array.isArray(l.dirs) && l.dirs.length > 0);
  // 显示条件：刚切换过模型（提示用户为新模型补建索引），或当前模型完全没索引
  if (hasDirs && (state.modelSwitched || count === 0)) {
    btnIndexAll.classList.remove("hidden");
  } else {
    btnIndexAll.classList.add("hidden");
  }
}

function collectLibIds() {
  const allCb = document.querySelector('#lib-scope input[data-lib="all"]');
  if (allCb && allCb.checked) return null;
  return [...document.querySelectorAll('#lib-scope input[data-lib]')]
    .filter((cb) => cb.dataset.lib !== "all" && cb.checked)
    .map((cb) => cb.dataset.lib);
}

function renderLibScope() {
  const box = $("lib-scope");
  box.innerHTML = '<span class="scope-title">检索范围</span>';
  const mk = (val, text) => {
    const lab = document.createElement("label");
    lab.innerHTML = `<input type="checkbox" data-lib="${val}" checked> ${esc(text)}`;
    box.appendChild(lab);
    return lab;
  };
  mk("all", "全部");
  for (const l of state.libs) mk(l.id, l.name);
  box.querySelectorAll("input").forEach((cb) => {
    cb.addEventListener("change", () => {
      const isAll = cb.dataset.lib === "all";
      box.querySelectorAll("input").forEach((other) => {
        if (isAll) other.checked = cb.checked;
        else if (other.dataset.lib === "all") other.checked = false;
      });
      const anyLib = [...box.querySelectorAll('input[data-lib]')]
        .some((o) => o.dataset.lib !== "all" && o.checked);
      const allCb = box.querySelector('input[data-lib="all"]');
      if (!anyLib) allCb.checked = true;
      box.querySelectorAll("label").forEach((lbl) => {
        lbl.classList.toggle("checked", lbl.querySelector("input").checked);
      });
      if (state.status) updateChatStatus(state.status);
    });
    box.querySelectorAll("label").forEach((lbl) => {
      lbl.classList.toggle("checked", lbl.querySelector("input").checked);
    });
  });
}

async function loadLibraries() {
  const data = await api("/api/libraries");
  state.libs = data.libraries;
  renderLibList();
  renderLibScope();
  if (state.status) updateChatStatus(state.status);
}

function renderLibList() {
  const box = $("lib-cards");
  box.innerHTML = "";
  if (!state.libs.length) {
    box.innerHTML = '<div class="lib-empty">还没有项目库。<br>点击上方「新建库」创建，然后把图片目录索引进去。</div>';
    return;
  }
  for (const l of state.libs) {
    const card = document.createElement("div");
    card.className = "lib-card";
    card.innerHTML =
      '<div class="lib-icon">' +
      '<svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">' +
      '<path d="M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2V7z" stroke="currentColor" stroke-width="1.6"/>' +
      "</svg></div>" +
      `<div class="lib-meta"><div class="lib-name">${esc(l.name)}</div>` +
      `<div class="lib-count">${l.count || 0} 张图片</div></div>`;
    card.onclick = () => showLibrary(l.id);
    box.appendChild(card);
  }
}

function showLibs() {
  state.view = "libs";
  state.openLib = null;
  $("lib-list").classList.remove("hidden");
  $("lib-browse").classList.add("hidden");
}

function showLibrary(libId) {
  const lib = state.libs.find((l) => l.id === libId);
  if (!lib) return;
  state.view = "library";
  state.openLib = libId;
  $("browse-title").textContent = lib.name;
  $("lib-list").classList.add("hidden");
  $("lib-browse").classList.remove("hidden");
  loadAllImages();
}

/* ---------- 弹窗 ---------- */
function openModal(item) {
  $("modal-img").classList.remove("hidden");
  $("modal-img").src = item.file;
  $("modal-name").textContent = item.name || "";
  $("modal-score").textContent = item.score != null ? `相似度 ${item.score}` : "";
  $("modal-path").textContent = item.path || "";
  $("modal").classList.remove("hidden");
}
$("modal-close").onclick = () => $("modal").classList.add("hidden");
$("modal").onclick = (e) => { if (e.target === $("modal")) $("modal").classList.add("hidden"); };

/* ---------- 弹窗替代（原生 WKWebView 禁用 alert/confirm/prompt） ---------- */
let _dialogResolve = null;

function uiToast(msg) {
  const t = document.createElement("div");
  t.className = "toast";
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 3200);
}

function _showDialog(msg, withInput) {
  $("dialog-msg").textContent = msg;
  $("dialog-input").classList.toggle("hidden", !withInput);
  if (withInput) $("dialog-input").value = "";
  $("dialog").classList.remove("hidden");
  return new Promise((resolve) => { _dialogResolve = resolve; });
}
function uiConfirm(msg) { return _showDialog(msg, false); }
function uiPrompt(msg) { return _showDialog(msg, true); }

$("dialog-ok").onclick = () => {
  const withInput = !$("dialog-input").classList.contains("hidden");
  $("dialog").classList.add("hidden");
  if (_dialogResolve) _dialogResolve(withInput ? $("dialog-input").value : true);
  _dialogResolve = null;
};
$("dialog-cancel").onclick = () => {
  const withInput = !$("dialog-input").classList.contains("hidden");
  $("dialog").classList.add("hidden");
  if (_dialogResolve) _dialogResolve(withInput ? null : false);
  _dialogResolve = null;
};

/* ---------- 对话 ---------- */
function addMsg(role, html) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.innerHTML = `<div class="bubble">${html}</div>`;
  $("chat").appendChild(div);
  $("chat").scrollTop = $("chat").scrollHeight;
}

function renderResultRow(results) {
  if (!results.length) return "";
  let html = '<div class="result-row">';
  for (const r of results) {
    html += `<div class="result-item">
      <img loading="lazy" src="${r.thumb}" alt="">
      <div class="score">${r.score}</div>
    </div>`;
  }
  html += "</div>";
  return html;
}

function renderAssistantContent(m) {
  let html = "";
  if (m.mode === "search") {
    if (m.keywords) {
      html += '<div class="keywords-row">' +
        m.keywords.split(/[\s,，]+/).filter(Boolean).slice(0, 12)
          .map((k) => `<span class="keyword">${esc(k)}</span>`).join("") +
        "</div>";
    }
    if (m.reply) html += `<div>${esc(m.reply)}</div>`;
    const imgs = m.images || [];
    if (imgs.length === 1) {
      html += `<div class="ask-single"><img src="${imgs[0].file}" alt=""></div>`;
    } else if (imgs.length) {
      html += '<div class="ask-imgs">';
      imgs.forEach((it, i) => {
        const label = it.label || ("图片 " + (i + 1));
        html += `<div class="ask-img" data-ai="${i}">` +
          `<img src="${it.thumb}" style="height:84px" alt="">` +
          `<div class="ask-idx">${esc(label)}</div></div>`;
      });
      html += "</div>";
    } else {
      html += renderResultRow(m.results || []);
      if (!(m.results || []).length) html += "<div>没有找到匹配的图片。</div>";
    }
  } else {
    if (m.reply) html += `<div>${esc(m.reply)}</div>`;
    const imgs = m.images || [];
    if (imgs.length === 1) {
      html += `<div class="ask-single"><img src="${imgs[0].file}" alt=""></div>`;
    } else if (imgs.length) {
      html += '<div class="ask-imgs">';
      imgs.forEach((it, i) => {
        const label = it.label || ("图片 " + (i + 1));
        html += `<div class="ask-img" data-ai="${i}">` +
          `<img src="${it.thumb}" style="height:84px" alt="">` +
          `<div class="ask-idx">${esc(label)}</div></div>`;
      });
      html += "</div>";
    }
  }
  return html;
}

function appendAssistantMsg(m) {
  const bubble = document.createElement("div");
  bubble.className = "msg assistant";
  bubble.innerHTML = `<div class="bubble">${renderAssistantContent(m)}</div>`;
  bubble.querySelectorAll(".result-item").forEach((el, i) => {
    el.onclick = () => openModal(m.results[i]);
  });
  bubble.querySelectorAll(".ask-img").forEach((el, i) => {
    el.onclick = () => openModal((m.images || [])[i]);
  });
  bubble.querySelectorAll(".ask-img").forEach((el, i) => {
    el.onclick = () => openModal(m.images[i]);
  });
  bubble.querySelectorAll(".ask-single").forEach((el) => {
    el.onclick = () => openModal(m.images[0]);
  });
  $("chat").appendChild(bubble);
  $("chat").scrollTop = $("chat").scrollHeight;
}

async function loadHistory(sid) {
  $("chat").innerHTML = "";
  const data = await api(`/api/sessions/${sid}/messages`);
  for (const m of data.messages) {
    if (m.role === "user") addMsg("user", esc(m.text));
    else appendAssistantMsg(m);
  }
}

async function refreshSessionTitles() {
  const data = await api("/api/sessions");
  const sel = $("session-select");
  const current = state.sessionId;
  sel.innerHTML = "";
  for (const s of data.sessions) {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = s.title;
    sel.appendChild(opt);
  }
  if (current && data.sessions.some((s) => s.id === current)) sel.value = current;
}

async function loadSessions(selectId) {
  const data = await api("/api/sessions");
  if (!data.sessions.length) {
    const meta = await api("/api/sessions", { method: "POST" });
    data.sessions = [meta];
  }
  state.sessionId = (selectId && data.sessions.some((s) => s.id === selectId))
    ? selectId : data.sessions[0].id;
  await refreshSessionTitles();
  $("session-select").value = state.sessionId;
  await loadHistory(state.sessionId);
}

async function sendChat() {
  const input = $("msg-input");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  addMsg("user", esc(text));
  const typing = document.createElement("div");
  typing.className = "msg assistant";
  typing.innerHTML = '<div class="bubble typing-bubble">' +
    '<span class="spinner"></span><span class="typing-text">正在思考</span>' +
    '<span class="typing-dots"><span>.</span><span>.</span><span>.</span></span></div>';
  $("chat").appendChild(typing);
  $("chat").scrollTop = $("chat").scrollHeight;
  try {
    const r = await api("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: text,
        session_id: state.sessionId,
        mode: "auto",
        lib_ids: collectLibIds(),
      }),
    });
    typing.remove();
    state.sessionId = r.session_id;
    /* 渲染模式跟随后端返回的实际意图（auto 模式下后端可能返回 ask） */
    appendAssistantMsg({
      mode: r.mode === "ask" ? "ask" : "search",
      keywords: r.keywords,
      reply: r.reply,
      results: r.results || [],
      images: r.images || [],
    });
    if (r.mode !== "ask") await refreshSessionTitles();
  } catch (e) {
    typing.innerHTML = `<div class="bubble">${esc("出错了：" + e.message)}</div>`;
  }
}

/* ---------- 左右面板比例拖拽 ---------- */
const split = { dragging: false, startX: 0, startW: 0 };
const RIGHT_MIN = 320, LEFT_MIN = 360;

function applyGridResize() {
  computeGridMetrics();
  rebuildLayout();
  renderGridWindow();
}

$("splitter").addEventListener("mousedown", (e) => {
  split.dragging = true;
  split.startX = e.clientX;
  split.startW = $("panel-right").getBoundingClientRect().width;
  document.body.classList.add("resizing");
  e.preventDefault();
});
document.addEventListener("mousemove", (e) => {
  if (!split.dragging) return;
  const layout = document.querySelector(".layout");
  const maxW = layout.getBoundingClientRect().width - LEFT_MIN - 22;
  const w = Math.min(Math.max(split.startW - (e.clientX - split.startX), RIGHT_MIN), maxW);
  $("panel-right").style.width = w + "px";
  applyGridResize();
});
document.addEventListener("mouseup", () => {
  if (!split.dragging) return;
  split.dragging = false;
  document.body.classList.remove("resizing");
  try {
    localStorage.setItem("pf_right_width", String(Math.round($("panel-right").getBoundingClientRect().width)));
  } catch (_) { /* ignore */ }
});

/* ---------- 事件绑定 ---------- */
$("btn-send").onclick = sendChat;
$("msg-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendChat();
});
$("session-select").onchange = async () => {
  state.sessionId = $("session-select").value;
  await loadHistory(state.sessionId);
};
$("btn-new-chat").onclick = async () => {
  try {
    const meta = await api("/api/sessions", { method: "POST" });
    await loadSessions(meta.id);
  } catch (e) {
    uiToast("新建失败：" + e.message);
  }
};
$("btn-del-chat").onclick = async () => {
  if (!state.sessionId) return;
  if (!(await uiConfirm("确定删除当前对话？"))) return;
  try {
    await api(`/api/sessions/${state.sessionId}`, { method: "DELETE" });
    await loadSessions();
  } catch (e) {
    uiToast("删除失败：" + e.message);
  }
};

$("btn-scan").onclick = async () => {
  const path = $("path-input").value.trim();
  if (!path) return;
  try {
    const r = await api("/api/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
    });
    $("scan-info").textContent = `发现 ${r.total_files} 个图片文件，历史已收录 ${r.known_images} 张`;
  } catch (e) {
    $("scan-info").textContent = "扫描失败：" + e.message;
  }
};

$("btn-index").onclick = async () => {
  const path = $("path-input").value.trim();
  if (!path) { uiToast("请先输入目录路径"); return; }
  const libId = state.openLib;
  if (!libId) { uiToast("请先从库列表进入一个项目库"); return; }
  const dim = parseInt($("dim-select").value, 10);
  const force = $("force-check").checked;
  try {
    await api("/api/index", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path, dim, force, lib_id: libId }),
    });
    state.indexLibId = libId;
    $("scan-info").textContent = "已开始建索引";
  } catch (e) {
    $("scan-info").textContent = "启动失败：" + e.message;
  }
};

// 用当前模型对库已记录的目录重新建索引
async function reindexCurrentLib() {
  const lib = (state.libs || []).find((l) => l.id === state.openLib);
  if (!lib || !Array.isArray(lib.dirs) || !lib.dirs.length) {
    uiToast("该库没有记录的图片目录");
    return;
  }
  const dim = parseInt($("dim-select").value, 10);
  try {
    // 依次对每个目录建索引
    for (const dir of lib.dirs) {
      await api("/api/index", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: dir, dim, force: false, lib_id: lib.id }),
      });
    }
    state.indexLibId = lib.id;
    state.modelSwitched = false;
    if (state.status) updateChatStatus(state.status);
    $("scan-info").textContent = "已开始用当前模型重新建索引";
    uiToast("已开始重新建索引，进度见右上角");
  } catch (e) {
    uiToast("重建失败：" + e.message);
  }
}

// 一键重建：对所有有目录记录的库，用当前模型批量建索引
async function reindexAllLibs() {
  const libs = (state.libs || []).filter((l) => Array.isArray(l.dirs) && l.dirs.length > 0);
  if (!libs.length) {
    uiToast("没有可重建索引的库（缺少目录记录）");
    return;
  }
  const dim = parseInt($("dim-select").value, 10);
  const total = libs.reduce((s, l) => s + l.dirs.length, 0);
  try {
    let done = 0;
    for (const lib of libs) {
      for (const dir of lib.dirs) {
        await api("/api/index", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path: dir, dim, force: false, lib_id: lib.id }),
        });
        done += 1;
        $("scan-info").textContent = `已提交 ${done}/${total} 个目录`;
      }
    }
    uiToast(`已开始为 ${libs.length} 个库重建索引，进度见右上角`);
    state.modelSwitched = false;
    if (state.status) updateChatStatus(state.status);
    if (state.view === "library") await loadAllImages();
  } catch (e) {
    uiToast("重建失败：" + e.message);
  }
}

$("btn-index-all").onclick = reindexAllLibs;

$("dim-select").onchange = async () => {
  state.dim = parseInt($("dim-select").value, 10);
  await loadAllImages();
};

$("btn-back").onclick = () => showLibs();

$("btn-new-lib").onclick = async () => {
  const name = await uiPrompt("输入项目库名称");
  if (!name || !name.trim()) return;
  try {
    const lib = await api("/api/libraries", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name.trim() }),
    });
    await loadLibraries();
    showLibrary(lib.id);
    await refreshStatus();
  } catch (e) {
    uiToast("新建失败：" + e.message);
  }
};

$("btn-del-lib").onclick = async () => {
  const libId = state.openLib;
  if (!libId) return;
  const lib = state.libs.find((l) => l.id === libId);
  if (!(await uiConfirm(`确定删除项目库「${lib ? lib.name : libId}」？\n其中的索引与元数据会被删除，图片原文件不受影响。`))) return;
  try {
    await api(`/api/libraries/${libId}`, { method: "DELETE" });
    await loadLibraries();
    showLibs();
    await refreshStatus();
  } catch (e) {
    uiToast("删除失败：" + e.message);
  }
};

/* 网格滚动与点击（事件委托） */
$("grid").addEventListener("scroll", () => renderGridWindow());
$("grid").addEventListener("click", (e) => {
  const el = e.target.closest(".grid-item");
  if (!el) return;
  const it = GRID.byMd5.get(el.dataset.md5);
  if (it) openModal(it);
});
window.addEventListener("resize", () => {
  applyGridResize();
});

// 模型下拉切换：选中不同规格时触发切换
$("model-select").onchange = async () => {
  const target = $("model-select").value;
  if (!target || target === state.modelSize) return;
  try {
    const st = await refreshStatus();
    const spec = (st.model_specs || []).find((s) => s.size === target);
    if (!spec) return;
    if (!spec.downloaded) {
      uiToast(`${target.toUpperCase()} 模型尚未下载`);
      // 还原选择
      await refreshStatus();
      return;
    }
    await api("/api/model/switch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ size: target }),
    });
    uiToast(`正在切换到 ${target.toUpperCase()} 模型…`);
    await refreshStatus();
    // 主动等待模型加载完成，然后刷新库列表与网格
    await waitModelReady(target);
    state.modelSwitched = true;
    await loadLibraries();
    if (state.view === "library") await loadAllImages();
    uiToast(`${target.toUpperCase()} 模型已就绪`);
  } catch (e) {
    uiToast("切换失败：" + e.message);
    await refreshStatus();
  }
};

// 轮询等待目标模型加载完成（最多 180 秒）
async function waitModelReady(targetSize, timeoutMs = 180000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const st = await api("/api/status");
      if (st.model.size === targetSize && st.model.loaded) return;
    } catch (_) { /* 继续等待 */ }
    await new Promise((r) => setTimeout(r, 2000));
  }
}

// 加载/卸载/下载按钮
$("btn-model-action").onclick = async () => {
  try {
    const st = await refreshStatus();
    if (!st.model.downloaded) {
      await api("/api/model/download", { method: "POST" });
      uiToast("已开始下载模型，进度见右上角");
    } else if (!st.model.loaded && !st.model.busy) {
      await api("/api/model/load", { method: "POST" });
      uiToast("正在加载模型，请稍候");
    } else if (st.model.loaded) {
      await api("/api/model/unload", { method: "POST" });
    }
    await refreshStatus();
  } catch (e) {
    uiToast("操作失败：" + e.message);
  }
};

/* ---------- 初始化 ---------- */
async function init() {
  const st = await refreshStatus();
  const sel = $("dim-select");
  for (const d of st.allowed_dims) {
    const opt = document.createElement("option");
    opt.value = d;
    opt.textContent = d;
    if (d === st.default_dim) opt.selected = true;
    sel.appendChild(opt);
  }
  state.dim = st.default_dim;
  try {
    const saved = parseInt(localStorage.getItem("pf_right_width"), 10);
    if (saved >= RIGHT_MIN) $("panel-right").style.width = saved + "px";
  } catch (_) { /* ignore */ }
  try { await loadLibraries(); } catch (_) { /* ignore */ }
  const defaultLib = state.libs.find((l) => l.name === "默认库") || state.libs[0];
  if (defaultLib) showLibrary(defaultLib.id);
  else showLibs();
  try { await loadSessions(); } catch (_) { /* ignore */ }
  setInterval(async () => {
    try { updateProgress(await api("/api/progress")); } catch (_) { /* ignore */ }
  }, 1200);
}

init();
