import {
  dateKey,
  localDay,
  monthGrid,
  monthRange,
  onDay,
  editorEvent,
  compareRows,
  timeLabel,
  isCalendarDay,
  restoreDay,
} from "./calendar_model.mjs";

const $ = (id) => document.getElementById(id);
let token = null;
async function request(path, options = {}, retry = true) {
  if (!token) {
    const response = await fetch("/api/session", {
      signal: AbortSignal.timeout(15000),
    });
    if (!response.ok) throw new Error("无法连接本地日历，请检查服务后刷新。");
    token = (await response.json()).token;
  }
  const response = await fetch(path, {
    ...options,
    signal: AbortSignal.timeout(20000),
    headers: {
      "X-Calendar-Token": token,
      "X-Demo-Request": "1",
      "Content-Type": "application/json",
      ...options.headers,
    },
  });
  if (response.status === 403 && retry) {
    const data = await response.json();
    if (data.code === "session_expired") {
      token = null;
      return request(path, options, false);
    }
    throw new Error(data.error || "日历访问被拒绝。");
  }
  if (!response.ok) {
    const data = await response.json();
    const error = new Error(data.error || "日历操作失败，请稍后重试。");
    error.status = response.status;
    throw error;
  }
  return response;
}
function showStatus(text, error = false) {
  $("calendar-status").textContent = text;
  $("calendar-status").classList.toggle("error", error);
}
function downloadBlob(blob, name) {
  const url = URL.createObjectURL(blob),
    link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function switchView(view) {
  const calendar = view === "calendar";
  $("calendar-view").hidden = !calendar;
  $("screenshot-view").hidden = calendar;
  $("calendar-tab").setAttribute("aria-pressed", String(calendar));
  $("screenshot-tab").setAttribute("aria-pressed", String(!calendar));
  if (calendar) refresh();
}
window.switchCalendarView = switchView;
$("calendar-tab").onclick = () => switchView("calendar");
$("screenshot-tab").onclick = () => switchView("screenshot");
const zone = Intl.DateTimeFormat().resolvedOptions().timeZone;
$("calendar-zone").textContent = zone ? `（${zone}）` : "";

const VIEW_DAY_KEY = "wepm-calendar.selected-day";
function savedViewDay() {
  try {
    return localStorage.getItem(VIEW_DAY_KEY);
  } catch {
    return null;
  }
}
let selected = restoreDay(location.hash, savedViewDay()),
  year = localDay(selected).getFullYear(),
  month = localDay(selected).getMonth();
function persistViewDay() {
  // This is a view preference only. Events remain in the server's SQLite file.
  try {
    localStorage.setItem(VIEW_DAY_KEY, selected);
  } catch {
    /* Storage may be disabled. */
  }
  try {
    const url = new URL(location.href);
    url.hash = new URLSearchParams({ date: selected }).toString();
    history.replaceState(history.state, "", url);
  } catch {
    /* Calendar saving still works without history access. */
  }
}
function setViewDay(key) {
  if (!isCalendarDay(key)) return false;
  const date = localDay(key);
  selected = key;
  year = date.getFullYear();
  month = date.getMonth();
  persistViewDay();
  return true;
}
function showEventDay(event) {
  setViewDay(event.all_day ? event.start : dateKey(new Date(event.start)));
}
let records = [],
  revision = 0,
  loading = false;
const dateFormat = new Intl.DateTimeFormat("zh-CN", {
  month: "long",
  day: "numeric",
  weekday: "long",
});
const clockFormat = new Intl.DateTimeFormat("zh-CN", {
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});
function dayRecords(key) {
  return records.filter((row) => onDay(row.event, key)).sort(compareRows);
}
function text(tag, value, className) {
  const node = document.createElement(tag);
  node.textContent = value;
  if (className) node.className = className;
  return node;
}
function render() {
  $("month-heading").textContent = `${year} 年 ${month + 1} 月`;
  const today = dateKey(new Date()),
    grid = document.createDocumentFragment();
  for (const key of monthGrid(year, month)) {
    const day = localDay(key),
      cell = document.createElement("div");
    cell.className = "month-cell";
    cell.title = `${key} · 点击添加日程`;
    cell.onclick = (event) => {
      // Event chips and the overflow button retain their own actions.
      if (event.target.closest("button:not(.day-number)")) return;
      selectDay(key);
      openEditor();
    };
    cell.classList.toggle("outside-month", day.getMonth() !== month);
    cell.classList.toggle("selected-day", key === selected);
    const button = text("button", String(day.getDate()), "day-number");
    button.type = "button";
    button.dataset.day = key;
    button.setAttribute(
      "aria-label",
      `${key}${key === today ? " 今天" : ""}，添加日程`,
    );
    button.setAttribute("aria-pressed", String(key === selected));
    if (key === today) button.setAttribute("aria-current", "date");
    button.tabIndex = key === selected ? 0 : -1;
    button.onkeydown = (event) => {
      const delta = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -7, ArrowDown: 7 }[
        event.key
      ];
      if (!delta) return;
      event.preventDefault();
      const next = localDay(key);
      next.setDate(next.getDate() + delta);
      selectDay(dateKey(next));
      $("month-grid").querySelector(`[data-day="${selected}"]`)?.focus();
    };
    cell.append(button);
    const rows = loading ? [] : dayRecords(key);
    for (const row of rows.slice(0, 2)) {
      const chip = text(
        "button",
        (row.event.all_day
          ? ""
          : clockFormat.format(new Date(row.event.start)) + " ") +
          row.event.title,
        "event-chip",
      );
      chip.type = "button";
      chip.title = row.event.title;
      chip.onclick = () => openEditor(row.id);
      cell.append(chip);
    }
    if (rows.length > 2) {
      const more = text("button", `还有 ${rows.length - 2} 项`, "more-events");
      more.type = "button";
      more.onclick = () => {
        selectDay(key);
        $("day-heading").focus();
      };
      cell.append(more);
    }
    grid.append(cell);
  }
  $("month-grid").replaceChildren(grid);
  $("day-heading").textContent = dateFormat.format(localDay(selected));
  $("day-heading").tabIndex = -1;
  const rows = loading ? [] : dayRecords(selected);
  $("day-count").textContent = loading ? "正在读取…" : `${rows.length} 项日程`;
  const agenda = document.createDocumentFragment();
  if (!rows.length)
    agenda.append(
      text(
        "p",
        loading
          ? "正在读取本地日程…"
          : "这一天还没有安排。可从截图保存，或直接新建。",
        "agenda-empty",
      ),
    );
  for (const row of rows) {
    const item = document.createElement("button");
    item.type = "button";
    item.className = "agenda-event";
    item.append(
      text("span", timeLabel(row.event, selected), "agenda-time"),
      text("strong", row.event.title),
    );
    if (row.event.location)
      item.append(text("span", row.event.location, "agenda-location"));
    item.onclick = () => openEditor(row.id);
    agenda.append(item);
  }
  $("day-agenda").replaceChildren(agenda);
}
function selectDay(key) {
  const previousYear = year,
    previousMonth = month;
  if (!setViewDay(key)) return;
  if (year !== previousYear || month !== previousMonth) refresh();
  else render();
}
window.addEventListener("hashchange", () =>
  selectDay(restoreDay(location.hash, savedViewDay())),
);
async function refresh(message) {
  const ticket = ++revision;
  loading = true;
  render();
  showStatus("正在读取本地日历…");
  try {
    const query = new URLSearchParams(monthRange(year, month));
    const response = await request("/api/events?" + query);
    const data = await response.json();
    if (ticket !== revision) return;
    records = data.events;
    showStatus(
      data.truncated
        ? "本月范围超过 1000 项，仅显示前 1000 项；完整数据可通过备份导出。"
        : message || "已读取本机保存的日程。",
      data.truncated,
    );
  } catch (error) {
    if (ticket !== revision) return;
    records = [];
    showStatus(error.message || "读取失败，请检查本地服务并刷新。", true);
  } finally {
    if (ticket === revision) {
      loading = false;
      render();
    }
  }
}
function navigate(delta) {
  const date = localDay(
    `${String(year).padStart(4, "0")}-${String(month + 1).padStart(2, "0")}-01`,
  );
  date.setMonth(month + delta);
  if (date.getFullYear() < 2 || date.getFullYear() > 9998) return;
  setViewDay(dateKey(date));
  refresh();
}
$("month-prev").onclick = () => navigate(-1);
$("month-next").onclick = () => navigate(1);
$("month-today").onclick = () => {
  setViewDay(dateKey(new Date()));
  refresh();
};
$("calendar-refresh").onclick = () => refresh();

let editing = null,
  editorTicket = 0,
  saving = false,
  timedCache = {};
function editorMode(allDay, restore = false) {
  for (const key of ["start", "end"]) {
    const input = $("cal-" + key),
      value = input.value;
    if (allDay && value.includes("T")) timedCache[key] = value;
    input.type = allDay ? "date" : "datetime-local";
    input.step = "1";
    input.value = allDay
      ? value.split("T")[0]
      : restore && value && !value.includes("T")
        ? timedCache[key]?.startsWith(value + "T")
          ? timedCache[key]
          : value + "T00:00"
        : value;
  }
  $("cal-zone-group").hidden = allDay;
  $("cal-zone-help").hidden = allDay;
  $("cal-offset").disabled = allDay;
  $("cal-end-label").textContent = allDay ? "结束日期（含当天）" : "结束";
}
function validateEditor() {
  const start = $("cal-start").value,
    end = $("cal-end").value;
  $("cal-end").setCustomValidity(
    start && end && ($("cal-all-day").checked ? end < start : end <= start)
      ? "请检查起止时间；全天日程结束日期包含当天。"
      : "",
  );
}
function editorBusy(value) {
  saving = value;
  $("calendar-fields").disabled = value;
  for (const id of [
    "calendar-save",
    "calendar-delete",
    "calendar-ics",
    "editor-close",
  ])
    $(id).disabled = value;
}
async function openEditor(id = null) {
  const ticket = ++editorTicket;
  editorBusy(false);
  timedCache = {};
  editing = null;
  $("calendar-form").reset();
  $("cal-start").setCustomValidity("");
  $("cal-end").setCustomValidity("");
  $("editor-heading").textContent = id ? "编辑日程" : "新建日程";
  $("editor-status").textContent = id ? "正在读取…" : "";
  $("editor-status").classList.remove("error");
  $("calendar-delete").hidden = true;
  $("calendar-ics").hidden = true;
  $("cal-all-day").checked = true;
  editorMode(true);
  $("cal-start").value = selected;
  $("cal-end").value = selected;
  if (!$("calendar-editor").open) $("calendar-editor").showModal();
  if (!id) {
    editing = { id: crypto.randomUUID(), version: null };
    $("cal-title").focus();
    return;
  }
  editorBusy(true);
  // A loading dialog can still be closed; stale responses must not reopen it.
  $("editor-close").disabled = false;
  try {
    const row = await (await request("/api/events/" + id)).json();
    if (ticket !== editorTicket || !$("calendar-editor").open) return;
    editing = { id: row.id, version: row.version };
    const value = editorEvent(row.event);
    $("cal-all-day").checked = value.all_day;
    editorMode(value.all_day);
    for (const key of ["title", "location", "start", "end", "notes"])
      $("cal-" + key).value = value[key] || "";
    $("cal-offset").value = value.utc_offset || "+08:00";
    $("calendar-delete").hidden = false;
    $("calendar-ics").hidden = false;
    $("editor-status").textContent = "修改后点击保存。";
    $("cal-title").focus();
  } catch (error) {
    if (ticket === editorTicket) {
      $("editor-status").textContent = error.message;
      $("editor-status").classList.add("error");
    }
  } finally {
    if (ticket === editorTicket) {
      editorBusy(false);
      $("calendar-save").disabled = !editing;
    }
  }
}
function closeEditor() {
  if (saving && $("editor-close").disabled) return;
  editorTicket++;
  $("calendar-editor").close();
}
$("editor-close").onclick = closeEditor;
$("calendar-editor").addEventListener("cancel", (event) => {
  event.preventDefault();
  closeEditor();
});
$("calendar-new").onclick = () => openEditor();
$("day-new").onclick = () => openEditor();
$("cal-all-day").onchange = () => {
  editorMode($("cal-all-day").checked, true);
  validateEditor();
};
$("calendar-form").addEventListener("input", validateEditor);
$("calendar-form").onsubmit = async (event) => {
  event.preventDefault();
  validateEditor();
  if (saving || !editing || !$("calendar-form").reportValidity()) return;
  const payload = {
    confirmed: true,
    all_day: $("cal-all-day").checked,
    utc_offset: $("cal-offset").value,
  };
  for (const key of ["title", "location", "start", "end", "notes"])
    payload[key] = $("cal-" + key).value;
  editorBusy(true);
  try {
    const row = await save(editing, payload);
    showEventDay(row.event);
    $("calendar-editor").close();
    editorTicket++;
    await refresh("日程已保存到本机。");
  } catch (error) {
    $("editor-status").textContent = error.message;
    $("editor-status").classList.add("error");
  } finally {
    editorBusy(false);
  }
};
$("calendar-delete").onclick = async () => {
  if (
    saving ||
    !editing?.version ||
    !confirm("确定删除这条日程？此操作无法撤销。")
  )
    return;
  editorBusy(true);
  try {
    await request("/api/events/" + editing.id, {
      method: "DELETE",
      body: JSON.stringify({ version: editing.version }),
    });
    $("calendar-editor").close();
    editorTicket++;
    await refresh("日程已删除。");
  } catch (error) {
    $("editor-status").textContent = error.message;
    $("editor-status").classList.add("error");
  } finally {
    editorBusy(false);
  }
};
$("calendar-ics").onclick = async () => {
  if (saving || !editing?.version) return;
  editorBusy(true);
  try {
    downloadBlob(
      await (await request("/api/events/" + editing.id + "/ics")).blob(),
      "event.ics",
    );
    $("editor-status").textContent =
      "已导出已保存的版本；未保存的修改不会包含在文件中。";
  } catch (error) {
    $("editor-status").textContent = error.message;
  } finally {
    editorBusy(false);
  }
};
$("calendar-backup").onclick = async () => {
  $("calendar-backup").disabled = true;
  try {
    downloadBlob(
      await (await request("/api/backup")).blob(),
      "calendar-backup.json",
    );
    showStatus("已导出全部日程和备注，请妥善保管备份。");
  } catch (error) {
    showStatus(error.message, true);
  } finally {
    $("calendar-backup").disabled = false;
  }
};
async function save(identity, event) {
  const existing = Number.isInteger(identity.version);
  const response = await request(
    "/api/events" + (existing ? "/" + identity.id : ""),
    {
      method: existing ? "PUT" : "POST",
      body: JSON.stringify(
        existing
          ? { version: identity.version, event }
          : { id: identity.id, event },
      ),
    },
  );
  const row = await response.json();
  identity.version = row.version;
  return row;
}
window.calendarClient = {
  async saveDraft(identity, event) {
    const row = await save(identity, event);
    showEventDay(row.event);
    await refresh("截图日程已保存，可在日历中打开修改。");
    return row;
  },
};
persistViewDay();
refresh();
