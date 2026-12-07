"use strict";
const $ = (id) => document.getElementById(id);
const fields = ["title", "location", "start", "end", "notes"];
fetch("/health")
  .then((response) => response.json())
  .then((info) => {
    if (info.device === "cuda:0")
      $("runtime-status").textContent = "本地 · GPU";
    else if (info.device === "cpu")
      $("runtime-status").textContent = "本地 · CPU";
    else if (info.inference_ready === false) {
      $("runtime-status").textContent = "本地 · 纯日历模式";
      setStatus(
        "纯日历模式无需加载模型。识别图片请用 --model 重新启动；已有日程仍可查看和编辑。",
      );
    }
  })
  .catch(() => {});
let selected = null,
  previewUrl = null,
  busy = false,
  generation = 0,
  timer = null;
let timedCache = {},
  dragDepth = 0;
let savedDraft = { id: crypto.randomUUID(), version: null };

function setStatus(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}
function invalidate() {
  $("export-status").textContent = "";
  updateExports();
}
function updateExports() {
  $("end").setCustomValidity("");
  if (
    $("start").value &&
    $("end").value &&
    ($("all-day").checked
      ? $("end").value < $("start").value
      : $("end").value <= $("start").value)
  ) {
    $("end").setCustomValidity(
      "结束日期或时间需要晚于开始；全天日程可以是同一天。",
    );
  }
  const enabled =
    !busy &&
    !!selected &&
    ["title", "start", "end"].every((key) => $(key).value.trim()) &&
    $("event-form").checkValidity();
  $("export-ics").disabled = !enabled;
  $("export-json").disabled = !enabled;
  $("save-calendar").disabled = !enabled;
}
function setDateMode(allDay, restore = false) {
  for (const key of ["start", "end"]) {
    const value = $(key).value;
    if (allDay && value.includes("T")) timedCache[key] = value;
    $(key).type = allDay ? "date" : "datetime-local";
    $(key).step = "1";
    if (allDay) $(key).value = value.split("T")[0];
    else if (restore && value && !value.includes("T"))
      $(key).value = timedCache[key]?.startsWith(value + "T")
        ? timedCache[key]
        : value + "T00:00";
    else $(key).value = value;
  }
  $("timezone-group").hidden = allDay;
  $("utc-offset").disabled = allDay;
  $("end-label").textContent = allDay ? "结束日期（含当天）" : "结束";
}
function clearDraft() {
  savedDraft = { id: crypto.randomUUID(), version: null };
  $("save-calendar").textContent = "保存到日历";
  for (const key of fields) $(key).value = "";
  timedCache = {};
  $("all-day").checked = false;
  setDateMode(false);
  for (const key of [
    "source-start",
    "source-end",
    "source-period",
    "registration",
  ])
    $(key).textContent = "—";
  $("raw-text").textContent = "尚无识别结果";
  $("warnings").replaceChildren();
  $("evidence").open = false;
  invalidate();
}
function setBusy(value) {
  busy = value;
  document.body.classList.toggle("loading", value);
  $("image").disabled = value;
  for (const id of ["capture-image", "paste-image"]) $(id).disabled = value;
  document
    .querySelectorAll("[data-sample]")
    .forEach((button) => (button.disabled = value));
  $("extract").disabled = value || !selected;
  $("fields").disabled = value || !selected;
  updateExports();
}
function choose(file) {
  if (busy) return false;
  window.switchCalendarView?.("screenshot");
  $("image").value = "";
  generation++;
  clearDraft();
  selected = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  $("zoom").hidden = true;
  $("placeholder").hidden = false;
  $("preview").removeAttribute("src");
  $("large-preview").removeAttribute("src");
  $("file-name").textContent = "尚未选择图片";
  if (
    !file ||
    !["image/png", "image/jpeg", "image/webp"].includes(file.type) ||
    file.size > 8 * 1024 * 1024 ||
    !file.size
  ) {
    setStatus("请选择不超过 8 MiB 的 PNG、JPEG 或 WebP 图片。", true);
    setBusy(false);
    return false;
  }
  selected = file;
  previewUrl = URL.createObjectURL(file);
  $("preview").src = previewUrl;
  $("large-preview").src = previewUrl;
  $("zoom").hidden = false;
  $("placeholder").hidden = true;
  $("file-name").textContent = file.name;
  setStatus("图片已就绪。点击识别，识别结果可直接修改。");
  setBusy(false);
  return true;
}
$("image").addEventListener("change", (event) => choose(event.target.files[0]));
document.querySelectorAll("[data-sample]").forEach((button) => {
  button.addEventListener("click", async () => {
    if (busy) return;
    const ticket = ++generation;
    invalidate();
    try {
      const response = await fetch(
        "/samples/" + button.dataset.sample + ".png",
      );
      if (!response.ok) throw new Error("示例加载失败，请尝试上传本地图片。");
      const blob = await response.blob();
      if (ticket !== generation || busy) return;
      $("image").value = "";
      choose(
        new File([blob], button.dataset.sample + ".png", { type: "image/png" }),
      );
    } catch (error) {
      if (ticket === generation) setStatus(error.message, true);
    }
  });
});
async function extractImage() {
  if (!selected || busy) return;
  const ticket = generation;
  clearDraft();
  setBusy(true);
  const started = Date.now();
  setStatus("正在本地识别，请稍候。");
  timer = setInterval(
    () =>
      setStatus(
        "正在本地识别 · 已等待 " +
          Math.floor((Date.now() - started) / 1000) +
          " 秒",
      ),
    1000,
  );
  try {
    const response = await fetch("/extract", {
      method: "POST",
      headers: { "Content-Type": selected.type, "X-Demo-Request": "1" },
      body: selected,
      signal: AbortSignal.timeout(300000),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "识别失败，请重试。");
    if (ticket !== generation) return;
    $("all-day").checked = !!data.all_day;
    setDateMode(!!data.all_day);
    for (const key of ["title", "location", "start", "end"])
      $(key).value = data[key] || "";
    timedCache = data.timed_values || {};
    $("source-start").textContent = data.source.start || "未提供";
    $("source-end").textContent = data.source.end || "未提供";
    $("source-period").textContent = data.source.period || "未提供";
    $("registration").textContent = data.registration || "未提供";
    $("raw-text").textContent = data.raw_text;
    const list = document.createElement("ul");
    for (const warning of data.warnings) {
      const item = document.createElement("li");
      item.textContent = warning;
      list.append(item);
    }
    $("warnings").replaceChildren(list);
    $("evidence").open = !data.start || !data.end;
    setStatus(
      "识别完成 · " +
        ((Date.now() - started) / 1000).toFixed(1) +
        " 秒。可直接修改结果并下载。",
    );
  } catch (error) {
    setStatus(
      error.name === "TimeoutError"
        ? "等待超过 5 分钟。模型可能仍在处理，请查看终端并稍后重试。"
        : error.message,
      true,
    );
  } finally {
    clearInterval(timer);
    timer = null;
    setBusy(false);
    invalidate();
  }
}
$("extract").addEventListener("click", extractImage);
$("all-day").addEventListener("change", (event) => {
  setDateMode(event.target.checked, true);
  invalidate();
});
$("event-form").addEventListener("input", invalidate);
$("event-form").addEventListener("submit", (event) => {
  event.preventDefault();
  download("ics");
});
$("export-json").addEventListener("click", () => download("json"));
$("save-calendar").addEventListener("click", async () => {
  if (busy || !$("event-form").reportValidity()) return;
  const event = {
    confirmed: true,
    all_day: $("all-day").checked,
    utc_offset: $("utc-offset").value,
  };
  for (const key of fields) event[key] = $(key).value;
  setBusy(true);
  $("export-status").classList.remove("error");
  try {
    if (!window.calendarClient) throw new Error("日历尚未加载，请刷新后重试。");
    await window.calendarClient.saveDraft(savedDraft, event);
    $("save-calendar").textContent = "更新已保存日程";
    $("export-status").textContent =
      "已保存到本机日历。可切换到‘我的日历’查看和修改。";
  } catch (error) {
    $("export-status").textContent = error.message;
    $("export-status").classList.add("error");
  } finally {
    setBusy(false);
  }
});
async function download(format) {
  if (busy || !$("event-form").reportValidity()) return;
  const event = {
    confirmed: true,
    all_day: $("all-day").checked,
    utc_offset: $("utc-offset").value,
  };
  for (const key of fields) event[key] = $(key).value;
  setBusy(true);
  $("export-status").classList.remove("error");
  try {
    const response = await fetch("/export", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Demo-Request": "1" },
      body: JSON.stringify({ format, event }),
    });
    if (!response.ok) {
      const data = await response.json();
      throw new Error(data.error || "导出失败，请检查字段。");
    }
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = url;
    link.download = "event." + format;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    $("export-status").textContent = "已生成 " + link.download + "。";
  } catch (error) {
    $("export-status").textContent = error.message;
    $("export-status").classList.add("error");
  } finally {
    setBusy(false);
  }
}
function isFileDrag(event) {
  return Array.from(event.dataTransfer?.types || []).includes("Files");
}
document.addEventListener("dragenter", (event) => {
  if (!isFileDrag(event)) return;
  event.preventDefault();
  dragDepth++;
  if (!busy) $("source-panel").classList.add("is-dragover");
});
document.addEventListener("dragover", (event) => {
  if (!isFileDrag(event)) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = busy ? "none" : "copy";
});
document.addEventListener("dragleave", (event) => {
  if (!isFileDrag(event)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) $("source-panel").classList.remove("is-dragover");
});
document.addEventListener("drop", (event) => {
  if (!isFileDrag(event)) return;
  event.preventDefault();
  dragDepth = 0;
  $("source-panel").classList.remove("is-dragover");
  if (busy) {
    setStatus("正在处理当前图片，请完成后再拖入。");
    return;
  }
  const files = event.dataTransfer.files;
  if (files.length !== 1) {
    setStatus("请一次拖入一张图片。", true);
    return;
  }
  $("image").value = "";
  choose(files[0]);
});
document.addEventListener("paste", (event) => {
  const images = Array.from(event.clipboardData?.files || []).filter((file) =>
    file.type.startsWith("image/"),
  );
  if (!images.length) return;
  event.preventDefault();
  if (busy) return;
  if (images.length !== 1) {
    setStatus("请一次粘贴一张截图。", true);
    return;
  }
  if (choose(images[0])) extractImage();
});
$("paste-image").addEventListener("click", async () => {
  if (busy) return;
  if (!navigator.clipboard?.read) {
    setStatus("请用系统截图工具截图，再按 Ctrl+V 粘贴。");
    return;
  }
  let file;
  setBusy(true);
  try {
    const items = await navigator.clipboard.read();
    const item = items.find((item) =>
      item.types.some((type) =>
        ["image/png", "image/jpeg", "image/webp"].includes(type),
      ),
    );
    if (!item) throw new Error("剪贴板中没有图片，请先截图再粘贴。");
    const type = item.types.find((type) =>
      ["image/png", "image/jpeg", "image/webp"].includes(type),
    );
    file = new File(
      [await item.getType(type)],
      "clipboard." + type.split("/")[1],
      { type },
    );
  } catch (error) {
    setStatus(
      error.name === "NotAllowedError"
        ? "未获剪贴板权限，可直接按 Ctrl+V 粘贴截图。"
        : error.message,
      true,
    );
  } finally {
    setBusy(false);
  }
  if (file && choose(file)) extractImage();
});
$("capture-image").addEventListener("click", async () => {
  if (busy) return;
  if (!navigator.mediaDevices?.getDisplayMedia) {
    setStatus("此浏览器不支持窗口截图，请用系统截图工具截图后按 Ctrl+V。");
    return;
  }
  let stream, video, file;
  setBusy(true);
  setStatus("请选择要截取的窗口或屏幕。截取一帧后会立即停止共享。");
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: true,
      audio: false,
      selfBrowserSurface: "exclude",
    });
    video = document.createElement("video");
    video.muted = true;
    video.srcObject = stream;
    await video.play();
    await new Promise((resolve) =>
      requestAnimationFrame(() => requestAnimationFrame(resolve)),
    );
    if (!video.videoWidth || !video.videoHeight)
      throw new Error("未能获取截图，请重新选择窗口。");
    const scale = Math.min(
      1,
      Math.sqrt(30000000 / (video.videoWidth * video.videoHeight)),
    );
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.floor(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.floor(video.videoHeight * scale));
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) =>
      canvas.toBlob(resolve, "image/png"),
    );
    if (!blob) throw new Error("截图生成失败，请重试。");
    file = new File([blob], "screenshot.png", { type: "image/png" });
  } catch (error) {
    setStatus(
      ["NotAllowedError", "AbortError"].includes(error.name)
        ? "已取消截图，原有草稿已保留。"
        : error.message,
      !["NotAllowedError", "AbortError"].includes(error.name),
    );
  } finally {
    stream?.getTracks().forEach((track) => track.stop());
    if (video) {
      video.pause();
      video.srcObject = null;
    }
    setBusy(false);
  }
  if (file && choose(file)) extractImage();
});
$("zoom").addEventListener("click", () => $("image-dialog").showModal());
$("close-dialog").addEventListener("click", () => $("image-dialog").close());
