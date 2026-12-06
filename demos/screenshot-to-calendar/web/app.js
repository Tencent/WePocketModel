"use strict";
const $ = (id) => document.getElementById(id);
const fields = ["title", "location", "start", "end", "notes"];
let selected = null,
  previewUrl = null,
  busy = false,
  generation = 0;
let timer = null;

function setStatus(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}
function invalidate() {
  $("confirmed").checked = false;
  updateExports();
  $("export-status").textContent = "";
}
function updateExports() {
  const enabled = !busy && !!selected && $("confirmed").checked;
  $("export-ics").disabled = !enabled;
  $("export-json").disabled = !enabled;
}
function clearDraft() {
  for (const key of fields) $(key).value = "";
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
  document
    .querySelectorAll("[data-sample]")
    .forEach((b) => (b.disabled = value));
  $("extract").disabled = value || !selected;
  $("fields").disabled = value || !selected;
  updateExports();
}
function choose(file) {
  if (busy) return;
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
    return;
  }
  selected = file;
  previewUrl = URL.createObjectURL(file);
  $("preview").src = previewUrl;
  $("large-preview").src = previewUrl;
  $("zoom").hidden = false;
  $("placeholder").hidden = true;
  $("file-name").textContent = file.name;
  setStatus("图片已就绪。点击识别，随后对照原图核对。");
  setBusy(false);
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
$("extract").addEventListener("click", async () => {
  if (!selected || busy) return;
  const ticket = generation;
  clearDraft();
  setBusy(true);
  const started = Date.now();
  setStatus("正在本地识别。CPU 运行可能需要几十秒，请稍候。");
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
    $("title").value = data.title;
    $("location").value = data.location;
    $("start").value = data.start;
    $("end").value = data.end;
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
        " 秒。请核对草稿后导出。",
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
});
$("event-form").addEventListener("input", (event) => {
  if (event.target !== $("confirmed")) invalidate();
  else updateExports();
});
$("event-form").addEventListener("submit", (event) => {
  event.preventDefault();
  download("ics");
});
$("export-json").addEventListener("click", () => download("json"));
async function download(format) {
  if (busy || !$("event-form").reportValidity() || !$("confirmed").checked)
    return;
  const event = { confirmed: true, utc_offset: $("utc-offset").value };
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
$("zoom").addEventListener("click", () => $("image-dialog").showModal());
$("close-dialog").addEventListener("click", () => $("image-dialog").close());
