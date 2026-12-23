export function dateKey(value) {
  return `${String(value.getFullYear()).padStart(4, "0")}-${String(value.getMonth() + 1).padStart(2, "0")}-${String(value.getDate()).padStart(2, "0")}`;
}
export function localDay(key, dayOffset = 0) {
  const [year, month, day] = key.split("-").map(Number);
  // Apply midnight on the target date. A DST gap in a placeholder year or
  // on the preceding day must not carry 01:00 into a normal day.
  const result = new Date(0);
  result.setFullYear(year, month - 1, day + dayOffset);
  result.setHours(0, 0, 0, 0);
  return result;
}
export function isCalendarDay(key) {
  return (
    typeof key === "string" &&
    /^\d{4}-\d{2}-\d{2}$/.test(key) &&
    Number(key.slice(0, 4)) >= 2 &&
    Number(key.slice(0, 4)) <= 9998 &&
    dateKey(localDay(key)) === key
  );
}
export function restoreDay(fragment, preference, today = dateKey(new Date())) {
  const explicit = new URLSearchParams(fragment.replace(/^#/, "")).get("date");
  return [explicit, preference, today].find(isCalendarDay) || today;
}
export function monthGrid(year, month) {
  const start = new Date(2000, month, 1);
  start.setFullYear(year);
  start.setDate(start.getDate() - ((start.getDay() + 6) % 7));
  return Array.from({ length: 42 }, (_, index) => {
    const day = new Date(start);
    day.setDate(start.getDate() + index);
    return dateKey(day);
  });
}
export function monthRange(year, month) {
  const days = monthGrid(year, month);
  const last = localDay(days.at(-1), 1);
  return {
    start_day: days[0],
    end_day: dateKey(last),
    start_utc: localDay(days[0]).toISOString(),
    end_utc: last.toISOString(),
  };
}
export function onDay(event, key) {
  if (event.all_day) return event.start <= key && event.end >= key;
  const start = localDay(key),
    end = localDay(key, 1);
  return new Date(event.start) < end && new Date(event.end) > start;
}
export function editorEvent(event) {
  return {
    ...event,
    start: event.all_day ? event.start : event.start.slice(0, 19),
    end: event.all_day ? event.end : event.end.slice(0, 19),
  };
}
export function compareRows(a, b) {
  return (
    Number(b.event.all_day) - Number(a.event.all_day) ||
    (a.event.all_day
      ? a.event.start.localeCompare(b.event.start)
      : new Date(a.event.start) - new Date(b.event.start)) ||
    a.id.localeCompare(b.id)
  );
}
export function timeLabel(event, key) {
  if (event.all_day)
    return event.start === event.end
      ? "全天"
      : `全天 · ${event.start} – ${event.end}`;
  const clock = new Intl.DateTimeFormat("zh-CN", {
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
  const label = (value) => {
    const date = new Date(value),
      day = dateKey(date);
    return `${day === key ? "" : day + " "}${clock.format(date)}`;
  };
  return `${label(event.start)} – ${label(event.end)}`;
}
