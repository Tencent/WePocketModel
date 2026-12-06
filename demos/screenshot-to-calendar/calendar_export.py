"""Export only user-confirmed slots with an explicit fixed UTC offset."""

import re
import uuid
from datetime import datetime, timedelta, timezone


def _text(payload, key, limit, required=False):
    value = payload.get(key, "")
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(f"{key}: 文本格式不正确或内容过长")
    value = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    if any(ord(c) < 32 and c not in "\n\t" for c in value) or "\x7f" in value:
        raise ValueError(f"{key}: 包含不支持的控制字符")
    if required and not value:
        raise ValueError(f"{key}: 请补充必填信息")
    return value


def confirmed_event(payload):
    if not isinstance(payload, dict) or payload.get("confirmed") is not True:
        raise ValueError("请先核对原图并确认实际参加时间和时区")
    title = _text(payload, "title", 300, True)
    location = _text(payload, "location", 1000)
    notes = _text(payload, "notes", 6000)
    offset = _text(payload, "utc_offset", 6, True)
    match = re.fullmatch(r"([+-])(\d{2}):(\d{2})", offset)
    if not match:
        raise ValueError("时区请填写固定 UTC 偏移，例如 +08:00")
    hours, minutes = int(match[2]), int(match[3])
    if hours > 14 or minutes > 59 or (hours == 14 and minutes):
        raise ValueError("UTC 偏移超出有效范围")
    delta = timedelta(hours=hours, minutes=minutes) * (1 if match[1] == "+" else -1)
    tz = timezone(delta)
    dates = []
    for key in ("start", "end"):
        value = _text(payload, key, 19, True)
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?", value):
            raise ValueError("请填写完整的实际参加日期与时间")
        try:
            parsed = datetime.fromisoformat(value).replace(tzinfo=tz)
            parsed.astimezone(
                timezone.utc
            )  # Catch extreme-year overflow before serialization.
            dates.append(parsed)
        except (ValueError, OverflowError) as exc:
            raise ValueError("日期或时间无效") from exc
    if dates[1] <= dates[0]:
        raise ValueError("结束时间必须晚于开始时间")
    return {
        "title": title,
        "location": location,
        "notes": notes,
        "start": dates[0].isoformat(),
        "end": dates[1].isoformat(),
        "utc_offset": offset,
        "confirmed": True,
    }


def _escape(value):
    return (
        value.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace(";", "\\;")
        .replace(",", "\\,")
    )


def _fold(line):
    result, current, size = [], "", 0
    for char in line:
        width = len(char.encode("utf-8"))
        if size + width > 75:
            result.append(current)
            current, size = " ", 1
        current += char
        size += width
    result.append(current)
    return "\r\n".join(result)


def export_ics(event):
    def utc(value):
        return (
            datetime.fromisoformat(value)
            .astimezone(timezone.utc)
            .strftime("%Y%m%dT%H%M%SZ")
        )

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//WePM Community Demo//Screenshot2Calendar//EN",
        "CALSCALE:GREGORIAN",
        "BEGIN:VEVENT",
        f"UID:{uuid.uuid4()}@screenshot-to-calendar.local",
        "DTSTAMP:" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "DTSTART:" + utc(event["start"]),
        "DTEND:" + utc(event["end"]),
        "SUMMARY:" + _escape(event["title"]),
        "LOCATION:" + _escape(event["location"]),
        "DESCRIPTION:" + _escape(event["notes"]),
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    return ("\r\n".join(_fold(line) for line in lines) + "\r\n").encode("utf-8")
