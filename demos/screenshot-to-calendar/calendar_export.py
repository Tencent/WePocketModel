"""Export only user-confirmed slots with an explicit fixed UTC offset."""

import re
import uuid
from datetime import date, datetime, timedelta, timezone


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
    all_day = payload.get("all_day", False)
    if not isinstance(all_day, bool):
        raise ValueError("全天选项格式不正确")
    if all_day:
        days = []
        try:
            for key in ("start", "end"):
                value = _text(payload, key, 10, True)
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                    raise ValueError("请填写完整日期")
                days.append(date.fromisoformat(value))
            if days[1] < days[0]:
                raise ValueError("结束日期不能早于开始日期")
            days[1] + timedelta(days=1)
        except (ValueError, OverflowError) as exc:
            raise ValueError("全天日程日期无效，请检查起止日期") from exc
        return {
            "title": title,
            "location": location,
            "notes": notes,
            "start": days[0].isoformat(),
            "end": days[1].isoformat(),
            "all_day": True,
            "utc_offset": None,
            "confirmed": True,
        }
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
        "all_day": False,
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


def export_ics(event, stored_id=None, version=0):
    uid = str(uuid.UUID(stored_id)) if stored_id is not None else str(uuid.uuid4())

    def utc(value):
        return (
            datetime.fromisoformat(value)
            .astimezone(timezone.utc)
            .strftime("%Y%m%dT%H%M%SZ")
        )

    if event.get("all_day"):
        start = date.fromisoformat(event["start"])
        end = date.fromisoformat(event["end"]) + timedelta(days=1)
        times = [
            "DTSTART;VALUE=DATE:" + start.strftime("%Y%m%d"),
            "DTEND;VALUE=DATE:" + end.strftime("%Y%m%d"),
        ]
    else:
        times = ["DTSTART:" + utc(event["start"]), "DTEND:" + utc(event["end"])]
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//WePM Community Demo//Screenshot2Calendar//EN",
        "CALSCALE:GREGORIAN",
        "BEGIN:VEVENT",
        f"UID:{uid}@screenshot-to-calendar.local",
        f"SEQUENCE:{int(version)}",
        "DTSTAMP:" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        *times,
        "SUMMARY:" + _escape(event["title"]),
        "LOCATION:" + _escape(event["location"]),
        "DESCRIPTION:" + _escape(event["notes"]),
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    return ("\r\n".join(_fold(line) for line in lines) + "\r\n").encode("utf-8")
