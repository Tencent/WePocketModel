"""Conservative suggestions from OCR text; never treat them as confirmed events."""

import re
from datetime import date, datetime

ALIASES = {
    "title": ("活动名称", "活动标题", "名称", "标题", "title", "event name"),
    "location": ("实践地点", "活动地点", "地点", "location", "venue"),
    "start": ("开始时间", "活动开始时间", "start", "start time"),
    "end": ("结束时间", "活动结束时间", "end", "end time"),
    "period": ("活动时间", "时间", "event time"),
    "registration": (
        "报名时间",
        "报名截止时间",
        "报名截止",
        "registration",
        "registration deadline",
    ),
}
KEYS = {alias: key for key, aliases in ALIASES.items() for alias in aliases}
MISSING = {
    "",
    "无",
    "未知",
    "未提供",
    "未注明",
    "未标明",
    "未提及",
    "不详",
    "没有",
    "none",
    "null",
    "n/a",
    "unknown",
}
DATE = r"(?<!\d)(\d{4})(?:-|/|年)(\d{1,2})(?:-|/|月)(\d{1,2})(?:日)?[ T]+(\d{1,2}):(\d{2})(?::(\d{2}))?(?![:\d])"
STAMP = re.compile(DATE)
DAY = r"(\d{4})(?:-|/|年)(\d{1,2})(?:-|/|月)(\d{1,2})(?:日)?"


def _clean_date(value):
    return (
        re.sub(r"[（(](?:星期|周)[一二三四五六日天][）)]", "", value)
        .replace("：", ":")
        .strip()
    )


def parse_date(value):
    match = re.fullmatch(DAY, _clean_date(value))
    try:
        return date(*map(int, match.groups())) if match else None
    except ValueError:
        return None


def _period_hour(hour, period):
    # 中午 spans noon, so 中午11点 is before noon while 中午1点 is after.
    if period == "中午" and hour == 11:
        return hour
    return hour % 12 + (12 if period in {"下午", "晚上", "中午"} else 0)


def parse_datetime(value):
    """Accept one complete written date, without filling year/time from today."""
    value = _clean_date(value)
    match = STAMP.fullmatch(value)
    try:
        if match:
            return datetime(*[int(x or 0) for x in match.groups()])
        colon = re.fullmatch(
            DAY + r"\s*(上午|下午|晚上|中午)?\s*(\d{1,2}):(\d{2})(?::(\d{2}))?", value
        )
        if colon:
            year, month, day, period, hour, minute, second = colon.groups()
            hour = int(hour)
            if period and 1 <= hour <= 12:
                hour = _period_hour(hour, period)
            elif period and ((period == "上午" and hour >= 12) or hour > 23):
                return None
            return datetime(
                int(year), int(month), int(day), hour, int(minute), int(second or 0)
            )
        chinese = re.fullmatch(
            DAY
            + r"\s*(上午|下午|晚上|中午)?\s*(\d{1,2})(?:点|时)(?:(\d{1,2})分?)?(?:整)?",
            value,
        )
        if chinese:
            year, month, day, period, hour, minute = chinese.groups()
            hour = int(hour)
            if period:
                if not 1 <= hour <= 12:
                    return None
                hour = _period_hour(hour, period)
            return datetime(int(year), int(month), int(day), hour, int(minute or 0))
    except ValueError:
        return None
    return None


def _point(value):
    return parse_datetime(value) or parse_date(value)


def _complete_end(value, anchor):
    """Inherit only an explicit start's date/year, never today's date or the title."""
    value = _clean_date(value)
    complete = _point(value)
    if complete is not None:
        return complete
    if anchor is None:
        return None
    anchor_day = anchor.date() if isinstance(anchor, datetime) else anchor
    if re.match(r"\d{1,2}月\d{1,2}日", value):
        candidate = _point(f"{anchor.year}年{value}")
    elif re.match(r"\d{1,2}[-/]\d{1,2}(?:\s|T|$)", value):
        separator = "/" if "/" in value else "-"
        candidate = _point(f"{anchor.year}{separator}{value}")
    else:
        candidate = parse_datetime(anchor_day.isoformat() + " " + value)
    if candidate is not None:
        candidate_day = (
            candidate.date() if isinstance(candidate, datetime) else candidate
        )
        if candidate_day >= anchor_day:
            return candidate
    # A backwards month/day could imply a different year; leave it unresolved.
    return None


def _range(value, end_reference=None):
    value = _clean_date(value)
    for separator in re.finditer(r"至|到|[~～—–-]|\bto\b", value, flags=re.IGNORECASE):
        first = _point(value[: separator.start()].strip())
        if first is None:
            continue
        tail = value[separator.end() :].strip()
        last = _complete_end(
            tail, end_reference if end_reference is not None else first
        )
        if last is not None:
            return first.isoformat(), last.isoformat()
        clock = r"(?:上午|下午|晚上|中午)?\s*\d{1,2}(?::\d{2}(?::\d{2})?|(?:点|时)(?:\d{1,2}分?)?)"
        day = rf"(?:{DAY}|\d{{1,2}}(?:月|[-/])\d{{1,2}}日?)"
        if re.fullmatch(rf"(?:{day}(?:[ T]*{clock})?|{clock})", tail):
            return first.isoformat(), tail
    return "", ""


def _compact_points(values):
    """A known clock refines a compatible date; distinct clocks still conflict."""
    timed_days = {
        point.date() for value in values if isinstance(point := _point(value), datetime)
    }
    return {
        value
        for value in values
        if not (
            isinstance(point := _point(value), date)
            and not isinstance(point, datetime)
            and point in timed_days
        )
    }


def parse_extraction(text):
    source = {key: "" for key in ALIASES}
    seen = {key: set() for key in ALIASES}
    warnings = []
    # Some OCR generations put labelled fields on one line. Split only before
    # an explicit known label, preserving semicolons inside ordinary values.
    labels = "|".join(re.escape(alias) for alias in sorted(KEYS, key=len, reverse=True))
    lines = re.sub(
        rf"[;；]\s*(?=(?:\*\*)?(?:{labels})(?:\*\*)?\s*[:：])",
        "\n",
        text,
        flags=re.IGNORECASE,
    )
    pending = None
    for line in lines.splitlines():
        # Remove bold markers before a leading * can be mistaken for a bullet.
        line = line.replace("**", "")
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)、])\s*", "", line).strip()
        pair = re.split(r"[:：]", line, maxsplit=1)
        key = KEYS.get(pair[0].strip().lower()) if len(pair) == 2 else None
        if key:
            value = pair[1].strip()
            pending = key if not value else None
        elif pending and line:
            key, value, pending = pending, line, None
        else:
            continue
        if key and value.lower() not in MISSING:
            seen[key].add(value)
    first_line = next(
        (
            line.strip().lstrip("# ").replace("**", "").strip()
            for line in text.splitlines()
            if line.strip()
        ),
        "",
    )
    # The five-field generation can omit the first label while retaining the
    # actual title. Accept that first line only alongside other labelled fields.
    if (
        not seen["title"]
        and 2 <= sum(bool(values) for values in seen.values())
        and 0 < len(first_line) <= 300
        and not re.search(r"[:：]", first_line)
        and first_line.lower() not in MISSING
        and first_line not in {"活动通知", "通知", "活动信息", "截图", "信息提取结果"}
        and any(char.isalpha() for char in first_line)
        and not parse_date(first_line)
        and not parse_datetime(first_line)
    ):
        seen["title"].add(first_line)
    raw_source = {
        key: next(iter(values)) if len(values) == 1 else ""
        for key, values in seen.items()
    }
    # Models may put a complete interval under either endpoint label. Resolve
    # candidates before checking conflicts, while keeping the original evidence.
    endpoints = {"start": set(), "end": set()}
    explicit_ends = _compact_points(
        {
            point.isoformat()
            for value in seen["end"]
            if (point := _point(value)) is not None
        }
    )
    end_reference = (
        _point(next(iter(explicit_ends))) if len(explicit_ends) == 1 else None
    )
    for key in endpoints:
        for value in seen[key]:
            first, last = _range(value, end_reference)
            if first and last:
                endpoints["start"].add(first)
                endpoints["end"].add(last)
            else:
                point = _point(value)
                endpoints[key].add(point.isoformat() if point else value)
    endpoints = {key: _compact_points(values) for key, values in endpoints.items()}
    anchor = end_reference or (
        _point(next(iter(endpoints["start"]))) if len(endpoints["start"]) == 1 else None
    )
    if anchor is None and len(seen["period"]) == 1:
        period = next(iter(seen["period"]))
        first, _ = _range(period, end_reference)
        anchor = _point(first) or _point(period)
    if anchor is not None:
        endpoints["end"] = {
            completed.isoformat()
            if (completed := _complete_end(value, anchor)) is not None
            else value
            for value in endpoints["end"]
        }
        endpoints["end"] = _compact_points(endpoints["end"])
    seen.update(endpoints)
    for key, values in seen.items():
        if len(values) == 1:
            source[key] = next(iter(values))
        elif len(values) > 1:
            warnings.append(f"{ALIASES[key][0]}存在冲突或多个活动，请对照原图填写。")
    if source["period"]:
        first, last = _range(source["period"], end_reference)
        if not first and parse_date(source["period"]):
            first = last = source["period"]
        if not first or not last:
            warnings.append(
                "活动时间描述不完整或包含多个场次，请对照原图检查已识别的时间。"
            )
        for key, value in (("start", first), ("end", last)):
            if value:
                known = parse_datetime(source[key]) or parse_date(source[key])
                candidate = parse_datetime(value) or parse_date(value)
                if isinstance(known, datetime) and isinstance(candidate, datetime):
                    compatible = known == candidate
                else:
                    known_day = known.date() if isinstance(known, datetime) else known
                    candidate_day = (
                        candidate.date()
                        if isinstance(candidate, datetime)
                        else candidate
                    )
                    compatible = known_day is not None and known_day == candidate_day
                if seen[key] and not compatible:
                    seen[key].add(value)
                    source[key] = ""
                    warnings.append(
                        "活动时间与开始/结束时间冲突，请从原文中选择正确时间。"
                    )
                elif not seen[key] or (
                    isinstance(candidate, datetime) and not isinstance(known, datetime)
                ):
                    source[key] = value

    start, end = parse_datetime(source["start"]), parse_datetime(source["end"])
    start_day, end_day = parse_date(source["start"]), parse_date(source["end"])
    all_day = bool(start_day or end_day)
    if all_day:
        start_value = start_day or (start.date() if start else None)
        end_value = end_day or (end.date() if end else None)
        if start_value and not source["end"] and not seen["end"] and not seen["period"]:
            end_value = start_value
        warnings.append(
            "只识别到日期，已按全天日程显示；如需具体钟点，可关闭全天后修改。"
        )
        if start or end:
            warnings.append("原文中还有具体钟点，关闭全天后会保留已识别的钟点供修改。")
    else:
        start_value, end_value = start, end
    if not start_value or not end_value:
        warnings.append("部分日期或时间缺失，请补充缺失项，已识别的信息已保留。")
    elif end_value < start_value or (not all_day and end_value == start_value):
        warnings.append("结束时间不晚于开始时间，请直接修改后导出。")
    elif not all_day and (
        start.date() != end.date()
        or start.time().isoformat() == "00:00:00"
        or end.time().isoformat() == "00:00:00"
    ):
        warnings.append(
            "识别到跨日或午夜区间，已原样填入；如只参加某一场次，可直接修改时间。"
        )
    if not source["title"]:
        warnings.append("活动名称未能确定，请对照原图填写。")
    if not source["location"]:
        warnings.append("地点未能确定，可对照原图补充。")
    warnings.append("识别结果可能有误，导出前请逐项核对原图与时区。")
    return {
        "title": source["title"],
        "location": source["location"],
        "start": start_value.isoformat() if start_value else "",
        "end": end_value.isoformat() if end_value else "",
        "all_day": all_day,
        "timed_values": {
            key: value.isoformat()
            for key, value in (("start", start), ("end", end))
            if value
        },
        "registration": source["registration"],
        "source": raw_source,
        "warnings": list(dict.fromkeys(warnings)),
        "raw_text": text,
    }
