"""Conservative suggestions from OCR text; never treat them as confirmed events."""

import re
from datetime import datetime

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


def parse_datetime(value):
    """Accept one complete written date, without filling year/time from today."""
    value = value.strip()
    match = STAMP.fullmatch(value)
    if not match:
        return None
    try:
        return datetime(*[int(x or 0) for x in match.groups()])
    except ValueError:
        return None


def _range(value):
    matches = list(STAMP.finditer(value))
    if (
        len(matches) == 2
        and not value[: matches[0].start()].strip()
        and not value[matches[-1].end() :].strip()
    ):
        separator = value[matches[0].end() : matches[1].start()].strip()
        if separator in {"至", "到", "-", "~", "—", "–", "to"}:
            return matches[0].group(), matches[1].group()
    # The full date and both clocks occur in this one explicitly labelled range.
    if len(matches) == 1 and matches[0].start() == 0:
        tail = re.fullmatch(
            r"\s*(?:至|到|-|~|—|–|to)\s*(\d{1,2}:\d{2}(?::\d{2})?)",
            value[matches[0].end() :],
        )
        start = parse_datetime(matches[0].group())
        if tail and start:
            return matches[0].group(), start.strftime("%Y-%m-%d") + " " + tail.group(1)
    return "", ""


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
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)、])\s*", "", line).replace("**", "").strip()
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
    for key, values in seen.items():
        if len(values) == 1:
            source[key] = next(iter(values))
        elif len(values) > 1:
            warnings.append(f"{ALIASES[key][0]}存在冲突或多个活动，请对照原图填写。")
    period_ambiguous = False
    if source["period"]:
        first, last = _range(source["period"])
        if not first or not last:
            period_ambiguous = True
            warnings.append(
                "活动时间格式不完整或包含多个场次，请对照原图填写实际参加时间。"
            )
        for key, value in (("start", first), ("end", last)):
            if value:
                if seen[key] and parse_datetime(source[key]) != parse_datetime(value):
                    seen[key].add(value)
                    source[key] = ""
                    warnings.append("活动时间与开始/结束时间冲突，请对照原图填写。")
                elif not seen[key]:
                    source[key] = value

    start, end = parse_datetime(source["start"]), parse_datetime(source["end"])
    safe = (
        not period_ambiguous
        and start
        and end
        and start < end
        and start.date() == end.date()
        and start.time().isoformat() != "00:00:00"
        and end.time().isoformat() != "00:00:00"
        and not any(len(v) > 1 for v in seen.values())
    )
    if not safe:
        warnings.append("时间缺失、格式不完整、跨日或存在歧义，请填写实际参加时间。")
    if not source["title"]:
        warnings.append("活动名称未能确定，请对照原图填写。")
    if not source["location"]:
        warnings.append("地点未能确定，可对照原图补充。")
    warnings.append("识别结果可能有误，导出前请逐项核对原图与时区。")
    return {
        "title": source["title"],
        "location": source["location"],
        "start": start.isoformat() if safe else "",
        "end": end.isoformat() if safe else "",
        "registration": source["registration"],
        "source": source,
        "warnings": list(dict.fromkeys(warnings)),
        "raw_text": text,
    }
