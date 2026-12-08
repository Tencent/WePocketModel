"""Generate fictional, original notices. Supply any licensed Chinese TrueType font."""

import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

SAMPLES = [
    {
        "id": "abbreviated-range",
        "caption": "省略年份的区间",
        "lines": [
            "活动名称：秋季开放日",
            "活动时间：2026年11月11日14:00 至 11月11日17:30",
            "活动地点：示例交流中心",
            "报名截止：2026-11-10 18:00:00",
        ],
        "expected": {
            "title": "秋季开放日",
            "location": "示例交流中心",
            "start": "2026-11-11T14:00:00",
            "end": "2026-11-11T17:30:00",
            "registration": "2026-11-10 18:00:00",
            "all_day": False,
        },
    },
    {
        "id": "date-only",
        "caption": "只有日期",
        "lines": [
            "活动名称：社区开放日",
            "开始时间：2027年4月9日",
            "结束时间：2027年4月11日",
            "活动地点：示例展厅",
            "报名时间：无需报名",
        ],
        "expected": {
            "title": "社区开放日",
            "location": "示例展厅",
            "start": "2027-04-09",
            "end": "2027-04-11",
            "registration": "无需报名",
            "all_day": True,
        },
    },
    {
        "id": "lecture",
        "caption": "明确时段",
        "lines": [
            "活动名称：开源工具交流讲座",
            "开始时间：2027-01-09 14:00:00",
            "结束时间：2027-01-09 16:00:00",
            "活动地点：示例交流中心101室",
            "报名截止：2027-01-08 18:00:00",
        ],
        "expected": {
            "title": "开源工具交流讲座",
            "location": "示例交流中心101室",
            "start": "2027-01-09T14:00:00",
            "end": "2027-01-09T16:00:00",
            "registration": "2027-01-08 18:00:00",
        },
    },
    {
        "id": "window",
        "caption": "活动区间",
        "lines": [
            "活动名称：社区阅读志愿活动",
            "开始时间：2027-02-01 00:00:00",
            "结束时间：2027-02-10 00:00:00",
            "活动地点：示例社区服务中心",
            "报名时间：2027-01-20 09:00:00 至 2027-01-28 18:00:00",
            "参与者另行确认具体服务时段",
        ],
        "expected": {
            "title": "社区阅读志愿活动",
            "location": "示例社区服务中心",
            "start": "2027-02-01T00:00:00",
            "end": "2027-02-10T00:00:00",
            "registration": "2027-01-20 09:00:00 至 2027-01-28 18:00:00",
        },
        "expected_source": {
            "start": "2027-02-01 00:00:00",
            "end": "2027-02-10 00:00:00",
        },
    },
    {
        "id": "incomplete",
        "caption": "信息不全",
        "lines": [
            "活动名称：周末摄影交流",
            "活动时间：3月6日 下午",
            "活动地点：示例公园南门",
            "具体年份、开始和结束时间待通知",
        ],
        "expected": {
            "title": "周末摄影交流",
            "location": "示例公园南门",
            "start": "",
            "end": "",
            "registration": "",
        },
    },
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    title_font = ImageFont.truetype(str(args.font), 42)
    font = ImageFont.truetype(str(args.font), 27)
    small = ImageFont.truetype(str(args.font), 20)
    for sample in SAMPLES:
        image = Image.new("RGB", (1120, 780), "#f0f5fb")
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle(
            (48, 44, 1072, 736), radius=22, fill="white", outline="#d4e0ed", width=2
        )
        draw.rectangle((78, 82, 85, 146), fill="#245ecb")
        draw.text((105, 83), "活动通知", font=title_font, fill="#192e46")
        draw.text(
            (105, 153), "Screenshot2Calendar · 演示素材", font=small, fill="#60748b"
        )
        draw.line((80, 205, 1040, 205), fill="#d4e0ed", width=2)
        for index, line in enumerate(sample["lines"]):
            draw.text((82, 239 + index * 65), line, font=font, fill="#192e46")
        draw.text((82, 685), "虚构活动，仅供功能演示", font=small, fill="#60748b")
        image.save(args.output / (sample["id"] + ".png"), optimize=True)
    manifest = {
        "license": "Original fictional notices, distributed under the repository LICENSE. No real personal or event information.",
        "samples": [{**sample, "file": sample["id"] + ".png"} for sample in SAMPLES],
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
