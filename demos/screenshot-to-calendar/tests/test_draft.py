import unittest
from extraction import parse_extraction


class DraftTests(unittest.TestCase):
    def test_bold_labels_without_list_markers(self):
        for separator in ("\n", "；"):
            with self.subTest(separator=separator):
                text = separator.join(
                    [
                        "**活动名称**：开放日",
                        "**开始时间**：2027-04-09 14:30",
                        "**结束时间**：2027-04-09 16:00",
                    ]
                )
                draft = parse_extraction(text)
                self.assertEqual(draft["title"], "开放日")
                self.assertEqual(draft["start"], "2027-04-09T14:30:00")
                self.assertEqual(draft["end"], "2027-04-09T16:00:00")

    def test_reported_range_in_start_field_prefills_both_inputs(self):
        raw = "2026年11月11日14:00 至 11月11日17:30"
        d = parse_extraction(
            "活动名称：2027示例开放日\n开始时间："
            + raw
            + "\n结束时间：\n活动地点：示例展厅\n报名时间：您已报名"
        )
        self.assertEqual(d["start"], "2026-11-11T14:00:00")
        self.assertEqual(d["end"], "2026-11-11T17:30:00")
        self.assertEqual(d["source"]["start"], raw)
        self.assertFalse(d["all_day"])

    def test_abbreviated_range_variants_in_any_time_field(self):
        for label in ["开始时间", "结束时间", "活动时间"]:
            for text, expected_end in [
                ("2026年11月11日14:00 至 11月11日17:30", "2026-11-11T17:30:00"),
                ("2026年11月11日14:00 至 11月12日17:30", "2026-11-12T17:30:00"),
                ("2026-11-11 14:00-17:30", "2026-11-11T17:30:00"),
                ("2026年11月11日14:00—2026年11月12日17:30", "2026-11-12T17:30:00"),
            ]:
                with self.subTest(label=label, text=text):
                    d = parse_extraction(label + "：" + text)
                    self.assertEqual(d["start"], "2026-11-11T14:00:00")
                    self.assertEqual(d["end"], expected_end)

    def test_yearless_iso_end_uses_only_the_explicit_start_year(self):
        draft = parse_extraction("开始时间：2028-02-28T20:00\n结束时间：02-29T02:30")
        self.assertEqual(draft["end"], "2028-02-29T02:30:00")
        self.assertEqual(draft["source"]["end"], "02-29T02:30")
        for text in [
            "开始时间：2027-02-28T20:00\n结束时间：02-29T02:30",
            "开始时间：2028-12-31T20:00\n结束时间：01-01T02:30",
            "结束时间：02-29T02:30",
        ]:
            with self.subTest(text=text):
                self.assertEqual(parse_extraction(text)["end"], "")

    def test_separate_abbreviated_end_uses_explicit_start_year(self):
        d = parse_extraction("开始时间：2026年11月11日14:00\n结束时间：11月11日17:30")
        self.assertEqual(d["end"], "2026-11-11T17:30:00")

    def test_range_does_not_silently_replace_conflicting_explicit_end(self):
        d = parse_extraction(
            "开始时间：2026年11月11日14:00 至 11月11日17:30\n结束时间：2026-11-11 18:00"
        )
        self.assertEqual(d["start"], "2026-11-11T14:00:00")
        self.assertEqual(d["end"], "")
        self.assertTrue(any("冲突" in warning for warning in d["warnings"]))

    def test_ambiguous_yearless_end_is_not_rolled_into_another_year(self):
        d = parse_extraction("开始时间：2026-12-31 23:00\n结束时间：1月1日01:00")
        self.assertEqual(d["start"], "2026-12-31T23:00:00")
        self.assertEqual(d["end"], "")

    def test_combined_range_retains_compatible_date_only_endpoint(self):
        for text in [
            "开始时间：2026-11-11 14:00 至 17:30\n结束时间：2026-11-11",
            "开始时间：2026-11-11\n结束时间：2026-11-11 14:00 至 17:30",
        ]:
            with self.subTest(text=text):
                d = parse_extraction(text)
                self.assertEqual(d["start"], "2026-11-11T14:00:00")
                self.assertEqual(d["end"], "2026-11-11T17:30:00")

    def test_period_context_completes_matching_abbreviated_endpoint(self):
        for end in ["11月11日17:30", "17:30"]:
            with self.subTest(end=end):
                d = parse_extraction(
                    "活动时间：2026年11月11日14:00 至 11月11日17:30\n结束时间：" + end
                )
                self.assertEqual(d["start"], "2026-11-11T14:00:00")
                self.assertEqual(d["end"], "2026-11-11T17:30:00")

    def test_partial_range_retains_complete_start_when_end_year_is_ambiguous(self):
        d = parse_extraction("开始时间：2026年12月31日23:00 至 1月1日01:00")
        self.assertEqual(d["start"], "2026-12-31T23:00:00")
        self.assertEqual(d["end"], "")

    def test_explicit_end_year_resolves_abbreviated_range_tail(self):
        for first, expected_start in [
            ("2026年12月31日23:00 至 1月1日01:00", "2026-12-31T23:00:00"),
            ("2026年1月1日23:00 至 1月1日01:00", "2026-01-01T23:00:00"),
        ]:
            with self.subTest(first=first):
                d = parse_extraction(
                    "开始时间：" + first + "\n结束时间：2027-01-01 01:00"
                )
                self.assertEqual(d["start"], expected_start)
                self.assertEqual(d["end"], "2027-01-01T01:00:00")

    def test_unlabelled_first_line_title_is_retained_with_other_activity_fields(self):
        d = parse_extraction(
            "2027示例会议与志愿者活动\n开始时间：2027-04-09 14:00\n结束时间：2027-04-09 16:00\n活动地点：展厅"
        )
        self.assertEqual(d["title"], "2027示例会议与志愿者活动")

    def test_generic_heading_or_label_is_not_used_as_missing_title(self):
        for first in [
            "活动通知",
            "**活动通知**",
            "**未提供**",
            "2027-04-09",
            "活动名称：未提供",
            "开始时间：2027-04-09 14:00",
        ]:
            with self.subTest(first=first):
                d = parse_extraction(
                    first + "\n结束时间：2027-04-09 16:00\n活动地点：展厅"
                )
                self.assertEqual(d["title"], "")

    def test_values_on_following_lines_and_missing_fields(self):
        draft = parse_extraction(
            "活动名称：\n周末摄影交流\n开始时间：\n未提供\n结束时间：\n未提供\n活动地点：\n示例公园南门\n报名时间：\n未提供"
        )
        self.assertEqual(draft["title"], "周末摄影交流")
        self.assertEqual(draft["location"], "示例公园南门")
        self.assertEqual(
            (draft["start"], draft["end"], draft["registration"]), ("", "", "")
        )

    def test_empty_label_does_not_swallow_next_label(self):
        draft = parse_extraction(
            "活动名称：\n开始时间：2027-01-09 14:00\n结束时间：2027-01-09 16:00"
        )
        self.assertEqual(draft["title"], "")
        self.assertEqual(draft["start"], "2027-01-09T14:00:00")

    def test_semicolon_separated_fields_preserve_values(self):
        text = "活动名称：开源交流；开始时间：2027-01-09 14:00；结束时间：2027-01-09 16:00；活动地点：一楼;报名截止：2027-01-08 18:00"
        draft = parse_extraction(text)
        self.assertEqual(draft["title"], "开源交流")
        self.assertEqual(draft["location"], "一楼")
        self.assertEqual(draft["start"], "2027-01-09T14:00:00")
        self.assertEqual(draft["registration"], "2027-01-08 18:00")
        self.assertEqual(draft["raw_text"], text)

    def test_semicolon_inside_unlabelled_title_is_preserved(self):
        draft = parse_extraction("活动名称：交流;讨论\n活动地点：一楼")
        self.assertEqual(draft["title"], "交流;讨论")

    def test_precise_slot_and_registration_stay_separate(self):
        d = parse_extraction(
            "活动名称：开源讲座\n开始时间：2027-01-09 14:00\n结束时间：2027-01-09 16:00\n活动地点：交流中心101室\n报名截止：2027-01-08 18:00"
        )
        self.assertEqual(d["title"], "开源讲座")
        self.assertEqual(d["location"], "交流中心101室")
        self.assertEqual(d["start"], "2027-01-09T14:00:00")
        self.assertEqual(d["end"], "2027-01-09T16:00:00")
        self.assertEqual(d["registration"], "2027-01-08 18:00")

    def test_chinese_date_and_explicit_same_day_range(self):
        d = parse_extraction(
            "Title: Open source workshop\n活动时间：2027年1月9日 14:00—16:30\nLocation: Room 2"
        )
        self.assertEqual(d["start"], "2027-01-09T14:00:00")
        self.assertEqual(d["end"], "2027-01-09T16:30:00")

    def test_recognized_multiday_midnight_and_bad_order_remain_editable(self):
        for start, end in [
            ("2027-01-01 00:00", "2027-01-13 00:00"),
            ("2027-01-01 14:00", "2027-01-02 16:00"),
            ("2027-01-01 14:00", "2027-01-01 13:00"),
        ]:
            with self.subTest(start=start, end=end):
                d = parse_extraction(f"开始时间：{start}\n结束时间：{end}")
                self.assertEqual(d["start"], start.replace(" ", "T") + ":00")
                self.assertEqual(d["end"], end.replace(" ", "T") + ":00")
                self.assertEqual(d["source"]["start"], start)
                self.assertTrue(d["warnings"])

    def test_invalid_missing_year_and_multiple_dates_not_guessed(self):
        for value in [
            "1月9日 14:00",
            "2027-02-30 14:00",
            "明天下午",
            "2027-01-09 14:00 / 2027-01-10 14:00",
        ]:
            with self.subTest(value=value):
                d = parse_extraction(f"开始时间：{value}\n结束时间：2027-01-09 16:00")
                self.assertEqual(d["start"], "")
                self.assertTrue(d["warnings"])

    def test_conflicting_fields_clear_value(self):
        d = parse_extraction("活动名称：甲\n活动名称：乙\n地点：一楼\n地点：二楼")
        self.assertEqual((d["title"], d["location"]), ("", ""))
        self.assertTrue(any("冲突" in w for w in d["warnings"]))

    def test_conflicting_titles_do_not_erase_unambiguous_time_values(self):
        d = parse_extraction(
            "活动名称：甲\n开始时间：2027-01-09 14:00\n结束时间：2027-01-09 16:00\n活动名称：乙\n开始时间：2027-01-09 14:00\n结束时间：2027-01-09 16:00"
        )
        self.assertEqual(d["title"], "")
        self.assertEqual(d["start"], "2027-01-09T14:00:00")
        self.assertTrue(d["warnings"])

    def test_markdown_labels_and_no_information(self):
        d = parse_extraction(
            "- **活动名称**：测试\n- **活动地点**：未提供\n开始时间：未知"
        )
        self.assertEqual(d["title"], "测试")
        self.assertEqual(d["location"], "")
        self.assertEqual(
            d["raw_text"],
            "- **活动名称**：测试\n- **活动地点**：未提供\n开始时间：未知",
        )

    def test_unparseable_period_warns_without_erasing_explicit_times(self):
        for period in [
            "2027-01-10 14:00",
            "1月10日 下午",
            "2027-01-09 14:00—16:00 / 另有场次",
        ]:
            with self.subTest(period=period):
                d = parse_extraction(
                    f"活动时间：{period}\n开始时间：2027-01-09 14:00\n结束时间：2027-01-09 16:00"
                )
                self.assertEqual(d["start"], "2027-01-09T14:00:00")
                self.assertTrue(any("活动时间" in w for w in d["warnings"]))

    def test_date_only_notice_prefills_all_day_without_inventing_clock(self):
        for text, start, end in [
            (
                "开始时间：2027年4月9日\n结束时间：2027年4月11日",
                "2027-04-09",
                "2027-04-11",
            ),
            ("活动时间：2027-04-09", "2027-04-09", "2027-04-09"),
            ("活动时间：2027-04-09 至 2027-04-11", "2027-04-09", "2027-04-11"),
        ]:
            with self.subTest(text=text):
                d = parse_extraction(text)
                self.assertTrue(d["all_day"])
                self.assertEqual((d["start"], d["end"]), (start, end))

    def test_midday_range_starts_before_noon(self):
        for start, end in [
            ("中午11:30", "中午12:15"),
            ("中午11点30分", "中午12点15分"),
        ]:
            with self.subTest(start=start):
                draft = parse_extraction(f"活动时间：2027年4月9日{start} 至 {end}")
                self.assertEqual(draft["start"], "2027-04-09T11:30:00")
                self.assertEqual(draft["end"], "2027-04-09T12:15:00")

    def test_midday_one_and_evening_eleven_remain_pm(self):
        draft = parse_extraction("活动时间：2027年4月9日中午1点 至 晚上11:00")
        self.assertEqual(draft["start"], "2027-04-09T13:00:00")
        self.assertEqual(draft["end"], "2027-04-09T23:00:00")

    def test_chinese_clock_and_weekday_are_normalized(self):
        d = parse_extraction(
            "开始时间：2027年4月9日（周五）下午2点30分\n结束时间：2027年4月9日 下午4点"
        )
        self.assertEqual(d["start"], "2027-04-09T14:30:00")
        self.assertEqual(d["end"], "2027-04-09T16:00:00")

    def test_missing_one_time_preserves_other_recognized_value(self):
        d = parse_extraction("开始时间：2027-04-09 14:30\n结束时间：未提供")
        self.assertEqual(d["start"], "2027-04-09T14:30:00")
        self.assertEqual(d["end"], "")

    def test_colon_clock_after_chinese_date_and_weekday(self):
        d = parse_extraction(
            "开始时间：2027年4月9日（周五）14:30\n结束时间：2027年4月9日 下午4:00"
        )
        self.assertEqual(d["start"], "2027-04-09T14:30:00")
        self.assertEqual(d["end"], "2027-04-09T16:00:00")

    def test_mixed_precision_keeps_known_clock_for_editing(self):
        d = parse_extraction("开始时间：2027年4月9日\n结束时间：2027-04-11 16:30")
        self.assertTrue(d["all_day"])
        self.assertEqual(d["timed_values"]["end"], "2027-04-11T16:30:00")

    def test_conflicting_date_only_end_is_not_replaced_with_start(self):
        for text in [
            "开始时间：2027-04-09\n结束时间：2027-04-10\n结束时间：2027-04-11",
            "开始时间：2027-04-09\n结束时间：2027-04-10\n活动时间：2027-04-09 至 2027-04-11",
        ]:
            with self.subTest(text=text):
                d = parse_extraction(text)
                self.assertEqual(d["start"], "2027-04-09")
                self.assertEqual(d["end"], "")

    def test_date_only_period_preserves_compatible_precise_times(self):
        d = parse_extraction(
            "event time: 2027-04-09\nstart: 2027-04-09 14:30\nend: 2027-04-09 16:30"
        )
        self.assertEqual(d["start"], "2027-04-09T14:30:00")
        self.assertEqual(d["end"], "2027-04-09T16:30:00")
        self.assertFalse(d["all_day"])


if __name__ == "__main__":
    unittest.main()
