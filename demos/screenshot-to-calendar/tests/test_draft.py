import unittest
from extraction import parse_extraction


class DraftTests(unittest.TestCase):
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

    def test_multiday_midnight_and_bad_order_leave_participation_empty(self):
        for start, end in [
            ("2027-01-01 00:00", "2027-01-13 00:00"),
            ("2027-01-01 14:00", "2027-01-02 16:00"),
            ("2027-01-01 14:00", "2027-01-01 13:00"),
        ]:
            with self.subTest(start=start, end=end):
                d = parse_extraction(f"开始时间：{start}\n结束时间：{end}")
                self.assertEqual((d["start"], d["end"]), ("", ""))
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

    def test_multiple_events_clear_times_even_if_times_identical(self):
        d = parse_extraction(
            "活动名称：甲\n开始时间：2027-01-09 14:00\n结束时间：2027-01-09 16:00\n活动名称：乙\n开始时间：2027-01-09 14:00\n结束时间：2027-01-09 16:00"
        )
        self.assertEqual((d["start"], d["end"]), ("", ""))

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

    def test_unparseable_period_never_overrides_conflicting_evidence(self):
        for period in [
            "2027-01-10 14:00",
            "1月10日 下午",
            "2027-01-09 14:00—16:00 / 另有场次",
        ]:
            with self.subTest(period=period):
                d = parse_extraction(
                    f"活动时间：{period}\n开始时间：2027-01-09 14:00\n结束时间：2027-01-09 16:00"
                )
                self.assertEqual((d["start"], d["end"]), ("", ""))
                self.assertTrue(any("活动时间" in w for w in d["warnings"]))


if __name__ == "__main__":
    unittest.main()
