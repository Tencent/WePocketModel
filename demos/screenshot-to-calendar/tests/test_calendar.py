import json
import unittest
from calendar_export import confirmed_event, export_ics


def payload(**changes):
    return {
        **dict(
            title="开源交流",
            location="一楼",
            start="2027-01-09T14:00",
            end="2027-01-09T16:00",
            utc_offset="+08:00",
            notes="",
            confirmed=True,
        ),
        **changes,
    }


class CalendarTests(unittest.TestCase):
    def test_confirmation_and_complete_ordered_dates_required(self):
        for changes in [
            dict(confirmed=False),
            dict(confirmed="true"),
            dict(title=""),
            dict(start=""),
            dict(end="2027-01-09T13:00"),
            dict(start="2027-02-30T12:00"),
            dict(start=["bad"]),
            dict(utc_offset="+15:00"),
            dict(utc_offset="Asia/Shanghai"),
        ]:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    confirmed_event(payload(**changes))

    def test_json_preserves_offset_and_actual_times(self):
        event = confirmed_event(payload())
        self.assertEqual(event["start"], "2027-01-09T14:00:00+08:00")
        self.assertEqual(event["end"], "2027-01-09T16:00:00+08:00")
        self.assertEqual(json.loads(json.dumps(event))["title"], "开源交流")

    def test_calendar_utc_escaping_folding_and_no_injection(self):
        event = confirmed_event(
            payload(
                title="讲座,交流;" + "中文" * 60,
                location="A\\B,二楼",
                notes="第一行\n第二行\r\nBEGIN:VEVENT",
            )
        )
        data = export_ics(event)
        self.assertIn(b"DTSTART:20270109T060000Z\r\n", data)
        self.assertIn(b"DTEND:20270109T080000Z\r\n", data)
        lines = data.split(b"\r\n")
        self.assertTrue(all(len(line) <= 75 for line in lines))
        self.assertTrue(all(line.decode("utf-8") is not None for line in lines))
        text = data.decode("utf-8").replace("\r\n ", "")
        self.assertEqual(text.count("\r\nBEGIN:VEVENT\r\n"), 1)
        self.assertIn("LOCATION:A\\\\B\\,二楼", text)
        self.assertIn("SUMMARY:讲座\\,交流\\;", text)
        self.assertIn("DESCRIPTION:第一行\\n第二行\\nBEGIN:VEVENT", text)

    def test_timezone_conversion_crosses_date_and_supports_quarter_hour(self):
        data = export_ics(
            confirmed_event(
                payload(
                    start="2027-01-01T00:15",
                    end="2027-01-01T01:00",
                    utc_offset="+05:45",
                )
            )
        )
        self.assertIn(b"DTSTART:20261231T183000Z", data)

    def test_unsupported_control_characters_rejected(self):
        with self.assertRaises(ValueError):
            confirmed_event(payload(title="bad\x00title"))


if __name__ == "__main__":
    unittest.main()
