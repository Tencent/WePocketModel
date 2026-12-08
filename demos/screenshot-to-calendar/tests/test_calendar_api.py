import contextlib
import io
import json
import tempfile
import threading
import unittest
import uuid
from http.client import HTTPConnection

from app import create_server, parse_args
from test_store import event


class CalendarAPITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.start()

    def start(self):
        self.server = create_server(None, 0, data_dir=self.temp.name)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_port
        self.token = json.loads(self.request("GET", "/api/session")[2])["token"]

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def tearDown(self):
        self.stop()
        self.temp.cleanup()

    def request(self, method, path, body=None, headers=None):
        client = HTTPConnection("127.0.0.1", self.port, timeout=5)
        hdrs = {
            "Content-Type": "application/json",
            "X-Demo-Request": "1",
            "X-Calendar-Token": getattr(self, "token", ""),
            **(headers or {}),
        }
        client.request(
            method, path, json.dumps(body) if body is not None else None, hdrs
        )
        response = client.getresponse()
        result = response.status, dict(response.getheaders()), response.read()
        client.close()
        return result

    def test_crud_persistence_backup_and_stable_ics_uid(self):
        key = str(uuid.uuid4())
        payload = {"id": key, "event": event()}
        self.assertEqual(self.request("POST", "/api/events", payload)[0], 201)
        self.assertEqual(self.request("POST", "/api/events", payload)[0], 201)
        path = "/api/events/" + key
        first = self.request("GET", path + "/ics")[2]
        self.assertEqual(
            first.split(b"UID:")[1].split(b"\r\n")[0],
            self.request("GET", path + "/ics")[2].split(b"UID:")[1].split(b"\r\n")[0],
        )
        changed = event()
        changed["title"] = "修改后"
        self.assertEqual(
            self.request("PUT", path, {"version": 1, "event": changed})[0], 200
        )
        self.assertEqual(
            self.request("PUT", path, {"version": 1, "event": changed})[0], 409
        )
        old_token = self.token
        self.stop()
        self.start()
        self.assertNotEqual(old_token, self.token)
        self.assertEqual(
            json.loads(self.request("GET", path)[2])["event"]["title"], "修改后"
        )
        backup = self.request("GET", "/api/backup")
        self.assertEqual(len(json.loads(backup[2])["events"]), 1)
        self.assertIn("attachment", backup[1]["Content-Disposition"])
        self.assertEqual(self.request("DELETE", path, {"version": 1})[0], 409)
        self.assertEqual(self.request("DELETE", path, {"version": 2})[0], 200)
        self.assertEqual(self.request("GET", path)[0], 404)

    def test_calendar_read_and_write_protections(self):
        for method, path, body, headers in [
            ("GET", "/api/backup", None, {"X-Calendar-Token": ""}),
            ("GET", "/api/backup", None, {"X-Calendar-Token": "fake"}),
            ("GET", "/api/session", None, {"Origin": "https://evil.example"}),
            ("GET", "/api/session", None, {"Host": "evil.example"}),
            ("POST", "/api/events", {}, {"X-Demo-Request": ""}),
            (
                "DELETE",
                "/api/events/" + str(uuid.uuid4()),
                {},
                {"Origin": "https://evil.example"},
            ),
        ]:
            with self.subTest(method=method, path=path, headers=headers):
                self.assertEqual(self.request(method, path, body, headers)[0], 403)
        self.assertEqual(self.request("GET", "/calendar.sqlite3")[0], 404)
        self.assertEqual(self.request("GET", "/api/events?start=bad")[0], 400)
        self.assertEqual(self.request("POST", "/api/events", [1])[0], 400)
        self.assertEqual(self.request("PUT", "/api/events/bad", {})[0], 400)

    def test_range_and_calendar_only_health(self):
        self.request("POST", "/api/events", {"id": str(uuid.uuid4()), "event": event()})
        path = "/api/events?start_day=2026-12-07&end_day=2026-12-09&start_utc=2026-12-06T16%3A00%3A00Z&end_utc=2026-12-08T16%3A00%3A00Z"
        status, _, body = self.request("GET", path)
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(body)["events"]), 1)
        self.assertFalse(
            json.loads(self.request("GET", "/health")[2])["inference_ready"]
        )
        self.assertEqual(self.request("POST", "/extract", {})[0], 503)

    def test_calendar_only_cli_needs_no_model(self):
        self.assertTrue(parse_args(["--calendar-only"]).calendar_only)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args([])


if __name__ == "__main__":
    unittest.main()
