import json
import sqlite3
import tempfile
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from calendar_store import APPLICATION_ID, CalendarStore, Conflict, NotFound


def event(**changes):
    return dict(
        title="交流会",
        location="教室",
        notes="私人备注",
        confirmed=True,
        all_day=False,
        start="2026-12-07T23:00",
        end="2026-12-08T00:00",
        utc_offset="+08:00",
        **changes,
    )


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name) / "calendar"
        self.store = CalendarStore(self.directory)

    def tearDown(self):
        self.temp.cleanup()

    def test_persistence_retry_conflict_and_stable_identity(self):
        key = str(uuid.uuid4())
        row = self.store.create(key, event())
        reopened = CalendarStore(self.directory)
        self.assertEqual(reopened.get(key), row)
        self.assertEqual(reopened.create(key, event()), row)
        changed = event()
        changed["title"] = "改后的标题"
        with self.assertRaises(Conflict):
            reopened.create(key, changed)
        updated = reopened.update(key, 1, changed)
        self.assertEqual(updated["version"], 2)
        self.assertEqual(updated["event"]["title"], "改后的标题")
        with self.assertRaises(Conflict):
            self.store.update(key, 1, event())
        with self.assertRaises(Conflict):
            self.store.delete(key, 1)
        self.store.delete(key, 2)
        with self.assertRaises(NotFound):
            reopened.get(key)

    def test_range_midnight_all_day_and_summary_privacy(self):
        timed = self.store.create(str(uuid.uuid4()), event())
        day = event()
        day.update(all_day=True, start="2026-12-08", end="2026-12-09")
        allday = self.store.create(str(uuid.uuid4()), day)
        rows = self.store.list_range(
            "2026-12-08", "2026-12-09", "2026-12-07T16:00:00Z", "2026-12-08T16:00:00Z"
        )
        self.assertEqual([r["id"] for r in rows["events"]], [allday["id"]])
        self.assertNotIn("notes", rows["events"][0]["event"])
        self.assertNotIn(timed["id"], str(rows))
        self.assertEqual(len(self.store.backup()["events"]), 2)

    def test_concurrent_update_only_one_wins(self):
        key = str(uuid.uuid4())
        self.store.create(key, event())

        def update(_):
            try:
                return self.store.update(key, 1, event())["version"]
            except Conflict:
                return "conflict"

        with ThreadPoolExecutor(2) as pool:
            self.assertCountEqual(list(pool.map(update, range(2))), [2, "conflict"])

    def test_invalid_ids_versions_ranges_and_fields(self):
        for key in ["../../secret", "not-a-uuid", "' OR 1=1 --"]:
            with self.assertRaises(ValueError):
                self.store.create(key, event())
        key = str(uuid.uuid4())
        self.store.create(key, event())
        for version in [True, 0, -1, "1", None]:
            with self.assertRaises(ValueError):
                self.store.delete(key, version)
        for end in ["2026-12-07", "2027-12-08"]:
            with self.assertRaises(ValueError):
                self.store.list_range(
                    "2026-12-07", end, "2026-12-06T16:00:00Z", "2026-12-07T16:00:00Z"
                )
        bad = event()
        bad["title"] = "x" * 301
        with self.assertRaises(ValueError):
            self.store.create(str(uuid.uuid4()), bad)

    def test_foreign_and_future_database_never_replaced(self):
        for future in (False, True):
            directory = Path(self.temp.name) / str(future)
            directory.mkdir(mode=0o700)
            path = directory / "calendar.sqlite3"
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE precious(value TEXT)")
                db.execute("INSERT INTO precious VALUES ('keep')")
                if future:
                    db.execute(f"PRAGMA application_id={APPLICATION_ID}")
                    db.execute("PRAGMA user_version=99")
            with self.assertRaises(ValueError):
                CalendarStore(directory)
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(
                    db.execute("SELECT value FROM precious").fetchone()[0], "keep"
                )

    def test_backup_is_serializable_and_contains_no_image_or_token(self):
        self.store.create(str(uuid.uuid4()), event())
        data = self.store.backup()
        self.assertEqual(data["schema_version"], 1)
        self.assertIn("私人备注", json.dumps(data, ensure_ascii=False))
        self.assertNotIn("token", data)

    def test_calendar_boundary_years_leave_room_for_surrounding_grid(self):
        for year in ("0001", "9999"):
            payload = event()
            payload.update(all_day=True, start=f"{year}-06-01", end=f"{year}-06-02")
            with self.assertRaises(ValueError):
                self.store.create(str(uuid.uuid4()), payload)


if __name__ == "__main__":
    unittest.main()
