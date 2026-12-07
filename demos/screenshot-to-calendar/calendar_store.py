"""Small local SQLite calendar; no uploaded images or model responses are stored."""

import json
import os
import sqlite3
import sys
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path

from calendar_export import confirmed_event

APPLICATION_ID = 0x57504D43
SCHEMA_VERSION = 1
MAX_EVENTS = 10000
PAGE_LIMIT = 1000


class Conflict(Exception):
    pass


class NotFound(Exception):
    pass


def default_data_dir():
    if sys.platform == "win32":
        return Path(os.environ["LOCALAPPDATA"]) / "WePM" / "Screenshot2Calendar"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/WePM/Screenshot2Calendar"
    return (
        Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
        / "wepm-screenshot-calendar"
    )


def event_id(value):
    if not isinstance(value, str):
        raise ValueError("日程编号无效")
    try:
        if str(uuid.UUID(value)) != value:
            raise ValueError()
    except (ValueError, AttributeError) as exc:
        raise ValueError("日程编号无效") from exc
    return value


def version_number(value):
    if type(value) is not int or not 1 <= value <= 2147483647:
        raise ValueError("日程版本无效")
    return value


def _utc(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("查询时间必须包含时区")
    return parsed.astimezone(timezone.utc).isoformat()


def _keys(event):
    if event["all_day"]:
        return event["start"], event["end"]
    return _utc(event["start"]), _utc(event["end"])


def _calendar_event(payload):
    event = confirmed_event(payload)
    # Month grids include surrounding days; keep their query bounds inside
    # Python date/datetime's supported four-digit year range in every zone.
    if any(not 2 <= int(event[key][:4]) <= 9998 for key in ("start", "end")):
        raise ValueError("本地月历支持 0002–9998 年的日程")
    return event


def _record(row, summary=False):
    result = dict(row)
    result["event"] = json.loads(result.pop("payload"))
    for key in ("all_day", "start_key", "end_key"):
        result.pop(key, None)
    if summary:
        result["event"].pop("notes", None)
    return result


class CalendarStore:
    def __init__(self, directory):
        directory = Path(directory).absolute()
        if directory.is_symlink() or directory.is_junction():
            raise ValueError("数据目录不能是链接")
        # Windows Python 3.12.4+ restricts new 0700 directories to user/admin.
        if sys.platform == "win32" and sys.version_info < (3, 12, 4):
            raise ValueError("Windows 日历保存需要 Python 3.12.4 或更新版本")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name == "nt":
            from private_data import check_windows_acl

            check_windows_acl(directory)
        if os.name != "nt" and directory.stat().st_mode & 0o077:
            raise ValueError("请使用仅当前用户可访问的数据目录（权限 0700）")
        self.path = directory / "calendar.sqlite3"
        for path in (
            self.path,
            Path(str(self.path) + "-wal"),
            Path(str(self.path) + "-shm"),
        ):
            if path.is_symlink() or path.is_junction():
                raise ValueError("数据文件不能是链接")
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if not self.path.is_file():
                raise ValueError("数据文件无效")
        else:
            os.close(fd)
        if os.name != "nt" and self.path.stat().st_mode & 0o077:
            raise ValueError("请将日历文件权限设为 0600")
        if os.name == "nt":
            for path in (
                self.path,
                Path(str(self.path) + "-wal"),
                Path(str(self.path) + "-shm"),
            ):
                if path.exists():
                    check_windows_acl(path)
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            app_id = db.execute("PRAGMA application_id").fetchone()[0]
            version = db.execute("PRAGMA user_version").fetchone()[0]
            tables = db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            if app_id == 0 and version == 0 and not tables:
                sql = (Path(__file__).parent / "migrations/001_events.sql").read_text(
                    encoding="utf-8"
                )
                for statement in sql.split(";"):
                    if statement.strip():
                        db.execute(statement)
                db.execute(f"PRAGMA application_id={APPLICATION_ID}")
                db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            elif app_id != APPLICATION_ID or version != SCHEMA_VERSION:
                raise ValueError("数据文件不属于此 Demo 或版本不兼容；原文件已保留")
            db.commit()
            db.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA trusted_schema=OFF")
            if hasattr(db, "setconfig"):
                db.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, True)
            with db:
                yield db
        finally:
            db.close()

    def get(self, key):
        key = event_id(key)
        with self.connection() as db:
            row = db.execute("SELECT * FROM events WHERE id=?", (key,)).fetchone()
        if row is None:
            raise NotFound("日程不存在，可能已被删除")
        return _record(row)

    def create(self, key, payload):
        key = event_id(key)
        event = _calendar_event(payload)
        content = json.dumps(event, ensure_ascii=False, sort_keys=True)
        start, end = _keys(event)
        now = datetime.now(timezone.utc).isoformat()
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT * FROM events WHERE id=?", (key,)).fetchone()
            if previous is not None:
                if previous["payload"] != content:
                    raise Conflict("同一保存请求包含不同内容，请刷新后再保存")
                return _record(previous)
            if db.execute("SELECT count(*) FROM events").fetchone()[0] >= MAX_EVENTS:
                raise ValueError("本地日历最多保存 10000 条日程，请先备份并清理")
            db.execute(
                "INSERT INTO events VALUES (?,1,?,?,?,?,?,?)",
                (key, content, int(event["all_day"]), start, end, now, now),
            )
            row = db.execute("SELECT * FROM events WHERE id=?", (key,)).fetchone()
        return _record(row)

    def update(self, key, version, payload):
        key, version = event_id(key), version_number(version)
        event = _calendar_event(payload)
        start, end = _keys(event)
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            cursor = db.execute(
                "UPDATE events SET version=version+1,payload=?,all_day=?,start_key=?,end_key=?,updated_at=? WHERE id=? AND version=?",
                (
                    json.dumps(event, ensure_ascii=False, sort_keys=True),
                    int(event["all_day"]),
                    start,
                    end,
                    datetime.now(timezone.utc).isoformat(),
                    key,
                    version,
                ),
            )
            if cursor.rowcount != 1:
                self._missing_or_conflict(db, key)
            row = db.execute("SELECT * FROM events WHERE id=?", (key,)).fetchone()
        return _record(row)

    def delete(self, key, version):
        key, version = event_id(key), version_number(version)
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if (
                db.execute(
                    "DELETE FROM events WHERE id=? AND version=?", (key, version)
                ).rowcount
                != 1
            ):
                self._missing_or_conflict(db, key)

    @staticmethod
    def _missing_or_conflict(db, key):
        if not db.execute("SELECT 1 FROM events WHERE id=?", (key,)).fetchone():
            raise NotFound("日程已删除，请刷新日历")
        raise Conflict("日程已在其他页面修改，请重新打开后再编辑；本次输入尚未保存")

    def list_range(self, start_day, end_day, start_utc, end_utc):
        if not all(
            isinstance(x, str) and len(x) <= 40
            for x in (start_day, end_day, start_utc, end_utc)
        ):
            raise ValueError("查询范围无效")
        start, end = date.fromisoformat(start_day), date.fromisoformat(end_day)
        if (
            start.isoformat() != start_day
            or end.isoformat() != end_day
            or not 0 < (end - start).days <= 93
        ):
            raise ValueError("查询范围必须在 1–93 天之间")
        left, right = _utc(start_utc), _utc(end_utc)
        ldt, rdt = datetime.fromisoformat(left), datetime.fromisoformat(right)
        if (
            not 0 < (rdt - ldt).total_seconds() <= 95 * 86400
            or abs((ldt.date() - start).days) > 1
            or abs((rdt.date() - end).days) > 1
        ):
            raise ValueError("日期与时区范围不一致")
        with self.connection() as db:
            rows = db.execute(
                "SELECT * FROM events WHERE (all_day=1 AND start_key<? AND end_key>=?) OR (all_day=0 AND start_key<? AND end_key>?) ORDER BY start_key,id LIMIT ?",
                (end_day, start_day, right, left, PAGE_LIMIT + 1),
            ).fetchall()
        return {
            "events": [_record(row, summary=True) for row in rows[:PAGE_LIMIT]],
            "truncated": len(rows) > PAGE_LIMIT,
        }

    def backup(self):
        with self.connection() as db:
            rows = db.execute(
                "SELECT * FROM events ORDER BY start_key,id LIMIT ?", (MAX_EVENTS + 1,)
            ).fetchall()
        if len(rows) > MAX_EVENTS:
            raise ValueError("日历过大，无法导出")
        return {
            "schema_version": SCHEMA_VERSION,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "events": [_record(row) for row in rows],
        }
