import test from "node:test";
import assert from "node:assert/strict";
import {
  dateKey,
  monthGrid,
  onDay,
  editorEvent,
  monthRange,
  compareRows,
  timeLabel,
  restoreDay,
} from "../web/calendar_model.mjs";

test("view date restores explicit URL before local preference and rejects invalid dates", () => {
  assert.equal(
    restoreDay("#date=2026-11-11", "2027-01-09", "2026-12-07"),
    "2026-11-11",
  );
  assert.equal(restoreDay("", "2027-01-09", "2026-12-07"), "2027-01-09");
  for (const invalid of [
    "2026-02-30",
    "0001-01-01",
    "9999-12-01",
    "<script>",
    "",
    null,
  ]) {
    assert.equal(
      restoreDay("#date=" + encodeURIComponent(invalid), invalid, "2026-12-07"),
      "2026-12-07",
    );
  }
});

test("Monday-first six-week grid includes adjacent months", () => {
  const days = monthGrid(2026, 11);
  assert.equal(days.length, 42);
  assert.equal(days[0], "2026-11-30");
  assert.equal(days[41], "2027-01-10");
  assert.equal(monthGrid(2024, 1).includes("2024-02-29"), true);
});
test("all-day end inclusive, timed midnight end exclusive", () => {
  const midnight = new Date(2026, 11, 8).toISOString();
  const start = new Date(2026, 11, 7, 23).toISOString();
  assert.equal(
    onDay({ all_day: false, start, end: midnight }, "2026-12-07"),
    true,
  );
  assert.equal(
    onDay({ all_day: false, start, end: midnight }, "2026-12-08"),
    false,
  );
  assert.equal(
    onDay(
      { all_day: true, start: "2026-12-07", end: "2026-12-08" },
      "2026-12-08",
    ),
    true,
  );
});
test("editor preserves original fixed offset and wall time", () => {
  const value = editorEvent({
    all_day: false,
    start: "2026-12-07T14:00:00+08:00",
    end: "2026-12-07T16:00:00+08:00",
    utc_offset: "+08:00",
  });
  assert.equal(value.start, "2026-12-07T14:00:00");
  assert.equal(value.utc_offset, "+08:00");
});
test("range follows local midnights through DST, never assumes 24 hour days", () => {
  const range = monthRange(2026, 2);
  assert.equal(range.start_day, "2026-02-23");
  assert.equal(dateKey(new Date(range.start_utc)), range.start_day);
  assert.equal(dateKey(new Date(range.end_utc)), range.end_day);
});
test("agenda orders timed events by instant across UTC offsets", () => {
  const early = {
    id: "a",
    event: { all_day: false, start: "2026-12-07T10:00:00+08:00" },
  };
  const late = {
    id: "b",
    event: { all_day: false, start: "2026-12-07T09:00:00-05:00" },
  };
  assert.deepEqual(
    [late, early].sort(compareRows).map((row) => row.id),
    ["a", "b"],
  );
});
test("multi-day time labels show endpoint dates instead of tomorrow", () => {
  const event = {
    all_day: false,
    start: new Date(2026, 11, 7, 9).toISOString(),
    end: new Date(2026, 11, 10, 18).toISOString(),
  };
  assert.match(timeLabel(event, "2026-12-07"), /2026-12-10/);
  assert.match(timeLabel(event, "2026-12-09"), /2026-12-07/);
});
