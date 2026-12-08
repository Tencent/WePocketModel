CREATE TABLE events (
    id TEXT PRIMARY KEY,
    version INTEGER NOT NULL CHECK(version > 0),
    payload TEXT NOT NULL,
    all_day INTEGER NOT NULL CHECK(all_day IN (0, 1)),
    start_key TEXT NOT NULL,
    end_key TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX events_range ON events(all_day, start_key, end_key);
