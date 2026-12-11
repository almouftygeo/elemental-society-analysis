CREATE TABLE IF NOT EXISTS raw_sensor_payload (
    payload_id TEXT PRIMARY KEY,
    received_at TEXT NOT NULL,
    source_system TEXT NOT NULL,
    raw_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_lab_payload (
    payload_id TEXT PRIMARY KEY,
    received_at TEXT NOT NULL,
    source_system TEXT NOT NULL,
    raw_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_event_payload (
    payload_id TEXT PRIMARY KEY,
    received_at TEXT NOT NULL,
    source_system TEXT NOT NULL,
    raw_json TEXT NOT NULL
);
