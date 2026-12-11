import json
import sqlite3
from pathlib import Path

from ..ingestion.canonical import LabResult, OperationalEvent, SensorRecord


class RawRepository:
    """Append-only raw storage; no UPDATE/DELETE exposed."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_schema()

    def _init_schema(self):
        schema = Path(__file__).parent / "schema.sql"
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript(schema.read_text())

    def save_sensor(self, record: SensorRecord) -> str:
        return self._save(
            "raw_sensor_payload",
            record.measurement_id,
            record.ingested_at,
            record.source_system,
            record.raw_payload,
        )

    def save_lab(self, record: LabResult) -> str:
        return self._save(
            "raw_lab_payload",
            record.result_id,
            record.ingested_at,
            record.source_system,
            record.raw_payload,
        )

    def save_event(self, record: OperationalEvent) -> str:
        return self._save(
            "raw_event_payload",
            record.event_id,
            record.ingested_at,
            record.source_system,
            record.raw_payload,
        )

    def _save(self, table, payload_id, received_at, source_system, raw_payload) -> str:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                f"INSERT OR IGNORE INTO {table} "
                f"(payload_id, received_at, source_system, raw_json) "
                f"VALUES (?, ?, ?, ?)",
                (
                    payload_id,
                    received_at.isoformat(),
                    source_system,
                    json.dumps(dict(raw_payload)),
                ),
            )
        return payload_id
