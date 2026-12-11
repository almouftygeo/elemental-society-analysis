import sqlite3

from elemental_society_analysis.ingestion.lab_adapter import LabCSVAdapter
from elemental_society_analysis.ingestion.sensor_adapter import SensorAdapter
from elemental_society_analysis.storage.raw_repository import RawRepository

LAB_CSV = (
    "sample_id;sampling_point_id;calcium;silica;chloride;sample_time;result_available_at\n"
    "S002;SP-01;<0.5;175;1180;2026-11-12T09:00:00Z;2026-11-12T15:00:00Z\n"
)
SENSOR = {
    "tag": "TEMP-01", "value": 145.2, "unit": "C",
    "time": "2026-11-12T10:00:00Z", "equipment": "PIPE-01",
}


def _count(db_path, table):
    with sqlite3.connect(db_path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_same_record_gets_same_id(tmp_path):
    csv_path = tmp_path / "lab.csv"
    csv_path.write_text(LAB_CSV, encoding="utf-8")
    first = [r.result_id for r in LabCSVAdapter().parse(str(csv_path))]
    second = [r.result_id for r in LabCSVAdapter().parse(str(csv_path))]
    assert first == second
    assert SensorAdapter().parse(SENSOR).measurement_id == SensorAdapter().parse(SENSOR).measurement_id


def test_repeated_ingest_does_not_duplicate(tmp_path):
    csv_path = tmp_path / "lab.csv"
    csv_path.write_text(LAB_CSV, encoding="utf-8")
    db = str(tmp_path / "raw.db")
    repo = RawRepository(db)
    for _ in range(3):
        for rec in LabCSVAdapter().parse(str(csv_path)):
            repo.save_lab(rec)
        repo.save_sensor(SensorAdapter().parse(SENSOR))
    assert _count(db, "raw_lab_payload") == 3
    assert _count(db, "raw_sensor_payload") == 1
