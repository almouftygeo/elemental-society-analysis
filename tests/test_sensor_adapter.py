import json
from datetime import datetime, timezone

import pytest

from elemental_society_analysis.ingestion.sensor_adapter import SensorAdapter


def test_valid_sensor_json_is_parsed():
    payload = {
        "tag": "TEMP-01",
        "value": 145.2,
        "unit": "C",
        "time": "2026-11-12T10:00:00Z",
        "equipment": "PIPE-01",
    }
    record = SensorAdapter().parse(payload)

    assert record.sensor_id == "TEMP-01"
    assert record.value == 145.2
    assert record.unit == "C"
    assert record.equipment_id == "PIPE-01"
    assert record.event_time.tzinfo is not None


def test_missing_field_raises_error():
    payload = {
        "tag": "TEMP-01",
        "value": 145.2,
        "unit": "C",
        # "time" is missing
    }
    with pytest.raises(ValueError, match="Missing required fields"):
        SensorAdapter().parse(payload)


def test_string_json_is_also_accepted():
    raw = json.dumps({
        "tag": "PRESS-01",
        "value": 12.5,
        "unit": "bar",
        "time": "2026-11-12T10:00:00Z",
    })
    record = SensorAdapter().parse(raw)
    assert record.sensor_id == "PRESS-01"
    assert record.value == 12.5


def test_naive_timestamp_raises_error():
    payload = {
        "tag": "TEMP-01",
        "value": 145.2,
        "unit": "C",
        "time": "2026-11-12T10:00:00",  # no timezone
    }
    with pytest.raises(ValueError, match="timezone-aware"):
        SensorAdapter().parse(payload)
