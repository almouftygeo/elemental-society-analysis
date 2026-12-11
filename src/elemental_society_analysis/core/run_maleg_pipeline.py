import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from ..ingestion.sensor_adapter import SensorAdapter
from ..ingestion.lab_adapter import LabCSVAdapter
from ..ingestion.event_adapter import EventAdapter
from ..quality.validator import LabValidator, SensorValidator
from ..storage.raw_repository import RawRepository


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run(config_path: str) -> dict:
    config = load_config(config_path)
    run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"

    repo = RawRepository(config["storage"]["raw_db_path"])
    sensor_adapter = SensorAdapter()
    lab_adapter = LabCSVAdapter(decimal=config["ingestion"].get("decimal", ","))
    event_adapter = EventAdapter()
    sensor_validator = SensorValidator(config["quality"]["sensor_limits"])
    lab_validator = LabValidator()

    counts = {"sensor": 0, "lab": 0, "event": 0, "rejected": 0}

    # Sensors
    for path in config["inputs"]["sensor_jsons"]:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        record = sensor_adapter.parse(payload)
        quality = sensor_validator.validate(record)
        if quality.status == "REJECTED":
            counts["rejected"] += 1
            continue
        repo.save_sensor(record)
        counts["sensor"] += 1

    # Laboratory
    lab_records = lab_adapter.parse(config["inputs"]["lab_csv"])
    for record in lab_records:
        quality = lab_validator.validate(record)
        if quality.status == "REJECTED":
            counts["rejected"] += 1
            continue
        repo.save_lab(record)
        counts["lab"] += 1

    # Events
    for path in config["inputs"]["event_jsons"]:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        record = event_adapter.parse(payload)
        repo.save_event(record)
        counts["event"] += 1

    summary = {
        "run_id": run_id,
        "config": config_path,
        "counts": counts,
        "raw_db": config["storage"]["raw_db_path"],
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(args.config)
