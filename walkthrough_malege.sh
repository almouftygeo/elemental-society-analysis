#!/bin/bash
echo "=============================================="
echo " MALEG INGESTION → ML-READY: FULL WALKTHROUGH"
echo "=============================================="

echo ""
echo "=== 1. REPO STATE ==="
git rev-parse --abbrev-ref HEAD
git rev-parse --short HEAD

echo ""
echo "=== 2. SYNTHETIC DATA (3 sources) ==="
echo "--- Sensors ---"
cat data/raw/sensor_001.json
cat data/raw/sensor_002.json
echo "--- Laboratory (censored) ---"
cat data/raw/lab_results.csv
echo "--- Events ---"
cat data/raw/event_001.json

echo ""
echo "=== 3. RUN PIPELINE (adapters → canonical → validation → raw DB) ==="
python -m elemental_society_analysis.core.run_maleg_pipeline \
  --config configs/maleg_run_001.yaml

echo ""
echo "=== 4. INSPECT RAW DB (immutability) ==="
python - << 'PYEOF'
import sqlite3
conn = sqlite3.connect("data/raw_db/maleg_raw.db")
for table in ("raw_sensor_payload", "raw_lab_payload", "raw_event_payload"):
    print(f"{table}: {conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]}")
conn.close()
PYEOF

echo ""
echo "=== 5. INSPECT CENSORED LAB RESULT ==="
python - << 'PYEOF'
import sqlite3, json
conn = sqlite3.connect("data/raw_db/maleg_raw.db")
rows = conn.execute(
    "SELECT raw_json FROM raw_lab_payload WHERE raw_json LIKE '%<0.5%'"
).fetchall()
for (raw,) in rows:
    print(json.dumps(json.loads(raw), indent=2))
conn.close()
PYEOF

echo ""
echo "=== 6. BUILD ML-READY FEATURES (time-aware integration) ==="
python scripts/build_features.py

echo ""
echo "=== 7. INSPECT ML-READY FEATURES ==="
cat data/processed/ml_ready_features.csv

echo ""
echo "=== 8. TESTS (prove each layer) ==="
python -m pytest tests/ -v --tb=short

echo ""
echo "=== 9. GIT HISTORY (audit trail) ==="
git --no-pager log --oneline -10

echo ""
echo "=============================================="
echo " END OF WALKTHROUGH"
echo "=============================================="
