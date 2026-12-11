#!/bin/bash
echo "=============================================="
echo " MALEG INGESTION PIPELINE - LIVE DEMO"
echo "=============================================="

echo ""
echo "=== 1. REPO STATE ==="
git rev-parse --abbrev-ref HEAD
git rev-parse --short HEAD

echo ""
echo "=== 2. ARCHITECTURE (layers) ==="
echo "1. Source-specific adapters"
echo "2. Canonical data model"
echo "3. Quality validation"
echo "4. Immutable raw storage"
echo "5. Time-aware integration"
echo "6. ML-ready features"

echo ""
echo "=== 3. SYNTHETIC DATA (3 sources) ==="
echo "--- Sensors ---"
cat data/raw/sensor_001.json
cat data/raw/sensor_002.json
echo "--- Laboratory (censored) ---"
cat data/raw/lab_results.csv
echo "--- Events ---"
cat data/raw/event_001.json

echo ""
echo "=== 4. RUN PIPELINE (ingestion → validation → storage) ==="
python -m elemental_society_analysis.core.run_maleg_pipeline \
  --config configs/maleg_run_001.yaml

echo ""
echo "=== 5. INSPECT RAW DB (immutability) ==="
sqlite3 data/raw_db/maleg_raw.db "SELECT COUNT(*) FROM raw_sensor_payload;"
sqlite3 data/raw_db/maleg_raw.db "SELECT COUNT(*) FROM raw_lab_payload;"
sqlite3 data/raw_db/maleg_raw.db "SELECT COUNT(*) FROM raw_event_payload;"

echo ""
echo "=== 6. INSPECT CENSORED LAB RESULT ==="
sqlite3 data/raw_db/maleg_raw.db \
  "SELECT raw_json FROM raw_lab_payload WHERE raw_json LIKE '%<0.5%';"

echo ""
echo "=== 7. TESTS (prove each layer) ==="
python -m pytest tests/ -v --tb=short

echo ""
echo "=== 8. GIT HISTORY (audit trail) ==="
git --no-pager log --oneline -8

echo ""
echo "=============================================="
echo " END OF DEMO"
echo "=============================================="
