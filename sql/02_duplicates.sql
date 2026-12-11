-- 1. Rows per ingestion run (same received_at = same run)
SELECT received_at, COUNT(*) AS rows_in_run
FROM raw_lab_payload
GROUP BY received_at
ORDER BY received_at;

-- 2. Distinct payloads vs total rows, per table
SELECT 'lab' AS tbl, COUNT(*) AS total_rows, COUNT(DISTINCT raw_json) AS distinct_payloads FROM raw_lab_payload
UNION ALL SELECT 'sensor', COUNT(*), COUNT(DISTINCT raw_json) FROM raw_sensor_payload
UNION ALL SELECT 'event', COUNT(*), COUNT(DISTINCT raw_json) FROM raw_event_payload;

-- 3. Sensor payloads
SELECT received_at, substr(raw_json, 1, 80) AS payload_start FROM raw_sensor_payload ORDER BY received_at;

-- 4. The event row
SELECT * FROM raw_event_payload;
