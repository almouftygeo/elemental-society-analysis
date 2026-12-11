-- 1. Rows per table
SELECT 'sensor' AS tbl, COUNT(*) AS n FROM raw_sensor_payload
UNION ALL SELECT 'lab', COUNT(*) FROM raw_lab_payload
UNION ALL SELECT 'event', COUNT(*) FROM raw_event_payload;

-- 2. Look at a few lab rows
SELECT * FROM raw_lab_payload LIMIT 5;

-- 3. Count censored values
SELECT COUNT(*) AS censored_rows FROM raw_lab_payload WHERE raw_json LIKE '%<%';

-- 4. Find repeated payloads
SELECT substr(raw_json, 1, 70) AS payload_start, COUNT(*) AS n
FROM raw_lab_payload
GROUP BY raw_json
ORDER BY n DESC
LIMIT 10;
