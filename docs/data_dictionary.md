# Data dictionary: MALEG ingestion prototype

Source of truth: `src/elemental_society_analysis/ingestion/canonical.py`.
All timestamps are timezone-aware and stored in UTC; naive timestamps are rejected.

## Sensor record (source_system: PLC_SCADA)

| Field | Meaning | Unit / type | Time type |
|---|---|---|---|
| measurement_id | Deterministic ID from tag + time + equipment | text | n/a |
| sensor_id | Sensor tag, e.g. TEMP-01, PRESS-01 | text | n/a |
| equipment_id | Equipment the sensor belongs to, e.g. PIPE-01 | text | n/a |
| value | Measured value | per `unit` | n/a |
| unit | Unit reported by the source, e.g. C, bar | text | n/a |
| event_time | When the measurement was taken | UTC datetime | Measurement time |
| ingested_at | When the pipeline read the record | UTC datetime | Ingestion time |
| normalized_value / normalized_unit | Optional unit-normalised value; both set or both empty | float / text | n/a |
| raw_payload | Original source record, immutable | JSON | n/a |

## Laboratory result (source_system: LABORATORY, one row per analyte per sample)

| Field | Meaning | Unit / type | Time type |
|---|---|---|---|
| result_id | Deterministic ID from sampling point + sample + analyte + sample time | text | n/a |
| sample_id, sampling_point_id | Sample and where it was taken | text | n/a |
| analyte | calcium, silica or chloride | text | n/a |
| raw_string | Value exactly as the lab wrote it, e.g. `<0.5` | text | n/a |
| value | Numeric value; empty if censored, missing or unparsable | float | n/a |
| unit | Currently set to mg/L in the adapter (to confirm against lab files) | text | n/a |
| censor_flag | NONE, BELOW_DL, ABOVE_DL, MISSING or PARSE_ERROR | enum | n/a |
| detection_limit | Limit from `<x` or `>x`; required when censored | float, > 0 | n/a |
| sample_time | When the sample was taken | UTC datetime | Sample time |
| result_available_at | When the result became known (used to prevent leakage) | UTC datetime | Availability time |
| ingested_at | When the pipeline read the record | UTC datetime | Ingestion time |
| quality_status, quality_reason | VALID, SUSPECT or REJECTED, with a reason | enum / text | n/a |
| equipment_id | Optional link to the process stream | text | n/a |
| raw_payload | Whole original CSV row, immutable | JSON | n/a |

Rules enforced by the model: a censored result has no numeric value but needs a
detection limit; an uncensored result needs a numeric value.

## Operational event (source_system: OPERATOR_LOG)

| Field | Meaning | Unit / type | Time type |
|---|---|---|---|
| event_id | Source event ID, e.g. EV001 (also the raw-store key) | text | n/a |
| equipment_id | Equipment affected | text | n/a |
| event_type | e.g. ANTISCALANT_DOSING | text | n/a |
| parameters | Event details, e.g. dose in mL | mapping | n/a |
| event_time | When the event happened | UTC datetime | Event time |
| ingested_at | When the pipeline read the record | UTC datetime | Ingestion time |

## Raw store (SQLite, append-only)

Three tables: `raw_sensor_payload`, `raw_lab_payload`, `raw_event_payload`.
Columns: `payload_id` (primary key), `received_at`, `source_system`, `raw_json`.
Inserts use `INSERT OR IGNORE`, so repeated ingestion of the same record is skipped.

## Known limitations

- A changed value for an existing ID is ignored silently (no conflict check yet).
- Lab payloads are stored once per analyte, so each sample row appears three times.
- No `run_id` column yet, so rows cannot be linked to a pipeline run.
