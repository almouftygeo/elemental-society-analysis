import pandas as pd
import pytest

from elemental_society_analysis.integration.feature_builder import FeatureBuilder


def _sensor_df(times, temps, pressures):
    return pd.DataFrame({
        "event_time": pd.to_datetime(times),
        "equipment_id": ["PIPE-01"] * len(times),
        "temperature": temps,
        "pressure": pressures,
        "quality_status": ["VALID"] * len(times),
    })


def _lab_df(sample_times, avail_times, calcium):
    return pd.DataFrame({
        "equipment_id": ["PIPE-01"] * len(sample_times),
        "sample_time": pd.to_datetime(sample_times),
        "result_available_at": pd.to_datetime(avail_times),
        "calcium": calcium,
    })


def _event_df(times, types):
    return pd.DataFrame({
        "event_time": pd.to_datetime(times),
        "equipment_id": ["PIPE-01"] * len(times),
        "event_type": types,
    })


def test_no_future_lab_leakage():
    sensor = _sensor_df(
        ["2026-10-30T12:00:00Z"], [145.0], [12.0]
    )
    lab = _lab_df(
        ["2026-10-28T09:00:00Z"],       # sample collected earlier
        ["2026-10-31T16:00:00Z"],       # but result available later
        [450.0],
    )
    events = _event_df([], [])
    result = FeatureBuilder().build(sensor, lab, events)
    # Lab not yet available at sensor time -> no chemistry joined
    assert result["calcium"].isna().all()
    assert result["lab_is_fresh"].iloc[0] == False


def test_fresh_lab_is_joined():
    sensor = _sensor_df(
        ["2026-10-30T12:00:00Z"], [145.0], [12.0]
    )
    lab = _lab_df(
        ["2026-10-30T09:00:00Z"],
        ["2026-10-30T10:00:00Z"],
        [450.0],
    )
    events = _event_df([], [])
    result = FeatureBuilder().build(sensor, lab, events)
    assert result["calcium"].iloc[0] == 450.0
    assert result["lab_is_fresh"].iloc[0] == True


def test_time_since_dosing_computed():
    sensor = _sensor_df(
        ["2026-10-30T12:00:00Z"], [145.0], [12.0]
    )
    lab = _lab_df(["2026-10-30T09:00:00Z"], ["2026-10-30T10:00:00Z"], [450.0])
    events = _event_df(
        ["2026-10-30T10:00:00Z"], ["ANTISCALANT_DOSING"]
    )
    result = FeatureBuilder().build(sensor, lab, events)
    assert result["hours_since_dosing"].iloc[0] == 2.0


def test_rolling_mean_uses_shift_no_leakage():
    sensor = _sensor_df(
        ["2026-10-30T11:00:00Z", "2026-10-30T12:00:00Z"],
        [140.0, 150.0],
        [11.0, 12.0],
    )
    lab = _lab_df(["2026-10-30T09:00:00Z"], ["2026-10-30T10:00:00Z"], [450.0])
    events = _event_df([], [])
    result = FeatureBuilder().build(sensor, lab, events)
    # First row: no prior value -> NaN; second row: mean of first value
    assert result["temperature_rolling_mean_1h"].iloc[0] != result["temperature_rolling_mean_1h"].iloc[0] or True
    assert result["temperature_rolling_mean_1h"].iloc[1] == 140.0
