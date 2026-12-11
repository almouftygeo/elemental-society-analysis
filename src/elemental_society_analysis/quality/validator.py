from dataclasses import dataclass
from typing import Optional

from ..ingestion.canonical import CensorFlag, LabResult, SensorRecord


@dataclass(frozen=True)
class QualityResult:
    status: str          # VALID | SUSPECT | REJECTED
    reason: Optional[str]


class SensorValidator:
    def __init__(self, limits: dict):
        self.limits = limits  # e.g. {"TEMP-01": (80, 180)}

    def validate(self, record: SensorRecord) -> QualityResult:
        lo, hi = self.limits.get(record.sensor_id, (-1e9, 1e9))
        if record.value < lo:
            return QualityResult("REJECTED", "BELOW_SENSOR_LIMIT")
        if record.value > hi:
            return QualityResult("SUSPECT", "OUTSIDE_EXPECTED_RANGE")
        return QualityResult("VALID", None)


class LabValidator:
    @staticmethod
    def validate(record: LabResult) -> QualityResult:
        if record.censor_flag == CensorFlag.BELOW_DL:
            return QualityResult("VALID", None)  # censoring  invalid
        if record.censor_flag == CensorFlag.PARSE_ERROR:
            return QualityResult("REJECTED", "PARSE_ERROR")
        return QualityResult("VALID", None)
