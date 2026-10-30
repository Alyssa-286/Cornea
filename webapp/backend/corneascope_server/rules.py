"""Pure monitoring rules: limits, zones, staleness, unit status and inventory deadlines.

All limits come from the storage-unit record (authorised protocol). A unit without both
lower and upper limits is LIMITS NOT CONFIGURED and is never reported as normal/compliant.
A stale, missing or erroring sensor is reported as UNKNOWN, never as normal.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from . import LIMITS_NOT_CONFIGURED

PHYSICAL_MIN_C = -273.15
PHYSICAL_MAX_C = 200.0


def parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip().replace(" ", "T")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def fmt_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class Limits:
    lower: float | None
    upper: float | None
    warn_low: float | None = None
    warn_high: float | None = None
    excursion_minutes: float | None = None

    @classmethod
    def from_unit(cls, unit: dict[str, Any]) -> "Limits":
        return cls(unit.get("lower_limit_c"), unit.get("upper_limit_c"), unit.get("warn_low_c"),
                   unit.get("warn_high_c"), unit.get("excursion_minutes"))

    @property
    def configured(self) -> bool:
        return self.lower is not None and self.upper is not None

    def describe(self) -> str:
        if not self.configured:
            return LIMITS_NOT_CONFIGURED
        text = f"permitted {self.lower:g} to {self.upper:g} °C"
        if self.warn_low is not None or self.warn_high is not None:
            lo = f"{self.warn_low:g}" if self.warn_low is not None else "—"
            hi = f"{self.warn_high:g}" if self.warn_high is not None else "—"
            text += f"; warning band {lo} to {hi} °C"
        return text


def validate_limits(limits: Limits) -> list[str]:
    problems = []
    values = [limits.lower, limits.upper, limits.warn_low, limits.warn_high]
    for v in values:
        if v is not None and not PHYSICAL_MIN_C <= v <= PHYSICAL_MAX_C:
            problems.append(f"limit {v} °C is outside the physically plausible range")
    if (limits.lower is None) != (limits.upper is None):
        problems.append("lower and upper limits must be configured together (or both left empty)")
    if limits.configured:
        if limits.lower >= limits.upper:
            problems.append("lower limit must be below upper limit")
        if limits.warn_low is not None and not limits.lower <= limits.warn_low <= limits.upper:
            problems.append("lower warning threshold must lie within the permitted limits")
        if limits.warn_high is not None and not limits.lower <= limits.warn_high <= limits.upper:
            problems.append("upper warning threshold must lie within the permitted limits")
        if limits.warn_low is not None and limits.warn_high is not None and limits.warn_low > limits.warn_high:
            problems.append("lower warning threshold must not exceed upper warning threshold")
    elif limits.warn_low is not None or limits.warn_high is not None:
        problems.append("warning thresholds require permitted lower and upper limits")
    if limits.excursion_minutes is not None and limits.excursion_minutes < 0:
        problems.append("excursion duration must be non-negative")
    return problems


def validate_temperature(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("temperature must be a number") from None
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError("temperature must be finite")
    if not PHYSICAL_MIN_C <= number <= PHYSICAL_MAX_C:
        raise ValueError(f"temperature {number} °C is outside the plausible range {PHYSICAL_MIN_C}..{PHYSICAL_MAX_C} °C")
    return number


def zone(temperature: float, limits: Limits) -> str:
    """'critical_high' | 'critical_low' | 'warning_high' | 'warning_low' | 'normal' | 'unconfigured'."""
    if not limits.configured:
        return "unconfigured"
    if temperature > limits.upper:
        return "critical_high"
    if temperature < limits.lower:
        return "critical_low"
    if limits.warn_high is not None and temperature > limits.warn_high:
        return "warning_high"
    if limits.warn_low is not None and temperature < limits.warn_low:
        return "warning_low"
    return "normal"


def is_out_of_bounds(temperature: float | None, limits: Limits) -> bool:
    return temperature is not None and limits.configured and zone(temperature, limits).startswith("critical")


def age_minutes(recorded_utc: str | None, now: datetime) -> float | None:
    dt = parse_utc(recorded_utc)
    return None if dt is None else (now - dt).total_seconds() / 60.0


def stale_after_minutes(interval_min: float, stale_factor: float) -> float:
    return max(float(interval_min or 0), 0.5) * max(float(stale_factor or 1), 1.0)


def is_stale(recorded_utc: str | None, interval_min: float, stale_factor: float, now: datetime) -> bool:
    age = age_minutes(recorded_utc, now)
    return age is None or age > stale_after_minutes(interval_min, stale_factor)


def unit_status(unit: dict[str, Any], latest: dict[str, Any] | None, stale_factor: float, now: datetime) -> dict[str, Any]:
    """Display status for a unit from its most recent reading (any sensor status)."""
    limits = Limits.from_unit(unit)
    base = {"limits_configured": limits.configured, "limits_text": limits.describe(),
            "stale_after_min": stale_after_minutes(unit["expected_interval_min"], stale_factor)}
    if not limits.configured:
        return {**base, "status": "unknown", "reason": f"{LIMITS_NOT_CONFIGURED} — compliance cannot be assessed"}
    if latest is None:
        return {**base, "status": "unknown", "reason": "No reading has ever been received"}
    age = age_minutes(latest["recorded_utc"], now)
    if is_stale(latest["recorded_utc"], unit["expected_interval_min"], stale_factor, now):
        return {**base, "status": "unknown", "stale": True,
                "reason": f"Stale — last reading {age:.0f} min ago (expected every {unit['expected_interval_min']:g} min)"}
    if latest["sensor_status"] == "error" or latest["temperature_c"] is None:
        return {**base, "status": "unknown", "reason": f"Sensor error: {latest.get('error_code') or 'unspecified'}"}
    z = zone(latest["temperature_c"], limits)
    t = latest["temperature_c"]
    if z.startswith("critical"):
        side = "above upper" if z.endswith("high") else "below lower"
        return {**base, "status": "critical", "zone": z, "reason": f"{t:g} °C is {side} limit ({limits.describe()})"}
    if z.startswith("warning"):
        return {**base, "status": "warning", "zone": z, "reason": f"{t:g} °C is in the configured warning band"}
    if unit.get("door_monitoring") and latest.get("door_open") == 1:
        return {**base, "status": "warning", "zone": z, "reason": "Door reported open"}
    return {**base, "status": "normal", "zone": z, "reason": "Latest reading within configured limits"}


def excursion_minutes(history_desc: list[dict[str, Any]], limits: Limits) -> float | None:
    """Duration of the current continuous out-of-bounds run, from newest-first valid readings.

    Returns None when the latest valid reading is in bounds or there is no data.
    """
    run_start = run_end = None
    for row in history_desc:
        if row["sensor_status"] != "ok" or row["temperature_c"] is None:
            continue
        if is_out_of_bounds(row["temperature_c"], limits):
            run_end = run_end or parse_utc(row["recorded_utc"])
            run_start = parse_utc(row["recorded_utc"])
        else:
            break
    if run_start is None or run_end is None:
        return None
    return (run_end - run_start).total_seconds() / 60.0


def deadline_state(deadline_utc: str | None, warn_hours: float, now: datetime) -> str:
    """'' | 'approaching' | 'missed'."""
    dt = parse_utc(deadline_utc)
    if dt is None:
        return ""
    if dt <= now:
        return "missed"
    if (dt - now).total_seconds() / 3600.0 <= warn_hours:
        return "approaching"
    return ""
