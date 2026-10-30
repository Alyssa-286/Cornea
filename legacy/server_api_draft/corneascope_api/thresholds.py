"""Temperature/status/alert evaluation - pure functions, heavily unit-tested.

Status model (per storage unit):
- **critical**: latest reading outside the permitted bounds, or latest sensor status == error.
- **warning**: latest reading inside bounds but outside the configured warning thresholds, or
  door open when reported, or reading stale (older than staleness window) while older valid data exists.
- **normal**: latest valid reading inside all configured limits and fresh.
- **unknown**: no valid recent reading exists (never reported, only first-frame errors, or
  monitoring unavailable). Never reported as normal/warning.

Limits come only from the configured unit record. Units with NULL bounds never show "normal"
compliance; they surface LIMITS NOT CONFIGURED (treated as unknown with an explicit reason).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

Zone = str  # critical_low | warning_low | normal | warning_high | critical_high | unknown | error


def parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.strptime(value.replace("Z", "+0000"), "%Y-%m-%dT%H:%M:%S%z")
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def minutes_since(value: str | None, now: datetime | None = None) -> float | None:
    dt = parse_utc(value)
    if dt is None:
        return None
    now = now or datetime.now(timezone.utc)
    return max(0.0, (now - dt).total_seconds() / 60.0)


@dataclass(frozen=True)
class Limits:
    low_critical: float | None
    low_warn: float | None
    warn_high: float | None
    high_critical: float | None

    @property
    def configured(self) -> bool:
        return self.low_critical is not None and self.high_critical is not None

    @classmethod
    def from_unit(cls, unit: dict[str, Any]) -> "Limits":
        return cls(unit.get("temp_low_critical"), unit.get("temp_low_warn"),
                   unit.get("temp_warn_high"), unit.get("temp_high_critical"))

    def describe(self) -> str:
        if not self.configured:
            return "LIMITS NOT CONFIGURED"
        return f"{self.low_critical}..{self.high_critical} °C permitted"


def temperature_zone(value: float, limits: Limits) -> str:
    """Zone for a single temperature value or 'unknown' semantics handled by caller."""
    if not limits.configured:
        return "unknown"
    if limits.low_critical is not None and value < limits.low_critical:
        return "critical_low"
    if limits.high_critical is not None and value > limits.high_critical:
        return "critical_high"
    if limits.low_warn is not None and value < limits.low_warn:
        return "warning_low"
    if limits.warn_high is not None and value > limits.warn_high:
        return "warning_high"
    return "normal"


def zone_severity(zone: str) -> str:
    if zone.startswith("critical"):
        return "critical"
    if zone.startswith("warning"):
        return "warning"
    return "info"


def evaluate_reading(temperature: float | None, status: str, limits: Limits) -> tuple[str, str]:
    """Return (zone, severity) for one reading. status='error' wins."""
    if status == "error" or temperature is None:
        return ("error", "critical")
    zone = temperature_zone(temperature, limits)
    return (zone, zone_severity(zone))


def is_stale(recorded_utc: str | None, interval_min: float, stale_factor: float,
             now: datetime | None = None) -> bool:
    age = minutes_since(recorded_utc, now)
    if age is None:
        return True
    return age > max(interval_min, 1.0) * stale_factor


STATUS_RANK = {"unknown": -1, "normal": 0, "warning": 1, "critical": 2}


def unit_status(
    *,
    limits: Limits,
    interval_min: float,
    stale_factor: float,
    latest: dict[str, Any] | None,          # latest valid reading row (may be None)
    latest_error: dict[str, Any] | None,    # latest error reading row (may be None)
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute the display status of a unit from its latest readings."""
    now = now or datetime.now(timezone.utc)
    result: dict[str, Any] = {"limits_configured": limits.configured, "limits_text": limits.describe()}
    if not limits.configured:
        result.update({"status": "unknown", "reason": "LIMITS NOT CONFIGURED — monitoring cannot claim compliance"})
        return result
    if latest_error and (latest is None or (parse_utc(latest_error["recorded_utc"] or "") or now)
                         >= (parse_utc(latest["recorded_utc"] or "") or now)):
        result.update({"status": "critical", "reason": "sensor error: " + (latest_error.get("error_code") or "unspecified"),
                       "reading": latest_error, "resource": "error"})
        return result
    if latest is None:
        result.update({"status": "unknown", "reason": "no valid reading has ever been reported"})
        return result
    zone, severity = evaluate_reading(latest.get("temperature_c"), latest.get("status", "ok"), limits)
    stale = is_stale(latest["recorded_utc"], interval_min, stale_factor, now)
    if stale:
        # A stale sensor is never shown as normal even if the last value was in limits.
        status = "warning" if severity == "info" else severity
        reason = f"reading is stale ({latest['recorded_utc']}; expected ≤ {format_utc(now)})"
        result.update({"status": status, "reason": reason, "reading": latest, "zone": zone, "stale": True})
        return result
    status = severity if severity != "info" else "normal"
    reason = {
        "normal": "latest reading within configured limits",
        "warning": f"{zone.replace('_', ' ')}: {latest['temperature_c']} °C vs {limits.describe()}",
        "critical": f"{zone.replace('_', ' ')}: {latest['temperature_c']} °C vs {limits.describe()}",
    }[{"info": "normal", "warning": "warning", "critical": "critical"}[severity]]
    door = latest.get("door_open")
    if door == 1 and status == "normal":
        status, reason = "warning", "door reported open"
    result.update({"status": status, "reason": reason, "reading": latest, "zone": zone, "stale": False})
    return result


def deadline_condition(deadline_utc: str | None, warn_hours: float,
                       now: datetime | None = None) -> str:
    """'' | 'approaching' | 'missed' for an inventory deadline."""
    dt = parse_utc(deadline_utc)
    if dt is None:
        return ""
    now = now or datetime.now(timezone.utc)
    if dt < now:
        return "missed"
    if (dt - now).total_seconds() / 3600.0 <= warn_hours:
        return "approaching"
    return ""
