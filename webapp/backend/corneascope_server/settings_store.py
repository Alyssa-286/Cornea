"""Application settings with defaults, validation and audited updates.

None of these values are medical storage limits. Temperature limits live only on each storage
unit record and must come from the authorised local protocol. ``demo.thresholds`` applies to
DEMO units only and is labelled as illustrative.
"""

from __future__ import annotations

import copy
from typing import Any

from .db import Database

DEFAULTS: dict[str, Any] = {
    "monitoring": {
        # A reading is stale when older than expected_interval_min x stale_factor.
        "stale_factor": 2.0,
        "default_interval_min": 15,
    },
    "alerts": {
        "deadline_warning_hours": 24,
        "auto_resolve_on_recovery": False,
        "rules_enabled": {
            "above_upper_bound": True,
            "below_lower_bound": True,
            "above_warning_threshold": True,
            "below_warning_threshold": True,
            "excursion_duration": True,
            "stale_reading": True,
            "sensor_error": True,
            "door_open": True,
            "deadline_approaching": True,
            "deadline_missed": True,
            "review_overdue": True,
        },
    },
    "notifications": {
        "browser_enabled": True,
        "email_enabled": False,
        "email_recipients": [],
        "email_min_severity": "critical",
        "max_attempts": 3,
    },
    "demo": {
        "show_demo_data": True,
        "simulator_enabled": False,
        "simulator_interval_min": 5,
        "thresholds": {
            "label": "Illustrative DEMO thresholds only — not official medical storage limits",
            "lower_limit_c": 2.0, "warn_low_c": 3.0, "warn_high_c": 7.0, "upper_limit_c": 8.0,
            "excursion_minutes": 30,
        },
    },
    "sensor": {
        "ingest_enabled": True,
        "max_future_skew_min": 5,
    },
    "inventory": {
        "categories": ["cornea", "reagent", "culture_media", "other"],
        "statuses": ["registered", "in_storage", "under_review", "on_hold", "in_use", "transferred", "released", "discarded"],
        "terminal_statuses": ["transferred", "released", "discarded"],
    },
}

SECTIONS = tuple(DEFAULTS)


class SettingsError(ValueError):
    pass


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def get_section(db: Database, section: str) -> dict[str, Any]:
    if section not in DEFAULTS:
        raise SettingsError(f"Unknown settings section {section!r}")
    return _merge(DEFAULTS[section], db.get_setting(f"settings.{section}", {}) or {})


def all_settings(db: Database) -> dict[str, Any]:
    return {s: get_section(db, s) for s in SECTIONS}


def _num(value: Any, name: str, lo: float, hi: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise SettingsError(f"{name} must be a number") from None
    if not lo <= number <= hi:
        raise SettingsError(f"{name} must be between {lo} and {hi}")
    return number


def validate_section(section: str, value: dict[str, Any]) -> dict[str, Any]:
    merged = _merge(DEFAULTS[section], value)
    if section == "monitoring":
        merged["stale_factor"] = _num(merged["stale_factor"], "stale_factor", 1.0, 100.0)
        merged["default_interval_min"] = _num(merged["default_interval_min"], "default_interval_min", 0.5, 10080)
    elif section == "alerts":
        merged["deadline_warning_hours"] = _num(merged["deadline_warning_hours"], "deadline_warning_hours", 0, 24 * 60)
        merged["auto_resolve_on_recovery"] = bool(merged["auto_resolve_on_recovery"])
        unknown = set(merged["rules_enabled"]) - set(DEFAULTS["alerts"]["rules_enabled"])
        if unknown:
            raise SettingsError(f"Unknown alert rules: {sorted(unknown)}")
        merged["rules_enabled"] = {k: bool(v) for k, v in merged["rules_enabled"].items()}
    elif section == "notifications":
        recipients = merged["email_recipients"]
        if not isinstance(recipients, list) or any(not isinstance(r, str) or "@" not in r or len(r) > 200 for r in recipients):
            raise SettingsError("email_recipients must be a list of e-mail addresses")
        if merged["email_min_severity"] not in ("info", "warning", "critical"):
            raise SettingsError("email_min_severity must be info, warning or critical")
        merged["max_attempts"] = int(_num(merged["max_attempts"], "max_attempts", 1, 10))
        merged["email_enabled"] = bool(merged["email_enabled"])
        merged["browser_enabled"] = bool(merged["browser_enabled"])
    elif section == "demo":
        t = merged["thresholds"]
        for key in ("lower_limit_c", "warn_low_c", "warn_high_c", "upper_limit_c"):
            t[key] = _num(t[key], key, -273.15, 200)
        if not t["lower_limit_c"] <= t["warn_low_c"] <= t["warn_high_c"] <= t["upper_limit_c"]:
            raise SettingsError("Demo thresholds must satisfy lower ≤ warn_low ≤ warn_high ≤ upper")
        t["excursion_minutes"] = _num(t["excursion_minutes"], "excursion_minutes", 0, 10080)
        merged["simulator_interval_min"] = _num(merged["simulator_interval_min"], "simulator_interval_min", 0.5, 1440)
        merged["simulator_enabled"] = bool(merged["simulator_enabled"])
        merged["show_demo_data"] = bool(merged["show_demo_data"])
    elif section == "sensor":
        merged["ingest_enabled"] = bool(merged["ingest_enabled"])
        merged["max_future_skew_min"] = _num(merged["max_future_skew_min"], "max_future_skew_min", 0, 1440)
    elif section == "inventory":
        for key in ("categories", "statuses", "terminal_statuses"):
            values = merged[key]
            if not isinstance(values, list) or not values or any(not isinstance(v, str) or not v.strip() or len(v) > 40 for v in values):
                raise SettingsError(f"{key} must be a non-empty list of short names")
            merged[key] = [v.strip() for v in values]
        if not set(merged["terminal_statuses"]) <= set(merged["statuses"]):
            raise SettingsError("terminal_statuses must be a subset of statuses")
    return merged


def update_section(db: Database, section: str, value: dict[str, Any], actor: str) -> dict[str, Any]:
    if section not in DEFAULTS:
        raise SettingsError(f"Unknown settings section {section!r}")
    before = get_section(db, section)
    validated = validate_section(section, value)
    db.set_setting(f"settings.{section}", validated, actor)
    db.audit(actor, "settings.update", "settings", section, {"before": before, "after": validated})
    return validated
