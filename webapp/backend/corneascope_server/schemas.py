"""Typed request bodies (pydantic). Domain validation happens in the service modules."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoginIn(Body):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=200)


class UnitIn(Body):
    unit_code: Optional[str] = Field(None, max_length=32)
    name: Optional[str] = Field(None, max_length=200)
    category: Optional[str] = Field(None, max_length=60)
    location: Optional[str] = Field(None, max_length=200)
    storage_type: Optional[str] = Field(None, max_length=60)
    lower_limit_c: Optional[float] = None
    upper_limit_c: Optional[float] = None
    warn_low_c: Optional[float] = None
    warn_high_c: Optional[float] = None
    excursion_minutes: Optional[float] = None
    expected_interval_min: Optional[float] = None
    protocol_ref: Optional[str] = Field(None, max_length=200)
    limits_note: Optional[str] = Field(None, max_length=200)
    door_monitoring: Optional[bool] = None
    notes: Optional[str] = Field(None, max_length=2000)
    active: Optional[bool] = None


class ReadingIn(Body):
    temperature_c: Optional[float] = None
    recorded_utc: Optional[str] = Field(None, max_length=40)
    sensor_status: Literal["ok", "error"] = "ok"
    error_code: str = Field("", max_length=80)
    door_open: Optional[bool] = None
    note: str = Field("", max_length=500)


class SensorReadingIn(ReadingIn):
    unit_code: str = Field(max_length=32)


class ItemIn(Body):
    item_code: Optional[str] = Field(None, max_length=40)
    category: Optional[str] = Field(None, max_length=40)
    marker_study: Optional[str] = Field(None, max_length=120)
    unit_id: Optional[int] = None
    position: Optional[str] = Field(None, max_length=120)
    registered_utc: Optional[str] = Field(None, max_length=40)
    stored_utc: Optional[str] = Field(None, max_length=40)
    status: Optional[str] = Field(None, max_length=40)
    deadline_utc: Optional[str] = Field(None, max_length=40)
    review_due_utc: Optional[str] = Field(None, max_length=40)
    protocol_ref: Optional[str] = Field(None, max_length=120)
    notes: Optional[str] = Field(None, max_length=2000)


class AlertActionIn(Body):
    action: Literal["acknowledge", "assign", "investigate", "resolve", "note"]
    note: str = Field("", max_length=2000)
    assignee: str = Field("", max_length=80)


class ScenarioIn(Body):
    unit_id: int
    scenario: str = Field(max_length=40)


class FolderIn(Body):
    folder: str = Field(min_length=1, max_length=500)


class SamplesIn(Body):
    names: list[str] = Field(min_length=1, max_length=50)


class AnnotationIn(Body):
    image_ref: Optional[str] = Field(None, max_length=80)
    sample_id: Optional[str] = Field(None, max_length=60)
    marker: Optional[str] = Field(None, max_length=10)
    severity_label: Optional[str] = Field(None, max_length=20)
    animal_donor_id: Optional[str] = Field(None, max_length=60)
    specimen_id: Optional[str] = Field(None, max_length=60)
    field_of_view_id: Optional[str] = Field(None, max_length=60)
    annotator: Optional[str] = Field(None, max_length=60)
    notes: Optional[str] = Field(None, max_length=2000)
