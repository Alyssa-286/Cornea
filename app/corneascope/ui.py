"""Streamlit-specific helpers: cached loaders and shared notices. Business logic lives in sibling modules."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from . import NOT_SEVERITY_NOTICE
from .annotations import AnnotationStore
from .artifacts import load_audit, load_benchmark, read_csv
from .config import Settings, load_settings
from .images import archive_records, open_record, thumbnail, workspace_records
from .inference import BundleError, GroupPredictor, locate_bundle


@st.cache_resource
def settings() -> Settings:
    return load_settings()


@st.cache_data(ttl="10m", show_spinner=False)
def benchmark():
    return load_benchmark(settings())


@st.cache_data(ttl="10m", show_spinner=False)
def audit():
    return load_audit(settings())


@st.cache_data(ttl="10m", show_spinner=False)
def archive():
    return archive_records(settings())


@st.cache_data(ttl="10m", show_spinner=False)
def workspace():
    return workspace_records(settings())


@st.cache_data(ttl="10m", show_spinner=False)
def csv_rows(path: str):
    return read_csv(Path(path))


@st.cache_data(max_entries=400, show_spinner=False)
def record_thumbnail(_record, sample_id: str, size: int = 256):
    """Cached first-frame thumbnail; keyed by immutable sample_id."""
    return thumbnail(open_record(settings(), _record), size)


@st.cache_data(max_entries=40, show_spinner=False)
def record_image(_record, sample_id: str):
    return open_record(settings(), _record)


@st.cache_resource(show_spinner="Loading the exported DINOv2 + linear SVM model (local files only)…")
def group_predictor() -> GroupPredictor:
    """Loaded once per server process; never retrains."""
    return GroupPredictor(locate_bundle(settings()))


def try_group_predictor() -> tuple[GroupPredictor | None, str]:
    try:
        return group_predictor(), ""
    except BundleError as exc:
        return None, str(exc)
    except Exception as exc:  # unexpected loader failure: show it, do not crash the page
        return None, f"{type(exc).__name__}: {exc}"


def annotation_store() -> AnnotationStore:
    s = settings()
    return AnnotationStore(s.annotations_dir, protected=(s.severity_template, s.images_manifest, s.workspace_manifest))


def not_severity_notice() -> None:
    st.info(NOT_SEVERITY_NOTICE + " The model predicts which of three experimental source groups (h7, hm7, m7) an image "
            "most resembles. It does not output Control, Mild, Moderate or Severe.", icon=":material/info:")


def erratum_notice(compact: bool = False) -> None:
    s = settings()
    if not (s.campaign_dir / "ERRATUM_DUPLICATE_GROUPING.md").is_file():
        return
    body = ("Three audited duplicate pairs (one exact) were placed in different outer folds, so the cross-validated "
            "numbers below are likely somewhat optimistic. A corrected re-run is pending.")
    if compact:
        st.warning(body, icon=":material/warning:")
    else:
        st.warning(body + " See *Reports & exports → Erratum* for the affected images.", title="Known issue in the recorded results",
                   icon=":material/warning:")


def measured_badge() -> None:
    st.badge("Measured — from recorded artifacts", icon=":material/fact_check:", color="green")


def pct(x: float) -> str:
    return f"{x:.3f}"
