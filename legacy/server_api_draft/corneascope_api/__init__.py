"""CorneaScope API backend.

FastAPI service that reuses the validated research artifacts in this repository:
- the exported three-group inference bundle (via app/corneascope/inference.py)
- the audited manifests and campaign reports (via app/corneascope/artifacts.py)
- the expert annotation store and severity gating (via app/corneascope/annotations.py, severity.py)

It adds cold-storage monitoring, inventory, alerting, notifications, audit logging and a
SQLite persistence layer. It is a research MVP and is NOT validated for clinical or
operational reliance.
"""

__version__ = "0.1.0"

NOTICE = "RESEARCH MVP — NOT VALIDATED FOR CLINICAL OR OPERATIONAL RELIANCE"
DEMO_NOTICE = "DEMO DATA — NOT LIVE SENSOR DATA"
GROUP_CLASSES = ("h7", "hm7", "m7")
SEVERITY_CLASSES = ("Control", "Mild", "Moderate", "Severe")
NOT_SEVERITY_NOTICE = (
    "Research source-group classification only — not a corneal damage-severity "
    "assessment or a clinical diagnosis."
)
