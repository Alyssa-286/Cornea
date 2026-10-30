"""CorneaScope MVP backend (FastAPI + SQLite).

Cold-storage monitoring, cornea inventory, rule-based alerts, the real exported h7/hm7/m7
source-group model, the saved benchmark artifacts and an expert severity-annotation workspace.

RESEARCH MVP — NOT VALIDATED FOR CLINICAL OR OPERATIONAL RELIANCE.
"""

__version__ = "0.1.0"

MVP_NOTICE = "RESEARCH MVP — NOT VALIDATED FOR CLINICAL OR OPERATIONAL RELIANCE"
DEMO_NOTICE = "DEMO DATA — NOT LIVE SENSOR DATA"
LIMITS_NOT_CONFIGURED = "LIMITS NOT CONFIGURED"
GROUP_CLASSES = ("h7", "hm7", "m7")
SEVERITY_CLASSES = ("Control", "Mild", "Moderate", "Severe")
SOURCE_GROUP_NOTICE = (
    "Research source-group classification only — not a corneal damage-severity assessment "
    "or a clinical diagnosis."
)
SEVERITY_UNAVAILABLE = (
    "Severity prediction unavailable — no verified expert-labelled four-class dataset or trained "
    "severity model exists. The h7/hm7/m7 model is never used for Control/Mild/Moderate/Severe."
)
