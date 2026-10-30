"""CorneaScope: local research dashboard over the validated cornea pipeline artifacts.

Modules here contain no Streamlit code (except ``ui``) so they can be unit-tested directly.
"""

TASK_GROUP = "experimental source group (h7 / hm7 / m7)"
GROUP_CLASSES = ("h7", "hm7", "m7")
SEVERITY_CLASSES = ("Control", "Mild", "Moderate", "Severe")
NOT_SEVERITY_NOTICE = "Experimental source-group prediction — not a damage-severity diagnosis."
