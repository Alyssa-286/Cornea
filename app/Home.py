"""CorneaScope entry point:  streamlit run app/Home.py"""

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st  # noqa: E402

from corneascope import ui  # noqa: E402
from corneascope.severity import active_severity_model  # noqa: E402

st.set_page_config(page_title="CorneaScope", page_icon=":material/biotech:", layout="wide")

pages = {
    "": [
        st.Page("app_pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("app_pages/live_prediction.py", title="Live prediction", icon=":material/science:"),
        st.Page("app_pages/model_lab.py", title="Model laboratory", icon=":material/leaderboard:"),
        st.Page("app_pages/dataset_explorer.py", title="Dataset explorer", icon=":material/photo_library:"),
    ],
    "Severity workflow": [
        st.Page("app_pages/severity_annotation.py", title="Severity annotation", icon=":material/edit_note:"),
        st.Page("app_pages/training_readiness.py", title="Training readiness", icon=":material/checklist:"),
    ],
    "Documentation": [
        st.Page("app_pages/reports_exports.py", title="Reports & exports", icon=":material/folder_zip:"),
        st.Page("app_pages/about.py", title="About & limitations", icon=":material/menu_book:"),
    ],
}
page = st.navigation(pages, position="sidebar", expanded=True)

with st.sidebar:
    st.caption("Model scope")
    st.badge("3-group pilot: h7 · hm7 · m7", icon=":material/check_circle:", color="blue")
    if active_severity_model(ui.settings()):
        st.badge("Severity model: validated", icon=":material/check_circle:", color="green")
    else:
        st.badge("Severity model: not available", icon=":material/block:", color="gray")
    st.caption("All processing is local. Uploaded images are not sent to any external service.")

st.title("CorneaScope", anchor=False)
st.markdown("**Intelligent analysis of corneal endothelial fluorescence microscopy**")
st.caption("PAMR & ZO-1 research dashboard · current trained model: PAMR experimental source groups h7 / hm7 / m7 "
           "(frozen DINOv2-small + linear SVM) · four-class severity grading awaits expert labels")

page.run()
