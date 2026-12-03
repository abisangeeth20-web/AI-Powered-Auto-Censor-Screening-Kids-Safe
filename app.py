"""AI-Powered Auto Censor Screening & Kids-Safe Streaming Platform - Streamlit entry point.

Run locally:  streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="CineGuard · AI Censor & Kids-Safe Streaming", page_icon="🛡️", layout="wide")

from apps.theme import apply_theme  # noqa: E402

apply_theme()

pages = {
    "Watch": [
        st.Page("apps/pages/browse.py", title="Browse", icon="🍿", default=True),
        st.Page("apps/pages/player.py", title="Kids-Safe Player", icon="📺"),
    ],
    "Censor Board": [
        st.Page("apps/pages/home.py", title="How it works", icon="🛡️"),
        st.Page("apps/pages/studio.py", title="Censor Studio (upload & analyse)", icon="🎬"),
        st.Page("apps/pages/review.py", title="Review, Cuts & Certificate", icon="🧑‍⚖️"),
        st.Page("apps/pages/certificates.py", title="Certificates & Verify", icon="📜"),
    ],
    "Analytics": [
        st.Page("apps/pages/dashboard.py", title="Dashboard", icon="📊"),
        st.Page("apps/pages/insights.py", title="Insights", icon="💡"),
        st.Page("apps/pages/models.py", title="Model Performance", icon="📈"),
    ],
}
st.navigation(pages).run()
