import json

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from apps.common import cert_badge, list_analyses, load_analysis, pick_movie, playable_copy
from apps.player_component import player_html
from src.utils import fmt_ts

st.title("📺 Kids-Safe Streaming Player")
st.caption("The player reads the flagged-segment JSON manifest and mutes words, blurs scenes or skips them live. "
           "The original movie file is streamed unchanged (no re-encoding).")

df = list_analyses()
mid = pick_movie("player_movie", df)
if not mid:
    st.stop()
state = load_analysis(mid)
manifest = state["manifest"]
url = playable_copy(state)
rating = (state.get("certificate") or {}).get("rating") or state["recommendation"]["certificate"]
st.markdown(cert_badge(rating, "rating"), unsafe_allow_html=True)

if url is None:
    st.error("Video file for this analysis is not available on this server.")
else:
    components.html(player_html(url, manifest), height=640)

c1, c2 = st.columns([3, 2])
with c1:
    st.subheader("Manifest actions")
    if manifest["actions"]:
        st.dataframe(pd.DataFrame([{"start": fmt_ts(a["start"]), "end": fmt_ts(a["end"]), "action": a["action"],
                                    "categories": ", ".join(a["categories"]), "segments": ", ".join(a["segment_ids"])}
                                   for a in manifest["actions"]]), hide_index=True, width="stretch")
    else:
        st.success("Nothing to filter - safe for kids as is.")
with c2:
    st.subheader("JSON manifest")
    st.json(manifest, expanded=False)
    st.download_button("Download manifest.json", json.dumps(manifest, indent=2), file_name=f"manifest_{mid[:8]}.json")
