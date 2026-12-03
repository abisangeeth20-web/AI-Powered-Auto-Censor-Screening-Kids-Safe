"""CineGuard player - cinema view with the live Kids-Safe filter."""
import html
import json

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from apps.catalog import catalog
from apps.common import playable_copy, timeline_figure
from apps.player_component import player_html
from apps.theme import badge, chips, fmt_dur, topbar
from src.utils import fmt_ts

items = catalog()
if not items:
    topbar()
    st.info("Nothing to play yet - screen a movie in the Censor Studio.")
    st.stop()

by_id = {i["id"]: i for i in items}
cur = st.session_state.get("current_movie")
if cur not in by_id:
    cur = items[0]["id"]

nav_l, nav_r = st.columns([1, 3])
with nav_l:
    if st.button("←  Back to browse"):
        st.switch_page("apps/pages/browse.py")
with nav_r:
    labels = {i["id"]: f"{i['title']}  ·  {i['rating']}" for i in items}
    mid = st.selectbox("Title", list(labels), index=list(labels).index(cur), format_func=labels.get,
                       label_visibility="collapsed")
    st.session_state["current_movie"] = mid
item = by_id[mid]
state = item["state"]
manifest = state["manifest"]
profile = st.session_state.get("profile", "kids")

left, right = st.columns([2.3, 1])
with left:
    url = playable_copy(state)
    if url is None:
        st.error("The video file for this title is not available on this server.")
    else:
        poster = f"/app/static/posters/{mid}.jpg" if item["poster"] else ""
        components.html(player_html(url, manifest, max_height=500, profile=profile, on=profile != "adults",
                                    poster_url=poster), height=650)
with right:
    st.markdown(f"""
<div class="cg-panel">
  <div class="cg-eyebrow">Now playing</div>
  <div style="font-size:1.9rem;font-weight:900;line-height:1.1;margin:6px 0 8px;color:#fff">{html.escape(item['title'])}</div>
  <div class="cg-meta">{badge(item['rating'], '.95rem')}<span>{item['year']}</span><span>·</span>
     <span>{fmt_dur(item['duration'])}</span></div>
  <div class="cg-card-sub" style="margin-top:4px">{html.escape(item['genre'])}</div>
  <div style="margin-top:10px">{chips(item['advisory'], safe_note=True)}</div>
  <div class="cg-syn" style="font-size:.92rem">{html.escape(item['synopsis'])}</div>
  <div class="cg-card-sub" style="margin-top:10px">{html.escape(item['credit'])}</div>
</div>""", unsafe_allow_html=True)
    s = manifest.get("summary", {})
    stat = "".join(f"<div class='cg-step done' style='padding:10px 6px'><div class='ic'>{ic}</div>"
                   f"<div style='font-size:1.5rem;font-weight:900;color:#fff'>{s.get(k, 0)}</div><div class='st'>{lbl}</div></div>"
                   for ic, k, lbl in (("🔇", "mute", "mutes"), ("🌫️", "blur", "blurs"), ("⏭️", "skip", "skips")))
    st.markdown(f"<div class='cg-steps' style='grid-template-columns:repeat(3,1fr)'>{stat}</div>", unsafe_allow_html=True)
    cert = state.get("certificate")
    if cert:
        st.success(f"✔ Certified **{cert['rating']}** · {cert['id']}")
    else:
        st.info(f"AI recommendation: **{state['recommendation']['certificate']}** (awaiting officer sign-off)")
    st.caption("Use the switch inside the player to turn Kids-Safe on/off and pick the Kids or Teens profile. "
               "Click the coloured bar to jump to a flagged moment.")

st.markdown("<div class='cg-row-title'>Screening timeline</div>", unsafe_allow_html=True)
st.plotly_chart(timeline_figure(state, height=300), width="stretch")

with st.expander("Kids-Safe manifest (what the player does, and when)"):
    if manifest["actions"]:
        st.dataframe(pd.DataFrame([{"start": fmt_ts(a["start"]), "end": fmt_ts(a["end"]), "action": a["action"],
                                    "categories": ", ".join(a["categories"]), "segments": ", ".join(a["segment_ids"])}
                                   for a in manifest["actions"]]), hide_index=True, width="stretch")
    else:
        st.success("Nothing to filter - safe for kids as is.")
    st.download_button("Download manifest.json", json.dumps(manifest, indent=2), file_name=f"manifest_{mid[:8]}.json")
