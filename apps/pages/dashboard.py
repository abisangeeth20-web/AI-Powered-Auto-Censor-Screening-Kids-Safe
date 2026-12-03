import pandas as pd
import plotly.express as px
import streamlit as st

from apps.common import CAT_COLORS, CATEGORY_LABEL, CERT_COLORS, list_analyses, load_analysis
from src.storage import db

st.title("📊 Censor Board Dashboard")
df = list_analyses()
if df.empty:
    st.info("No analyses yet.")
    st.stop()

with st.sidebar:
    titles = st.multiselect("Filter movies", sorted(df.title.unique()), default=sorted(df.title.unique()))
    latest_only = st.toggle("Latest version only", value=False)
d = df[df.title.isin(titles)]
if latest_only:
    d = d.sort_values("version").groupby("title").tail(1)
if d.empty:
    st.warning("Nothing selected.")
    st.stop()

segs = []
for mid in d.movie_id:
    s = load_analysis(mid)
    for g in s["segments"]:
        segs.append({"movie": s["movie"]["title"] + f" v{s['movie'].get('version', 1)}", "category": g["category"],
                     "source": g["source"], "status": g["status"], "severity": g.get("severity_score", 0),
                     "duration": g["end"] - g["start"], "detector": g.get("detector"),
                     "verified_by": (g.get("verifier") or {}).get("by", "")})
sg = pd.DataFrame(segs)

k = st.columns(5)
k[0].metric("Movies screened", len(d))
k[1].metric("Runtime screened", f"{d.duration.sum() / 60:.1f} min")
k[2].metric("Flagged segments", int(d.segments.sum()))
fp = d.dismissed.sum() / max(d.segments.sum(), 1)
k[3].metric("Dismissed as false positive", f"{fp:.0%}")
k[4].metric("Avg processing / hour of movie", f"{d.sec_per_hour.mean() / 60:.0f} min")

c1, c2 = st.columns(2)
with c1:
    cc = d.recommended.value_counts().reset_index()
    cc.columns = ["certificate", "movies"]
    st.plotly_chart(px.pie(cc, names="certificate", values="movies", color="certificate", hole=.45,
                           color_discrete_map=CERT_COLORS, title="AI certificate recommendations"), width="stretch")
with c2:
    if not sg.empty:
        cat = sg[sg.status != "dismissed"].groupby("category").size().reset_index(name="segments")
        cat["label"] = cat.category.map(CATEGORY_LABEL)
        st.plotly_chart(px.bar(cat.sort_values("segments"), x="segments", y="label", orientation="h", color="category",
                               color_discrete_map=CAT_COLORS, title="Confirmed segments by category"),
                        width="stretch")

if not sg.empty:
    c3, c4 = st.columns(2)
    with c3:
        sev = sg[sg.status != "dismissed"].groupby(["movie", "category"]).severity.sum().reset_index()
        st.plotly_chart(px.bar(sev, x="movie", y="severity", color="category", color_discrete_map=CAT_COLORS,
                               title="Total severity per movie"), width="stretch")
    with c4:
        ver = sg.assign(outcome=sg.status.map(lambda x: "dismissed" if x == "dismissed" else "confirmed")) \
            .groupby(["source", "category", "outcome"]).size().reset_index(name="n")
        st.plotly_chart(px.bar(ver, x="category", y="n", color="outcome", barmode="stack", facet_col="source",
                               color_discrete_map={"confirmed": "#d62728", "dismissed": "#999"},
                               title="Context Verifier outcome by category"), width="stretch")

st.subheader("Screened movies")
st.dataframe(d[["title", "version", "duration", "recommended", "final", "segments", "confirmed", "dismissed",
                "severity_per_10min", "processing_sec", "sec_per_hour", "movie_id"]],
             hide_index=True, width="stretch")

st.subheader("Audit log (every model / agent / human decision)")
st.caption(f"Stored in {db.backend_name()}")
mid = st.selectbox("Movie", ["all"] + d.movie_id.tolist(),
                   format_func=lambda x: x if x == "all" else d.set_index("movie_id").title[x] + f" ({x[:8]})")
logs = db.get_decisions(None if mid == "all" else mid, limit=1000)
st.dataframe(pd.DataFrame([{"timestamp": l.timestamp, "movie": l.movie_id[:8], "actor": l.actor, "action": l.action,
                            "segment": l.segment_id, "score": l.score, "detail": (l.detail or "")[:160]} for l in logs]),
             hide_index=True, width="stretch", height=320)
