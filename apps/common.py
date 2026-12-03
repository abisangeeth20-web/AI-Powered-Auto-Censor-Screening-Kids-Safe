"""Shared helpers for the Streamlit pages."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import GROQ_API_KEY, OUTPUTS_DIR, REPORTS_DIR, SAMPLES_DIR, STATIC_DIR
from src.utils import ffmpeg_exe, fmt_ts

CAT_COLORS = {
    "nudity": "#8e44ad", "gore": "#7b1d1d", "strong_abuse": "#d62728", "violence": "#ff7f0e",
    "weapon": "#8c564b", "smoking_drugs": "#2ca02c", "mild_abuse": "#e6b800",
}
CERT_COLORS = {"U": "#1b8a3a", "UA": "#d48a00", "A": "#c0262d", "Cuts required": "#555555"}
CATEGORY_LABEL = {
    "nudity": "Nudity", "gore": "Gore / blood", "strong_abuse": "Strong abuse", "violence": "Violence",
    "weapon": "Weapon", "smoking_drugs": "Smoking / drugs", "mild_abuse": "Mild words",
}


def is_cloud() -> bool:
    """Streamlit Community Cloud mounts the repo under /mount/src."""
    return Path("/mount/src").exists()


@st.cache_data(ttl=10)
def list_analyses() -> pd.DataFrame:
    rows = []
    for p in OUTPUTS_DIR.glob("*/analysis.json"):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        m, rec = s["movie"], s["recommendation"]
        rows.append({"movie_id": m["id"], "title": m["title"], "version": m.get("version", 1),
                     "duration": s["info"]["duration"], "recommended": rec["certificate"],
                     "final": (s.get("certificate") or {}).get("rating"),
                     "segments": len(s["segments"]),
                     "confirmed": sum(x["status"] != "dismissed" for x in s["segments"]),
                     "dismissed": sum(x["status"] == "dismissed" for x in s["segments"]),
                     "severity_per_10min": rec["severity_per_10min"],
                     "processing_sec": s.get("timings", {}).get("total"),
                     "sec_per_hour": s.get("processing_sec_per_hour"),
                     "file": m.get("file_name"), "modified": p.stat().st_mtime,
                     "parent_id": m.get("parent_id")})
    df = pd.DataFrame(rows)
    return df.sort_values("modified", ascending=False) if len(df) else df


def load_analysis(movie_id: str) -> dict:
    return json.loads((OUTPUTS_DIR / movie_id / "analysis.json").read_text(encoding="utf-8"))


def movie_label(row) -> str:
    return f"{row['title']} (v{row['version']}) - {row['recommended']} - {row['movie_id'][:8]}"


def pick_movie(key: str, df: pd.DataFrame | None = None) -> str | None:
    df = list_analyses() if df is None else df
    if df.empty:
        st.info("No analysed movies yet - run one in **Censor Studio**.")
        return None
    labels = {r.movie_id: movie_label(r._asdict()) for r in df.itertuples()}
    default = st.session_state.get("current_movie")
    ids = list(labels)
    idx = ids.index(default) if default in ids else 0
    mid = st.selectbox("Movie", ids, index=idx, format_func=labels.get, key=key)
    st.session_state["current_movie"] = mid
    return mid


def segments_df(state: dict) -> pd.DataFrame:
    rows = []
    for s in state["segments"]:
        rows.append({"segment_id": s["segment_id"], "category": s["category"], "source": s["source"],
                     "start": s["start"], "end": s["end"], "time": f"{fmt_ts(s['start'])} - {fmt_ts(s['end'])}",
                     "confidence": s["confidence"], "severity": s.get("severity_score"), "action": s["action"],
                     "status": s["status"], "detector": s.get("detector"),
                     "word / evidence": s.get("word") or s.get("clip_top_label") or "",
                     "verifier": (s.get("verifier") or {}).get("reason", ""),
                     "verified_by": (s.get("verifier") or {}).get("by", "")})
    return pd.DataFrame(rows)


def timeline_figure(state: dict, height: int = 320) -> go.Figure:
    fig = go.Figure()
    cats = list(CAT_COLORS)
    for s in state["segments"]:
        dismissed = s["status"] == "dismissed"
        fig.add_trace(go.Bar(
            x=[max(s["end"] - s["start"], 0.4)], y=[CATEGORY_LABEL[s["category"]]], base=[s["start"]], orientation="h",
            marker=dict(color=CAT_COLORS[s["category"]], opacity=0.25 if dismissed else 0.9,
                        line=dict(width=1, color="#444" if dismissed else CAT_COLORS[s["category"]])),
            hovertemplate=(f"<b>{s['segment_id']}</b> {s['category']}<br>{fmt_ts(s['start'])} - {fmt_ts(s['end'])}"
                           f"<br>severity {s.get('severity_score', 0):.2f} | {s['status']}<br>"
                           f"{(s.get('word') or s.get('clip_top_label') or '')[:60]}<extra></extra>"),
            showlegend=False))
    fig.update_layout(barmode="overlay", height=height, margin=dict(l=10, r=10, t=30, b=30),
                      xaxis=dict(title="time (s)", range=[0, state["info"]["duration"]]),
                      yaxis=dict(categoryorder="array", categoryarray=[CATEGORY_LABEL[c] for c in cats[::-1]]),
                      title="Flagged segments (faded = dismissed by verifier / officer)")
    return fig


def cert_badge(rating: str | None, label: str = "") -> str:
    if not rating:
        return ""
    c = CERT_COLORS.get(rating, "#333")
    return (f"<span style='background:{c};color:white;padding:4px 14px;border-radius:14px;font-weight:700;"
            f"font-size:1.1rem'>{rating}</span> <span style='color:#888'>{label}</span>")


def playable_copy(state: dict) -> str | None:
    """Make sure a browser-playable H.264 copy exists under static/ and return its URL path."""
    mid = state["movie"]["id"]
    target = STATIC_DIR / "videos" / f"{mid}.mp4"
    if not target.exists():
        src = Path(state.get("video_path", ""))
        if not src.exists():
            cand = SAMPLES_DIR / (state["movie"].get("file_name") or "")
            src = cand if cand.exists() else None
        if src is None:
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix.lower() == ".mp4":
            shutil.copy(src, target)
        else:
            subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset",
                            "veryfast", "-crf", "26", "-c:a", "aac", str(target)], check=True)
    return f"app/static/videos/{mid}.mp4"   # relative: works locally and under /~/+/ on Streamlit Cloud


def backend_status() -> dict:
    from src.storage import db
    from src.storage.s3 import get_storage

    return {"storage": "AWS S3" if get_storage().backend == "s3" else "Local folder (S3 fallback)",
            "database": db.backend_name(),
            "llm": "Groq (LangChain)" if GROQ_API_KEY else "Rules only (set GROQ_API_KEY)"}


@st.cache_data
def load_metric(name: str) -> dict | None:
    p = REPORTS_DIR / "metrics" / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
