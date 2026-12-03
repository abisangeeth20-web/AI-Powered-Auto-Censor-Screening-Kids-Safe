"""CineGuard OTT look: global CSS + small HTML building blocks shared by all pages."""
from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path

import streamlit as st

BRAND = "CineGuard"
TAGLINE = "AI-screened streaming · every title rated, every family safe"
RATING_STYLE = {"U": ("#16a34a", "U"), "UA": ("#f59e0b", "UA"), "A": ("#dc2626", "A"),
                "Cuts required": ("#6b7280", "CUTS")}
ADVISORY = {"strong_abuse": "Strong language", "mild_abuse": "Mild language", "violence": "Violence",
            "weapon": "Weapons", "smoking_drugs": "Smoking", "gore": "Blood / gore", "nudity": "Nudity"}

CSS = """
<style>
:root { --cg-bg:#07070d; --cg-panel:#12121c; --cg-panel2:#1a1a28; --cg-text:#ececf4; --cg-muted:#9a9ab0;
        --cg-accent:#7c5cff; --cg-gold:#f5b83d; }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #1d1537 0%, transparent 60%),
                     radial-gradient(900px 500px at 110% 0%, #101a33 0%, transparent 55%), var(--cg-bg); }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #0c0c15; border-right: 1px solid #1f1f2e; }
.block-container { padding-top: 3.6rem; max-width: 1400px; }
h1, h2, h3 { letter-spacing: -0.01em; }
div[data-testid="stMetric"] { background: var(--cg-panel); border: 1px solid #23233a; border-radius: 14px;
                              padding: 14px 16px; }
div[data-testid="stExpander"] { background: var(--cg-panel); border-radius: 12px; border: 1px solid #23233a; }
.stButton > button { border-radius: 999px; font-weight: 600; border: 1px solid #2c2c44; }
.stButton > button[kind="primary"] { background: linear-gradient(90deg, #7c5cff, #a855f7); border: 0; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
.cg-topbar { display:flex; align-items:center; gap:14px; margin-bottom: 6px; }
.cg-logo { font-size: 1.9rem; font-weight: 900; letter-spacing: -0.03em;
           background: linear-gradient(90deg, #f5b83d, #ff7ab6 45%, #7c5cff); -webkit-background-clip: text;
           -webkit-text-fill-color: transparent; }
.cg-tag { color: var(--cg-muted); font-size: .9rem; }
.cg-hero { position: relative; border-radius: 22px; overflow: hidden; min-height: 360px; margin: 8px 0 22px;
           background-size: cover; background-position: center; border: 1px solid #22223a;
           box-shadow: 0 30px 80px rgba(0,0,0,.55); }
.cg-hero::after { content:""; position:absolute; inset:0;
           background: linear-gradient(90deg, rgba(7,7,13,.97) 0%, rgba(7,7,13,.85) 38%, rgba(7,7,13,.15) 75%),
                       linear-gradient(0deg, rgba(7,7,13,.9) 0%, transparent 45%); }
.cg-hero-inner { position: relative; z-index: 2; padding: 46px 48px; max-width: 640px; }
.cg-eyebrow { color: var(--cg-gold); font-weight: 800; letter-spacing: .18em; font-size: .72rem; text-transform: uppercase; }
.cg-hero-title { font-size: 3.1rem; font-weight: 900; line-height: 1.02; margin: 8px 0 10px; color: #fff; }
.cg-meta { color: #c9c9da; font-size: .95rem; display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
.cg-syn { color: #c4c4d4; margin-top: 12px; font-size: 1rem; line-height: 1.5; }
.cg-badge { display:inline-block; min-width: 34px; text-align:center; padding: 2px 9px; border-radius: 6px;
            font-weight: 900; font-size: .8rem; color: #fff; letter-spacing: .03em; }
.cg-chip { display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: .75rem; margin: 3px 4px 0 0;
           background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.12); color: #ddd; }
.cg-chip.safe { background: rgba(22,163,74,.15); border-color: rgba(22,163,74,.5); color: #86efac; }
.cg-row-title { font-size: 1.25rem; font-weight: 800; margin: 18px 0 2px; color: #fff; }
.cg-row-sub { color: var(--cg-muted); font-size: .85rem; margin-bottom: 8px; }
.cg-card { position: relative; border-radius: 14px; overflow: hidden; background: var(--cg-panel);
           border: 1px solid #23233a; transition: transform .18s ease, box-shadow .18s ease; }
.cg-card:hover { transform: translateY(-4px) scale(1.02); box-shadow: 0 18px 40px rgba(124,92,255,.25); }
.cg-card img { width: 100%; aspect-ratio: 16/9; object-fit: cover; display:block; }
.cg-card .cg-card-badge { position:absolute; top:10px; left:10px; }
.cg-card .cg-card-time { position:absolute; top:10px; right:10px; background: rgba(0,0,0,.65); color:#fff;
           font-size:.72rem; padding:2px 8px; border-radius: 6px; }
.cg-card-body { padding: 10px 12px 12px; }
.cg-card-title { font-weight: 800; color: #fff; font-size: .98rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.cg-card-sub { color: var(--cg-muted); font-size: .78rem; margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.cg-steps { display:grid; grid-template-columns: repeat(7, 1fr); gap: 10px; margin: 12px 0 6px; }
.cg-step { background: var(--cg-panel); border: 1px solid #26263c; border-radius: 14px; padding: 12px 10px; text-align:center; }
.cg-step .ic { font-size: 1.5rem; }
.cg-step .nm { font-weight: 700; font-size: .8rem; margin-top: 4px; color: #e5e5f0; }
.cg-step .st { font-size: .7rem; color: var(--cg-muted); margin-top: 2px; }
.cg-step.run { border-color: var(--cg-accent); box-shadow: 0 0 0 2px rgba(124,92,255,.35), 0 0 30px rgba(124,92,255,.35);
               animation: cgpulse 1.2s ease-in-out infinite; }
.cg-step.done { border-color: rgba(22,163,74,.6); }
.cg-step.done .st { color: #86efac; }
@keyframes cgpulse { 50% { box-shadow: 0 0 0 4px rgba(124,92,255,.15), 0 0 40px rgba(124,92,255,.5);} }
.cg-panel { background: var(--cg-panel); border: 1px solid #23233a; border-radius: 16px; padding: 18px 20px; }
</style>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def topbar(subtitle: str | None = None):
    st.markdown(f"<div class='cg-topbar'><span class='cg-logo'>🛡️ {BRAND}</span>"
                f"<span class='cg-tag'>{html.escape(subtitle or TAGLINE)}</span></div>", unsafe_allow_html=True)


def badge(rating: str | None, size: str = ".8rem") -> str:
    if not rating:
        return ""
    color, label = RATING_STYLE.get(rating, ("#444", rating))
    return f"<span class='cg-badge' style='background:{color};font-size:{size}'>{label}</span>"


def chips(categories: list[str], safe_note: bool = False) -> str:
    out = "".join(f"<span class='cg-chip'>{ADVISORY.get(c, c)}</span>" for c in categories)
    if safe_note and categories:
        out += "<span class='cg-chip safe'>Kids-Safe ready</span>"
    if not categories:
        out = "<span class='cg-chip safe'>No objectionable content</span>"
    return out


@lru_cache(maxsize=64)
def img_b64(path: str) -> str:
    p = Path(path)
    return base64.b64encode(p.read_bytes()).decode() if p.exists() else ""


def fmt_dur(sec: float) -> str:
    sec = int(round(sec))
    if sec >= 3600:
        return f"{sec // 3600}h {(sec % 3600) // 60}m"
    if sec >= 60:
        return f"{sec // 60}m {sec % 60:02d}s"
    return f"{sec}s"
