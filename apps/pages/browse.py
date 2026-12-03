"""CineGuard home - OTT-style browse page. Every title on the shelf has been screened by the AI censor board."""
import html

import streamlit as st

from apps.catalog import catalog
from apps.theme import badge, chips, fmt_dur, img_b64, topbar

PROFILES = {"👧 Kids": "kids", "🧑 Teens": "teens", "🧔 Adults": "adults"}

top_l, top_r = st.columns([3, 2])
with top_l:
    topbar()
with top_r:
    choice = st.segmented_control("Who's watching?", list(PROFILES), default=st.session_state.get("profile_label", "🧔 Adults"),
                                  key="profile_seg", label_visibility="collapsed")
    if choice:
        st.session_state["profile_label"] = choice
profile = PROFILES[st.session_state.get("profile_label", "🧔 Adults")]
st.session_state["profile"] = profile

items = catalog()
if not items:
    st.info("The shelf is empty - screen a movie in the Censor Studio first.")
    st.page_link("apps/pages/studio.py", label="Open Censor Studio", icon="🎬")
    st.stop()

allowed = {"kids": {"U", "UA"}, "teens": {"U", "UA"}, "adults": {"U", "UA", "A", "Cuts required"}}[profile]
visible = [i for i in items if i["rating"] in allowed]


def open_player(mid: str):
    st.session_state["current_movie"] = mid
    st.switch_page("apps/pages/player.py")


def open_report(mid: str):
    st.session_state["current_movie"] = mid
    st.switch_page("apps/pages/review.py")


# ------------------------------------------------------------------ hero
featured_order = ["Big Buck Bunny"] if profile == "kids" else ["Sintel", "Tears of Steel", "Big Buck Bunny"]
hero = next((i for t in featured_order for i in visible if i["title"] == t), visible[0] if visible else items[0])
bg = f"background-image:url('data:image/jpeg;base64,{img_b64(str(hero['poster']))}')" if hero["poster"] else ""
safe_txt = {"kids": "Kids-Safe ON · everything flagged is muted, blurred or skipped",
            "teens": "Teens profile · only strong content is filtered",
            "adults": "Original cut · Kids-Safe available on every title"}[profile]
st.markdown(f"""
<div class="cg-hero" style="{bg}">
  <div class="cg-hero-inner">
    <div class="cg-eyebrow">★ Featured · AI-screened</div>
    <div class="cg-hero-title">{html.escape(hero['title'])}</div>
    <div class="cg-meta">{badge(hero['rating'], '.95rem')}<span>{hero['year']}</span><span>·</span>
      <span>{fmt_dur(hero['duration'])}</span><span>·</span><span>{html.escape(hero['genre'])}</span></div>
    <div style="margin-top:10px">{chips(hero['advisory'], safe_note=True)}</div>
    <div class="cg-syn">{html.escape(hero['synopsis'])}</div>
    <div class="cg-tag" style="margin-top:10px">🛡️ {safe_txt}</div>
  </div>
</div>""", unsafe_allow_html=True)
b1, b2, _ = st.columns([1, 1.3, 5])
if b1.button("▶  Play", type="primary", key="hero_play", width="stretch"):
    open_player(hero["id"])
if b2.button("🧾  Screening report", key="hero_report", width="stretch"):
    open_report(hero["id"])


# ------------------------------------------------------------------ rows
def card(item: dict, key: str):
    img = (f"<img src='data:image/jpeg;base64,{img_b64(str(item['poster']))}'/>" if item["poster"]
           else "<div style='aspect-ratio:16/9;background:#1a1a28'></div>")
    certified = " · ✔ certified" if item["certified"] else ""
    st.markdown(f"""
<div class="cg-card">{img}
  <span class="cg-card-badge">{badge(item['rating'])}</span>
  <span class="cg-card-time">{fmt_dur(item['duration'])}</span>
  <div class="cg-card-body">
    <div class="cg-card-title">{html.escape(item['title'])}</div>
    <div class="cg-card-sub">{html.escape(item['genre'])}{certified}</div>
    <div class="cg-card-sub">{', '.join(c.replace('_', ' ') for c in item['advisory'][:3]) or 'clean'}</div>
  </div>
</div>""", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    if c1.button("▶ Play", key=f"p_{key}", width="stretch"):
        open_player(item["id"])
    if c2.button("Report", key=f"r_{key}", width="stretch"):
        open_report(item["id"])


def row(title: str, subtitle: str, rows: list[dict], key: str, per_row: int = 4):
    if not rows:
        return
    st.markdown(f"<div class='cg-row-title'>{title}</div><div class='cg-row-sub'>{subtitle}</div>", unsafe_allow_html=True)
    for start in range(0, len(rows), per_row):
        cols = st.columns(per_row)
        for col, item in zip(cols, rows[start:start + per_row]):
            with col:
                card(item, f"{key}_{item['id']}")


row("🟢 Safe for kids", "Rated U by the AI censor board - nothing to filter",
    [i for i in visible if i["rating"] == "U"], "u")
row("🟠 Family viewing · UA", "Parental guidance - Kids-Safe mode mutes & blurs the flagged moments live",
    [i for i in visible if i["rating"] == "UA"], "ua")
if profile == "adults":
    row("🔴 Adults only · A", "Strong language / violence - hidden from Kids and Teens profiles",
        [i for i in visible if i["rating"] == "A"], "a")
    row("⏳ Under review", "AI recommends cuts - waiting for the producer's re-edit and revalidation",
        [i for i in visible if i["rating"] == "Cuts required"], "cuts")
else:
    hidden = len(items) - len(visible)
    if hidden:
        st.caption(f"🔒 {hidden} title(s) rated A / under review are hidden in this profile.")

st.markdown("<div class='cg-row-title'>🛡️ How CineGuard screens every title</div>", unsafe_allow_html=True)
st.markdown("""<div class="cg-panel">Whisper listens to <b>every word</b> (English · Tamil · Hindi · Tanglish · Hinglish),
deep-learning models watch <b>every second</b> (violence, weapons, smoking, nudity, gore), an LLM re-checks only the
flagged moments, and explainable rules assign <b>U / UA / A</b>. Kids-Safe mode then mutes, blurs or skips those
moments live - the original film is never re-edited.</div>""", unsafe_allow_html=True)
