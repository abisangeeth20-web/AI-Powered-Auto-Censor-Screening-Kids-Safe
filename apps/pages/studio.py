import time
from pathlib import Path

import streamlit as st

from apps.catalog import advisory, poster_path
from apps.common import is_cloud, list_analyses, playable_copy
from apps.theme import badge, chips, topbar
from src.config import GROQ_API_KEY, SAMPLES_DIR, STORAGE_DIR

topbar("Censor Studio · upload a film and watch the AI censor board screen it")
st.title("🎬 Censor Studio")

STEPS = [("preprocess", "🎞️", "Preprocess", "FFmpeg · scenes"), ("audio_agent", "🎧", "Audio Agent", "Whisper + toxicity"),
         ("vision_agent", "👁️", "Vision Agent", "DL frame models"), ("collect_flags", "🚩", "Collect flags", "shared state"),
         ("context_verifier", "🧠", "Context Verifier", "Groq LLM / VLM"), ("scoring", "⚖️", "Scoring Agent", "explainable rules"),
         ("certification_agent", "📜", "Certification", "LLM report")]


def stepper_html(status: dict, notes: dict) -> str:
    cells = []
    for key, ic, name, sub in STEPS:
        st_ = status.get(key, "wait")
        label = {"wait": sub, "run": notes.get(key, "running..."), "done": "✓ done"}[st_]
        cells.append(f"<div class='cg-step {st_}'><div class='ic'>{ic}</div><div class='nm'>{name}</div>"
                     f"<div class='st'>{label}</div></div>")
    return "<div class='cg-steps'>" + "".join(cells) + "</div>"
cloud = is_cloud()
MAX_MB = 60 if cloud else 2000

with st.sidebar:
    st.header("Screening options")
    language = st.selectbox("Dialogue language", ["auto-detect", "en", "ta", "hi"], help="Whisper language hint")
    whisper = st.selectbox("Whisper model", ["tiny", "base", "small"], index=0 if cloud else 1,
                           help="bigger = better WER, slower on CPU")
    lite = st.toggle("Lite mode (skip CLIP + NudeNet)", value=cloud)
    use_llm = st.toggle("LLM Context Verifier + report (Groq)", value=bool(GROQ_API_KEY), disabled=not GROQ_API_KEY)
    if not GROQ_API_KEY:
        st.caption("No GROQ_API_KEY - verifier & report use transparent rules.")

c1, c2 = st.columns([3, 2])
with c1:
    title = st.text_input("Movie title", "")
    up = st.file_uploader(f"Upload movie (mp4 / mov / mkv / avi, max {MAX_MB} MB)", type=["mp4", "mov", "mkv", "avi", "webm"])
with c2:
    samples = sorted(p.name for p in SAMPLES_DIR.glob("*.mp4"))
    sample = st.selectbox("...or pick a sample clip", ["-"] + samples)
    st.caption("Samples: Blender open movies (CC BY) and synthetic test reels with ground truth "
               "(TTS dialogue + RLVS test-split fight footage).")

st.markdown("<div class='cg-row-title'>The AI censor board</div><div class='cg-row-sub'>Seven LangChain agents "
            "screen every word and every frame - watch them light up while your film is processed</div>",
            unsafe_allow_html=True)
idle = st.empty()
idle.markdown(stepper_html({}, {}), unsafe_allow_html=True)

src_path = None
if up is not None:
    if up.size > MAX_MB * 1024 * 1024:
        st.error(f"File is larger than {MAX_MB} MB.")
    else:
        dst = STORAGE_DIR / "uploads" / f"{int(time.time())}_{up.name}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(up.getbuffer())
        src_path = dst
elif sample != "-":
    src_path = SAMPLES_DIR / sample

if src_path is not None:
    if src_path.suffix.lower() == ".mp4":
        st.video(str(src_path))
    if st.button("🚀 Run AI screening", type="primary"):
        from src.agents.orchestrator import analyse_movie

        order = [k for k, *_ in STEPS]
        status_map, notes = {}, {}
        idle.empty()
        ph = st.empty()
        ph.markdown(stepper_html(status_map, notes), unsafe_allow_html=True)

        def progress(step, t):
            if step not in order:
                return
            idx = order.index(step)
            for k in order[:idx]:
                if not (step == "vision_agent" and k == "audio_agent" and status_map.get(k) == "run"):
                    status_map[k] = "done"
            status_map[step] = "run"
            if t is not None:
                notes[step] = f"{t:.0f}s of film screened"
            ph.markdown(stepper_html(status_map, notes), unsafe_allow_html=True)

        t0 = time.time()
        with st.spinner("The AI censor board is screening every word and every frame..."):
            state = analyse_movie(src_path, title or Path(src_path).stem, None if language == "auto-detect" else language,
                                  lite=lite, use_llm=use_llm, whisper_size=whisper, progress=progress)
        ph.markdown(stepper_html({k: "done" for k in order}, notes), unsafe_allow_html=True)
        st.success(f"Screening finished in {time.time() - t0:.0f}s")
        list_analyses.clear()
        playable_copy(state)
        st.session_state["current_movie"] = state["movie"]["id"]
        rec = state["recommendation"]
        poster_path(state)
        st.markdown(f"""<div class="cg-panel"><div class="cg-eyebrow">AI recommendation</div>
<div style="display:flex;gap:14px;align-items:center;margin:8px 0">{badge(rec['certificate'], '1.6rem')}
<span style="font-size:1.4rem;font-weight:800;color:#fff">{title or Path(src_path).stem}</span></div>
<div>{chips(advisory(state), safe_note=True)}</div>
<div class="cg-syn" style="font-size:.95rem">{'; '.join(rec['reasons'])}</div></div>""", unsafe_allow_html=True)
        st.write("")
        k = st.columns(4)
        k[0].metric("Flagged segments", len(state["segments"]))
        k[1].metric("Dismissed by verifier", sum(s["status"] == "dismissed" for s in state["segments"]))
        k[2].metric("Severity / 10 min", rec["severity_per_10min"])
        k[3].metric("Processing (s per hour of movie)", state["processing_sec_per_hour"])
        st.page_link("apps/pages/review.py", label="Review segments, cut list & certificate →", icon="🧑‍⚖️")
        st.page_link("apps/pages/player.py", label="Watch in the Kids-Safe player →", icon="📺")
