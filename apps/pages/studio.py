import time
from pathlib import Path

import streamlit as st

from apps.common import cert_badge, is_cloud, list_analyses, playable_copy
from src.config import GROQ_API_KEY, SAMPLES_DIR, STORAGE_DIR

st.title("🎬 Censor Studio - upload & screen a movie")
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

        steps = {"preprocess": "Preprocessing - FFmpeg audio, scenes", "audio_agent": "Audio Agent - Whisper + toxicity",
                 "vision_agent": "Vision Agent - frames through DL models", "collect_flags": "Collecting flags",
                 "context_verifier": "Context Verifier - LLM re-checks flagged parts",
                 "scoring": "Scoring Agent - rule-based severity", "certification_agent": "Certification Agent - report"}
        with st.status("Screening...", expanded=True) as status:
            ph = st.empty()

            def progress(step, t):
                ph.write(f"**{steps.get(step, step)}**" + (f" - {t:.0f}s processed" if t else ""))

            t0 = time.time()
            state = analyse_movie(src_path, title or Path(src_path).stem, None if language == "auto-detect" else language,
                                  lite=lite, use_llm=use_llm, whisper_size=whisper, progress=progress)
            status.update(label=f"Done in {time.time() - t0:.0f}s", state="complete")
        list_analyses.clear()
        playable_copy(state)
        st.session_state["current_movie"] = state["movie"]["id"]
        rec = state["recommendation"]
        st.markdown(cert_badge(rec["certificate"], "AI recommendation"), unsafe_allow_html=True)
        st.write("; ".join(rec["reasons"]))
        k = st.columns(4)
        k[0].metric("Flagged segments", len(state["segments"]))
        k[1].metric("Dismissed by verifier", sum(s["status"] == "dismissed" for s in state["segments"]))
        k[2].metric("Severity / 10 min", rec["severity_per_10min"])
        k[3].metric("Processing (s per hour of movie)", state["processing_sec_per_hour"])
        st.page_link("apps/pages/review.py", label="Review segments, cut list & certificate →", icon="🧑‍⚖️")
        st.page_link("apps/pages/player.py", label="Watch in the Kids-Safe player →", icon="📺")
