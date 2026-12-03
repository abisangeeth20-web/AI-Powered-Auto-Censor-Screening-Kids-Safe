import streamlit as st

from apps.common import backend_status, cert_badge, is_cloud, list_analyses
from src.config import ROOT

st.title("🎬 AI-Powered Auto Censor Screening & Kids-Safe Streaming")
st.caption("Deep-learning screening of 100 % of the movie + LLM review of flagged parts only - "
           "rule-based, explainable severity scoring - U / UA / A certificate - Kids-Safe playback")

b = backend_status()
c1, c2, c3 = st.columns(3)
c1.metric("Object storage", b["storage"])
c2.metric("Metadata DB", b["database"])
c3.metric("LLM agents", b["llm"])
if is_cloud():
    st.info("Running on Streamlit Community Cloud: analyses of the sample movies were pre-computed with the full "
            "pipeline; new uploads run in **lite mode** (Whisper tiny, no CLIP/NudeNet) to fit the cloud memory limit.")

df = list_analyses()
if not df.empty:
    st.subheader("Recently screened")
    for r in df.head(6).itertuples():
        st.markdown(f"{cert_badge(r.recommended)} &nbsp; **{r.title}** v{r.version} - {r.confirmed} confirmed / "
                    f"{r.dismissed} dismissed segments - {r.duration:.0f} s", unsafe_allow_html=True)

st.subheader("How it works")
arch = ROOT / "reports" / "figures" / "architecture.png"
if arch.exists():
    st.image(str(arch), width="stretch")
st.markdown("""
| Step | Agent / module | Models |
|---|---|---|
| 1. Ingest | Censor Studio → S3 `raw/` + RDS `movies` | - |
| 2. Preprocess | FFmpeg (mono 16 kHz WAV), OpenCV 1 fps frames, PySceneDetect scenes | - |
| 3. Audio Agent | Whisper (faster-whisper) word timestamps → word list + toxicity classifier | faster-whisper, XLM-R / TF-IDF, custom EN/TA/HI lexicon |
| 4. Vision Agent | violence, weapons, smoking, nudity, gore | MobileNetV3+BiLSTM (RLVS), YOLO11n, YOLO26s, Marqo NSFW ViT, NudeNet, CLIP |
| 5. Scoring Agent | `weight × confidence × duration × frequency` → U / UA / A / Cuts | rules only |
| 6. Orchestrator | LangChain runnables + tools, shared state, audit log | - |
| 6b. Context Verifier | re-checks **only flagged** segments | Groq LLM + vision LLM (rules fallback) |
| 6c. Certification Agent | verdict reasoning, cut list, report | Groq LLM (template fallback) |
| 7. Revalidation | only changed parts of a re-edit are re-analysed → digital certificate PDF | perceptual hash + loudness alignment |
| 8. Kids-Safe Player | JSON manifest → live mute / blur / skip, no re-encoding | HTML5 + JS |
""")
st.page_link("apps/pages/studio.py", label="Start: upload or pick a movie →", icon="🎬")
