import json
import time
from pathlib import Path

import cv2
import streamlit as st

from apps.common import (CATEGORY_LABEL, cert_badge, list_analyses, load_analysis, pick_movie, playable_copy,
                         segments_df, timeline_figure)
from src.config import CATEGORIES, SAMPLES_DIR, STORAGE_DIR
from src.utils import fmt_ts, resolve_output_path

st.title("🧑‍⚖️ Review, cut list & certificate")
mid = pick_movie("review_movie")
if not mid:
    st.stop()
state = load_analysis(mid)
rec = state["recommendation"]
cert = state.get("certificate")

c1, c2 = st.columns([2, 3])
with c1:
    st.markdown(cert_badge(rec["certificate"], "AI recommendation"), unsafe_allow_html=True)
    if cert:
        st.markdown(cert_badge(cert["rating"], f"certified - {cert['id']}"), unsafe_allow_html=True)
    st.write("")
    for r in rec["reasons"]:
        st.write("•", r)
    st.caption(f"Total severity {rec['total_severity']} · {rec['severity_per_10min']} per 10 min · "
               f"runtime {fmt_ts(state['info']['duration'])} · version v{state['movie'].get('version', 1)}")
    if state.get("revalidation"):
        rv = state["revalidation"]
        st.success(f"Revalidated re-edit: only **{rv['changed_seconds']} s** ({rv['reanalysed_fraction']:.0%}) re-analysed · "
                   f"{len(rv['removed_segments'])} old segment(s) removed · {rv['carried_segments']} carried over · "
                   f"previous rating **{rv['previous_certificate']}**")
with c2:
    with st.container(border=True):
        st.markdown(state.get("report_md", ""))
        st.caption(f"Report written by: {state.get('written_by', '-')}")

st.plotly_chart(timeline_figure(state), width="stretch")

tab_seg, tab_frames, tab_tr, tab_cut, tab_cert, tab_reval = st.tabs(
    ["Segments (approve / override)", "Key frames", "Transcript", "Cut list", "Issue certificate", "Revalidate re-edit"])

with tab_seg:
    df = segments_df(state)
    if df.empty:
        st.info("No flagged segments.")
    else:
        st.caption("Change **status** (approved / dismissed), **category** or **action**, then apply - severity and "
                   "certificate are re-computed by the rules and every change is written to the audit log.")
        edited = st.data_editor(
            df[["segment_id", "time", "category", "source", "confidence", "severity", "action", "status",
                "word / evidence", "verifier", "verified_by"]],
            column_config={
                "status": st.column_config.SelectboxColumn(options=["flagged", "verified", "approved", "dismissed"]),
                "category": st.column_config.SelectboxColumn(options=CATEGORIES),
                "action": st.column_config.SelectboxColumn(options=["mute", "blur", "skip"]),
            },
            disabled=["segment_id", "time", "source", "confidence", "severity", "word / evidence", "verifier", "verified_by"],
            hide_index=True, width="stretch", key=f"ed_{mid}")
        officer = st.text_input("Censor officer name", "Censor Officer", key="officer_review")
        if st.button("Apply review & re-score", type="primary"):
            from src.certification.workflow import apply_review

            changes = {}
            orig = df.set_index("segment_id")
            for r in edited.itertuples():
                o = orig.loc[r.segment_id]
                d = {}
                if r.status != o.status:
                    d["status"] = r.status
                if r.category != o.category:
                    d["category"] = r.category
                if r.action != o.action:
                    d["action"] = r.action
                if d:
                    changes[r.segment_id] = d
            if changes:
                apply_review(mid, changes, officer)
                list_analyses.clear()
                st.success(f"{len(changes)} change(s) applied.")
                st.rerun()
            else:
                st.info("No changes.")

with tab_frames:
    vis = [s for s in state["segments"] if s["source"] == "vision" and s.get("keyframe")]
    if not vis:
        st.info("No visual flags.")
    cols = st.columns(4)
    for i, s in enumerate(sorted(vis, key=lambda x: -x.get("severity_score", 0))[:24]):
        p = resolve_output_path(s["keyframe"])
        if p is None or not p.exists():
            continue
        img = cv2.imread(str(p))
        if s["category"] == "nudity":          # never display flagged nudity un-blurred
            img = cv2.GaussianBlur(img, (51, 51), 30)
        with cols[i % 4]:
            st.image(img[:, :, ::-1], width="stretch")
            st.caption(f"**{CATEGORY_LABEL[s['category']]}** {fmt_ts(s['start'])}-{fmt_ts(s['end'])} · conf "
                       f"{s['confidence']:.2f} · {s['status']}\n\nCLIP: {s.get('clip_top_label') or '-'}")

with tab_tr:
    segs = state["audio"].get("segments", [])
    st.caption(f"Language: {state['audio'].get('language')} · {len(segs)} Whisper segments · "
               f"{len(state['audio'].get('words', []))} words")
    flagged = {(s["start"], s.get("segment_index")) for s in state["segments"] if s["source"] == "audio"}
    flag_idx = {s.get("segment_index"): s for s in state["segments"] if s["source"] == "audio"}
    for i, s in enumerate(segs):
        f = flag_idx.get(i)
        mark = "🔴" if f and f["status"] != "dismissed" else ("⚪" if f else "")
        st.markdown(f"`{fmt_ts(s['start'])}` {mark} {s['text']}")
    if state["audio"].get("words"):
        with st.expander("Word-level table (word, start_time, end_time, toxicity_label, confidence)"):
            st.dataframe(state["audio"]["words"], width="stretch", height=300)

with tab_cut:
    from src.certification.workflow import cut_list_text

    txt = cut_list_text(state)
    st.code(txt)
    st.download_button("Download cut list (.txt)", txt, file_name=f"cut_list_{mid[:8]}.txt")
    st.download_button("Download full analysis (.json)", json.dumps({k: state[k] for k in ("movie", "recommendation", "segments")},
                                                                    indent=2, default=str),
                       file_name=f"analysis_{mid[:8]}.json")

with tab_cert:
    options = ["U", "UA", "A"]
    default = options.index(rec["certificate"]) if rec["certificate"] in options else 2
    if rec["certificate"] == "Cuts required":
        st.warning("The AI recommends **cuts** - send the cut list to the producer and revalidate the re-edit. "
                   "An officer may still override and issue a rating.")
    rating = st.radio("Final rating (officer decision)", options, index=default, horizontal=True)
    officer = st.text_input("Issued by", "Censor Officer", key="officer_cert")
    if st.button("Issue digital certificate (PDF)", type="primary"):
        from src.certification.workflow import issue_certificate

        c = issue_certificate(mid, rating, officer)
        list_analyses.clear()
        st.success(f"Certificate {c['id']} issued and stored at {c['location']}")
        state = load_analysis(mid)
        cert = state.get("certificate")
    if cert and Path(cert["pdf"]).exists():
        st.download_button("⬇️ Download certificate PDF", Path(cert["pdf"]).read_bytes(), file_name=f"{cert['id']}.pdf",
                           mime="application/pdf")

with tab_reval:
    st.write("Upload the producer's re-edited version. Only the **changed** parts are re-analysed; unchanged flags "
             "are carried over with their new timestamps.")
    up = st.file_uploader("Re-edited movie", type=["mp4", "mov", "mkv", "avi"], key="reval_up")
    sample = st.selectbox("...or a sample re-edit", ["-"] + sorted(p.name for p in SAMPLES_DIR.glob("*reedit*.mp4")))
    path = None
    if up is not None:
        path = STORAGE_DIR / "uploads" / f"{int(time.time())}_{up.name}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(up.getbuffer())
    elif sample != "-":
        path = SAMPLES_DIR / sample
    if path is not None and st.button("Revalidate", type="primary"):
        from src.certification.workflow import revalidate

        with st.status("Revalidating changed segments...", expanded=True) as stt:
            ph = st.empty()
            new_state = revalidate(mid, path, use_llm=state.get("use_llm", True), lite=state.get("lite", False),
                                   progress=lambda s, t: ph.write(f"{s} {'' if t is None else f'@ {t:.0f}s'}"))
            stt.update(label="Revalidation complete", state="complete")
        playable_copy(new_state)
        list_analyses.clear()
        st.session_state["current_movie"] = new_state["movie"]["id"]
        st.rerun()
