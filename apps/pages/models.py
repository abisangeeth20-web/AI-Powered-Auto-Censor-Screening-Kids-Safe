import json

import pandas as pd
import streamlit as st

from src.config import FIGURES_DIR, REPORTS_DIR

st.title("📈 Model performance")
st.caption("All numbers are computed on held-out test data by the training / evaluation scripts "
           "(see reports/Model_Evaluation_Report.md).")


def csv(name):
    p = REPORTS_DIR / name
    return pd.read_csv(p) if p.exists() else None


def js(name):
    p = REPORTS_DIR / "metrics" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fig(name, caption=None):
    p = FIGURES_DIR / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")


t1, t2, t3, t4, t5, t6 = st.tabs(["Profanity / toxicity", "Violence", "Object detection", "Smoking & NSFW",
                                  "Speech-to-text (WER)", "System metrics"])

with t1:
    df = csv("toxicity_model_comparison.csv")
    if df is not None:
        st.subheader("Precision / Recall / F1 - test set (EN Jigsaw + HI HASOC + TA/Tanglish DravidianLangTech)")
        st.dataframe(df.round(3), hide_index=True, width="stretch")
        c1, c2, c3 = st.columns(3)
        with c1:
            fig("toxicity_comparison.png")
        with c2:
            fig("toxicity_roc.png")
        with c3:
            fig("toxicity_confusion.png")
        meta = REPORTS_DIR.parent / "models" / "toxicity" / "metadata.json"
        if meta.exists():
            st.json(json.loads(meta.read_text()), expanded=False)

with t2:
    df = csv("violence_model_comparison.csv")
    if df is not None:
        st.subheader("Accuracy / F1 / ROC-AUC - RLVS test split (per clip)")
        st.dataframe(df.round(3), hide_index=True, width="stretch")
        c1, c2, c3 = st.columns(3)
        with c1:
            fig("violence_comparison.png")
        with c2:
            fig("violence_roc.png")
        with c3:
            fig("violence_confusion.png")
        h = js("violence_mobilenet_lstm.json")
        if h and h.get("history"):
            st.line_chart(pd.DataFrame(h["history"]).set_index("epoch")[["train_loss", "val_f1", "val_auc"]])

with t3:
    d = js("detector_weapons.json")
    if d:
        st.subheader("YOLO11n weapons detector - mAP@0.5, Precision, Recall")
        rows = [{"split": s, **{k: v for k, v in d[s].items() if k != "mAP50_per_class"}} for s in ("val", "test")]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.write("mAP@0.5 per class (test):", d["test"]["mAP50_per_class"])
        c1, c2 = st.columns(2)
        with c1:
            fig("weapons_confusion.png", "normalised confusion matrix (test)")
        with c2:
            fig("weapons_results.png", "training curves")

with t4:
    df = csv("smoking_model_comparison.csv")
    if df is not None:
        st.subheader("Smoking - image-level P / R / F1 on an independent labelled set")
        st.dataframe(df.round(3), hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            fig("smoking_comparison.png")
        with c2:
            fig("smoking_confusion.png")
    st.info("Nudity uses **pretrained models only** (Marqo/nsfw-image-detection-384 for frame scoring, NudeNet for "
            "blur boxes) as required by the spec - no training or evaluation on explicit data was done in this project. "
            "Published accuracy of the Marqo model: 98.6 % on its 220 k-image test set.")

with t5:
    df = csv("asr_wer.csv")
    if df is not None:
        st.subheader("Word Error Rate (lower is better) and real-time factor on CPU")
        st.dataframe(df.pivot(index="test_set", columns="whisper", values="wer").round(3), width="stretch")
        st.dataframe(df, hide_index=True, width="stretch")
        fig("asr_wer.png")

with t6:
    for tag, label in (("llm", "with Groq LLM Context Verifier"), ("rules", "with rule-based verifier (no LLM)")):
        s = js(f"system_{tag}.json")
        if s:
            st.subheader(f"System metrics - {label}")
            k = st.columns(5)
            k[0].metric("Certificate agreement", f"{s['certificate_agreement']:.0%}", help=f"{s['movies']} test movies")
            k[1].metric("FP rate before verifier", f"{s['fp_rate_before_verifier']:.0%}" if s['fp_rate_before_verifier'] is not None else "-")
            k[2].metric("FP rate after verifier", f"{s['fp_rate_after_verifier']:.0%}" if s['fp_rate_after_verifier'] is not None else "-")
            k[3].metric("Abusive words flagged within ±1 s", f"{s['word_timestamp_recall_1s']:.0%}" if s['word_timestamp_recall_1s'] is not None else "-")
            k[4].metric("Processing / hour of movie", f"{s['processing_min_per_hour']:.0f} min", help="CPU only (i5-7200U)")
            pm = csv(f"system_metrics_per_movie_{tag}.csv")
            if pm is not None:
                st.dataframe(pm, hide_index=True, width="stretch")
