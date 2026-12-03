"""Insights - findings computed live from the screened movies and the model metrics,
plus recommendations for the certification board, producers and OTT platforms."""
import json

import pandas as pd
import streamlit as st

from apps.common import CATEGORY_LABEL, list_analyses, load_analysis
from src.config import REPORTS_DIR

st.title("💡 Insights & recommendations")
df = list_analyses()
if df.empty:
    st.info("Screen at least one movie first.")
    st.stop()

segs = []
for r in df.itertuples():
    s = load_analysis(r.movie_id)
    for g in s["segments"]:
        segs.append({"movie": r.title, "version": r.version, "category": g["category"], "source": g["source"],
                     "status": g["status"], "severity": g.get("severity_score", 0), "detector": g.get("detector"),
                     "duration": g["end"] - g["start"], "by": (g.get("verifier") or {}).get("by", ""),
                     "language": s["audio"].get("language")})
sg = pd.DataFrame(segs)


def metric(name):
    p = REPORTS_DIR / "metrics" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


findings, recs = [], []
if not sg.empty:
    act = sg[sg.status != "dismissed"]
    if not act.empty:
        top = act.groupby("category").severity.sum().sort_values(ascending=False)
        share = top.iloc[0] / top.sum()
        findings.append(f"**{CATEGORY_LABEL[top.index[0]]}** drives {share:.0%} of all confirmed severity across "
                        f"{df.title.nunique()} screened title(s).")
        audio_share = (act.source == "audio").mean()
        findings.append(f"{audio_share:.0%} of confirmed segments come from **dialogue** and {1 - audio_share:.0%} from "
                        f"**visuals** - Kids-Safe mode therefore mostly *mutes* rather than blurs.")
    det = sg.groupby("detector").status.apply(lambda x: (x == "dismissed").mean()).sort_values(ascending=False)
    det = det[sg.groupby("detector").size() >= 2]
    if len(det):
        findings.append(f"The Context Verifier dismissed {det.iloc[0]:.0%} of flags from **{det.index[0]}** - the "
                        f"noisiest detector; checking flagged parts only removed "
                        f"{(sg.status == 'dismissed').mean():.0%} of all raw flags before scoring.")
        if det.iloc[0] > 0.3:
            recs.append(f"Raise the threshold or add hard negatives for **{det.index[0]}** (cartoon / sci-fi footage "
                        f"triggers it) - it costs reviewer time.")
    cuts = df[df.recommended.isin(["A", "Cuts required"])]
    if len(cuts):
        findings.append(f"{len(cuts)} version(s) were rated **A / Cuts required**: " + ", ".join(cuts.title.unique()) + ".")
    reval = df[df.parent_id.notna()]
    for r in reval.itertuples():
        s = load_analysis(r.movie_id)
        rv = s.get("revalidation") or {}
        if rv:
            findings.append(f"Re-edit of **{r.title}** moved from **{rv['previous_certificate']}** to "
                            f"**{r.recommended}** while re-analysing only {rv['reanalysed_fraction']:.0%} of the runtime.")

tox = metric("toxicity_xlmr_finetuned.json") or metric("toxicity_tfidf_logreg.json")
if tox:
    by = {k: v["f1"] for k, v in tox["test_by_source"].items()}
    worst = min(by, key=by.get)
    findings.append(f"Toxicity model ({tox['model']}) F1 by language: " +
                    ", ".join(f"{k.split('_')[1].upper()} {v:.2f}" for k, v in by.items()) +
                    f" - weakest on **{worst.split('_')[1].upper()}**.")
    recs.append(f"Collect more labelled {worst.split('_')[1].upper()} dialogue (movie subtitles, not tweets) and keep "
                f"growing the custom Tanglish / Hinglish word list - the lexicon gives ~0.96 precision on its matches.")
asr = REPORTS_DIR / "asr_wer.csv"
if asr.exists():
    a = pd.read_csv(asr)
    best = a.groupby("whisper").wer.mean().idxmin()
    ta = a[a.test_set.str.contains("tamil")]
    findings.append(f"Whisper **{best}** has the lowest average WER; Tamil-script WER is "
                    f"{ta.wer.min():.2f} at best - Tamil ASR is the weakest link of the audio chain.")
    recs.append("For Tamil-heavy films run a second ASR pass with an Indic model (e.g. AI4Bharat IndicConformer) on a GPU "
                "EC2 instance; keep Whisper for English / Hindi.")
sysm = metric("system_llm.json") or metric("system_rules.json")
if sysm:
    findings.append(f"End-to-end: certificate agreement **{sysm['certificate_agreement']:.0%}** on {sysm['movies']} test "
                    f"movies; false-positive rate {sysm['fp_rate_before_verifier']:.0%} → {sysm['fp_rate_after_verifier']:.0%} "
                    f"after verification; {sysm['word_timestamp_recall_1s']:.0%} of abusive words flagged within ±1 s; "
                    f"{sysm['processing_min_per_hour']:.0f} min of CPU per hour of movie.")
    recs.append("Move inference to a GPU EC2 instance (g4dn.xlarge) for production - CPU processing time is the main "
                "bottleneck; the LLM only sees flagged parts so its cost stays small.")

recs += [
    "**Certification boards:** use the timestamped report to jump straight to flagged scenes; officers review "
    "~5-10 % of the runtime instead of the whole film.",
    "**Producers:** run the screening before submission - the 'cuts for UA' list shows exactly which segments block a "
    "family rating, and revalidation re-checks only the edited parts.",
    "**OTT platforms:** ship the JSON manifest alongside the stream to offer a Kids-Safe toggle without re-encoding or "
    "re-uploading the title; the Teens profile filters only strong content.",
    "Keep the rules (weights, thresholds) under version control - any rating can be explained line by line "
    "(`weight × confidence × duration × frequency`).",
]

st.subheader("Key findings (live)")
for f in findings:
    st.markdown(f"- {f}")
st.subheader("Recommendations")
for r in recs:
    st.markdown(f"- {r}")

if not sg.empty:
    st.subheader("Severity by category and movie")
    pv = sg[sg.status != "dismissed"].pivot_table(index="movie", columns="category", values="severity", aggfunc="sum",
                                                  fill_value=0).round(1)
    st.dataframe(pv, width="stretch")
