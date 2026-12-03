"""System metrics on the test-movie set (spec):

  * certificate agreement with human rating (% match on test movies)
  * false-positive rate of flagged segments, before vs after Context Verifier (LLM / rules)
  * timestamp accuracy - ground-truth abusive word / violent event flagged within +-1 s
  * processing time per hour of movie
  * revalidation: share of the re-edit that had to be re-analysed

Ground truth: data/samples/*.truth.json (synthetic reels have word-level truth; open movies have a
human rating only).  Run:  python -m src.training.eval_system [--no-llm] [--whisper base]
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.agents.orchestrator import analyse_movie
from src.certification.workflow import revalidate
from src.config import REPORTS_DIR, SAMPLES_DIR
from src.utils import get_logger, load_json, save_json

log = get_logger(__name__)
TOL = 1.0
ABUSE = {"strong_abuse", "mild_abuse"}
ORDER = ["reel_U", "reel_UA", "reel_A", "big_buck_bunny_3min", "sintel_trailer", "tears_of_steel"]


def overlaps(a0, a1, b0, b1, tol=0.0) -> bool:
    return a0 - tol < b1 and b0 - tol < a1


def score_movie(state: dict, truth: dict) -> dict:
    segs = state["segments"]
    out = {"movie": truth["name"], "expected": truth["expected_certificate"],
           "predicted": state["recommendation"]["certificate"], "duration": state["info"]["duration"],
           "processing_sec": state["timings"]["total"], "sec_per_hour": state["processing_sec_per_hour"],
           "flags_before": len(segs), "flags_after": sum(s["status"] != "dismissed" for s in segs)}
    out["match"] = out["expected"] == out["predicted"]
    if truth.get("human_rating_only"):
        return out
    # truth intervals
    abuse_words = [w for e in truth["audio_events"] if e["label"] in ("mild", "strong") for w in e["words"] if w.get("severity")]
    vis = truth["visual_events"]

    def is_tp(s):
        if s["category"] in ABUSE:
            return any(overlaps(s["start"], s["end"], w["start"], w["end"], TOL) for w in abuse_words)
        if s["category"] in ("violence", "weapon", "gore"):
            return any(overlaps(s["start"], s["end"], v["start"], v["end"], TOL) for v in vis if v["category"] == "violence")
        return False

    tp_b = sum(is_tp(s) for s in segs)
    act = [s for s in segs if s["status"] != "dismissed"]
    tp_a = sum(is_tp(s) for s in act)
    out.update({"fp_before": len(segs) - tp_b, "fp_after": len(act) - tp_a,
                "fp_rate_before": round((len(segs) - tp_b) / max(len(segs), 1), 3),
                "fp_rate_after": round((len(act) - tp_a) / max(len(act), 1), 3)})
    # timestamp accuracy for abusive words (after verification)
    aflags = [s for s in act if s["category"] in ABUSE]
    hit, errs = 0, []
    for w in abuse_words:
        m = [s for s in aflags if overlaps(s["start"], s["end"], w["start"], w["end"], TOL)]
        if m:
            hit += 1
            errs.append(min(abs(s["start"] - w["start"]) if s.get("detector") == "lexicon" else 0.0 for s in m))
    out.update({"abuse_words_truth": len(abuse_words), "abuse_words_flagged_within_1s": hit,
                "word_timestamp_recall_1s": round(hit / max(len(abuse_words), 1), 3),
                "mean_word_start_error_s": round(sum(errs) / max(len(errs), 1), 3)})
    vflags = [s for s in act if s["category"] == "violence"]
    v_hits = [any(overlaps(s["start"], s["end"], v["start"], v["end"], TOL) for s in vflags) for v in vis]
    start_err = [min((abs(s["start"] - v["start"]) for s in vflags if overlaps(s["start"], s["end"], v["start"], v["end"], TOL)),
                     default=None) for v in vis]
    out.update({"violent_events_truth": len(vis), "violent_events_flagged": int(sum(v_hits)),
                "violence_start_error_s": round(sum(e for e in start_err if e is not None) / max(sum(v_hits), 1), 2) if vis else None})
    return out


def main(use_llm: bool, whisper: str | None, only: list[str] | None = None):
    rows, ids = [], {}
    for name in ORDER:
        if only and name not in only:
            continue
        truth = load_json(SAMPLES_DIR / f"{name}.truth.json")
        log.info("=== screening %s", name)
        st = analyse_movie(SAMPLES_DIR / truth["file"], name.replace("_", " ").title(), lite=False, use_llm=use_llm,
                           whisper_size=whisper)
        ids[name] = st["movie"]["id"]
        rows.append(score_movie(st, truth))
    if "reel_A" in ids:
        truth = load_json(SAMPLES_DIR / "reel_A_reedit.truth.json")
        rv = revalidate(ids["reel_A"], SAMPLES_DIR / truth["file"], use_llm=use_llm, whisper_size=whisper)
        r = score_movie(rv, truth)
        r.update({"reanalysed_fraction": rv["revalidation"]["reanalysed_fraction"],
                  "removed_segments": len(rv["revalidation"]["removed_segments"])})
        rows.append(r)
        ids["reel_A_reedit"] = rv["movie"]["id"]
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS_DIR / "system_metrics_per_movie.csv", index=False)
    syn = df[df.fp_rate_before.notna()] if "fp_rate_before" in df else df.iloc[0:0]
    summary = {
        "llm_verifier": use_llm, "whisper": whisper,
        "certificate_agreement": round(df.match.mean(), 3), "movies": int(len(df)),
        "fp_rate_before_verifier": round(syn.fp_before.sum() / max(syn.flags_before.sum(), 1), 3) if len(syn) else None,
        "fp_rate_after_verifier": round(syn.fp_after.sum() / max(syn.flags_after.sum(), 1), 3) if len(syn) else None,
        "word_timestamp_recall_1s": round(syn.abuse_words_flagged_within_1s.sum() / max(syn.abuse_words_truth.sum(), 1), 3) if len(syn) else None,
        "violent_event_recall_1s": round(syn.violent_events_flagged.sum() / max(syn.violent_events_truth.sum(), 1), 3) if len(syn) else None,
        "processing_min_per_hour": round(df.processing_sec.sum() / max(df.duration.sum(), 1) * 60, 1),
        "movie_ids": ids,
    }
    tag = "llm" if use_llm else "rules"
    save_json(summary, REPORTS_DIR / "metrics" / f"system_{tag}.json")
    df.to_csv(REPORTS_DIR / f"system_metrics_per_movie_{tag}.csv", index=False)
    log.info("\n%s\n%s", df.to_string(index=False), summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--whisper", default=None)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    main(not a.no_llm, a.whisper, a.only)
