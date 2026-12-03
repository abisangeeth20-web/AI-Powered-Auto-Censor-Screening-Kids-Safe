"""Step 5 - Scoring Agent (rule-based, explainable - no ML here).

    severity = category_weight x confidence x duration_factor x frequency_factor

    duration_factor  = 1 + min(duration_sec, 60) / 30          -> 1 .. 3
    frequency_factor = 1 + 0.25 x min(other_segments_same_category, 8)   -> 1 .. 3

Certificate (first matching rule wins, thresholds in src/config.py CERT_RULES):
    1. any segment severity >= cuts_required_segment            -> "Cuts required"
    2. nudity / gore present, or strong-abuse count >= N,
       or total severity per 10 min >= adult_total_per10min   -> "A"
    3. any strong abuse, or total per 10 min >= ua_total_per10min,
       or any violence / weapon segment                        -> "UA"
    4. otherwise                                               -> "U"
"""
from __future__ import annotations

from collections import Counter

from src.config import CATEGORY_ACTION, CERT_RULES, SEVERITY_WEIGHTS

ACTIVE_STATUSES = {"flagged", "verified", "approved", "edited"}


def duration_factor(d: float) -> float:
    return 1 + min(max(d, 0.0), 60.0) / 30.0


def frequency_factor(n_other: int) -> float:
    return 1 + 0.25 * min(n_other, 8)


def score_segments(segments: list[dict]) -> list[dict]:
    """Adds segment_id, duration, factors, severity_score and action to each segment."""
    active = [s for s in segments if s.get("status", "flagged") in ACTIVE_STATUSES]
    counts = Counter(s["category"] for s in active)
    out = []
    for i, s in enumerate(sorted(segments, key=lambda x: (x["start"], x["category"]))):
        s = dict(s)
        s.setdefault("status", "flagged")
        s["segment_id"] = s.get("segment_id") or f"SEG-{i + 1:04d}"
        dur = max(0.0, s["end"] - s["start"])
        w = SEVERITY_WEIGHTS[s["category"]]
        df_ = duration_factor(dur)
        ff = frequency_factor(counts[s["category"]] - 1 if s["status"] in ACTIVE_STATUSES else 0)
        s.update({"duration": round(dur, 2), "weight": w, "duration_factor": round(df_, 3),
                  "frequency_factor": round(ff, 3),
                  "severity_score": round(w * s["confidence"] * df_ * ff, 3),
                  "action": s.get("action") or CATEGORY_ACTION[s["category"]]})
        s["severity_formula"] = (f"{w} x {s['confidence']:.2f} x {df_:.2f} x {ff:.2f} = {s['severity_score']:.2f}")
        out.append(s)
    return out


def recommend_certificate(segments: list[dict], duration_sec: float) -> dict:
    active = [s for s in segments if s.get("status", "flagged") in ACTIVE_STATUSES]
    total = sum(s["severity_score"] for s in active)
    # density per 10 minutes; clips shorter than 10 min are NOT extrapolated (a 1-minute trailer with one fight
    # must not look like a film with a fight every minute)
    per10 = total / max(duration_sec / 600.0, 1.0)
    cats = Counter(s["category"] for s in active)
    strong = cats.get("strong_abuse", 0)
    reasons, cut_list = [], []
    r = CERT_RULES

    extreme = [s for s in active if s["severity_score"] >= r["cuts_required_segment"]]
    adult_cats = [c for c in r["adult_only_categories"] if cats.get(c)]
    if extreme:
        cert = "Cuts required"
        cut_list = extreme
        reasons.append(f"{len(extreme)} segment(s) with severity >= {r['cuts_required_segment']} must be cut or edited")
    elif adult_cats or strong >= r["adult_strong_abuse_count"] or per10 >= r["adult_total_per10min"]:
        cert = "A"
        if adult_cats:
            reasons.append(f"adult-only content present: {', '.join(adult_cats)}")
        if strong >= r["adult_strong_abuse_count"]:
            reasons.append(f"{strong} strong-abuse instances (>= {r['adult_strong_abuse_count']})")
        if per10 >= r["adult_total_per10min"]:
            reasons.append(f"total severity {per10:.1f} per 10 min (>= {r['adult_total_per10min']})")
    elif strong or per10 >= r["ua_total_per10min"] or cats.get("violence") or cats.get("weapon"):
        cert = "UA"
        if strong:
            reasons.append(f"{strong} strong-abuse word(s)")
        if cats.get("violence") or cats.get("weapon"):
            reasons.append(f"violence/weapon scenes: {cats.get('violence', 0) + cats.get('weapon', 0)}")
        if per10 >= r["ua_total_per10min"]:
            reasons.append(f"total severity {per10:.1f} per 10 min (>= {r['ua_total_per10min']})")
    else:
        cert = "U"
        reasons.append("no segment crosses the UA rules" if active else "no objectionable content detected")
    if cats.get("smoking_drugs"):
        reasons.append("smoking/drug scenes need a statutory health warning")

    # what to cut to reach UA (useful advice for producers)
    ua_cuts = [s for s in active if s["category"] in r["adult_only_categories"] or s["category"] == "strong_abuse"
               or s["severity_score"] >= r["cuts_required_segment"]] if cert in ("A", "Cuts required") else []
    return {"certificate": cert, "total_severity": round(total, 2), "severity_per_10min": round(per10, 2),
            "category_counts": dict(cats), "reasons": reasons,
            "cut_list": [_cut(s) for s in cut_list], "cuts_for_UA": [_cut(s) for s in ua_cuts],
            "rules": dict(r)}


def _cut(s: dict) -> dict:
    return {k: s.get(k) for k in ("segment_id", "category", "start", "end", "severity_score", "word", "action")}
