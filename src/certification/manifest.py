"""Step 8 - Kids-Safe JSON manifest: flagged timestamps + action (mute / blur / skip).
The player applies these live; the original movie is never re-encoded."""
from __future__ import annotations

from datetime import datetime, timezone

from src.scoring.severity import ACTIVE_STATUSES

PRIORITY = {"skip": 3, "blur": 2, "mute": 1}


def build_manifest(movie: dict, segments: list[dict], certificate: str, pad: float = 0.3) -> dict:
    items = []
    for s in segments:
        if s.get("status", "flagged") not in ACTIVE_STATUSES:
            continue
        pad_s = 0.0 if s["action"] == "mute" else pad
        items.append({"segment_id": s["segment_id"], "category": s["category"], "action": s["action"],
                      "start": round(max(0.0, s["start"] - pad_s), 2), "end": round(s["end"] + pad_s, 2),
                      "severity": s.get("severity_score")})
    items.sort(key=lambda x: (x["start"], -PRIORITY[x["action"]]))
    # merge overlapping items that share an action (keeps the manifest small)
    merged = []
    for it in items:
        if merged and merged[-1]["action"] == it["action"] and it["start"] <= merged[-1]["end"] + 0.05:
            m = merged[-1]
            m["end"] = max(m["end"], it["end"])
            m["segment_ids"].append(it["segment_id"])
            if it["category"] not in m["categories"]:
                m["categories"].append(it["category"])
            m["severity"] = max(m["severity"] or 0, it["severity"] or 0)
        else:
            merged.append({"start": it["start"], "end": it["end"], "action": it["action"],
                           "categories": [it["category"]], "segment_ids": [it["segment_id"]], "severity": it["severity"]})
    return {
        "schema": "kids-safe-manifest/v1",
        "movie_id": movie.get("id"), "title": movie.get("title"), "version": movie.get("version", 1),
        "duration": movie.get("duration"), "certificate": certificate,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "actions": merged,
        "summary": {a: sum(1 for m in merged if m["action"] == a) for a in ("mute", "blur", "skip")},
    }
