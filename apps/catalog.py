"""Streaming catalog: display metadata + posters for every screened title."""
from __future__ import annotations

import json
from pathlib import Path

import cv2

from src.config import OUTPUTS_DIR, STATIC_DIR

POSTER_DIR = STATIC_DIR / "posters"

# display metadata for the bundled titles (by file name); uploads fall back to their own title
META = {
    "big_buck_bunny_3min.mp4": {"title": "Big Buck Bunny", "genre": "Animation · Comedy", "year": 2008,
                                "synopsis": "A gentle giant rabbit's peaceful morning in the meadow is spoiled by three mischievous rodents.",
                                "credit": "Blender Foundation · CC BY", "poster_at": 0.18},
    "sintel_trailer.mp4": {"title": "Sintel", "genre": "Fantasy · Adventure", "year": 2010,
                           "synopsis": "A lone warrior searches a frozen world for the baby dragon she raised - and pays a price in battle.",
                           "credit": "Blender Foundation · CC BY", "poster_at": 0.33},
    "tears_of_steel.mp4": {"title": "Tears of Steel", "genre": "Sci-Fi · Action", "year": 2012,
                           "synopsis": "In a future Amsterdam, a group of scientists stages a desperate gun battle against an army of robots.",
                           "credit": "Blender Foundation · CC BY", "poster_at": 0.62},
    "reel_U.mp4": {"title": "Meadow Talk", "genre": "AI test reel · Family", "year": 2026,
                   "synopsis": "Calm cartoon footage with friendly announcements in English, Tamil and Hindi.",
                   "credit": "Test reel built for this project", "poster_at": 0.3},
    "reel_UA.mp4": {"title": "Street Trouble", "genre": "AI test reel · Drama", "year": 2026,
                    "synopsis": "Mild insults in English, Tanglish and Tamil - and a short real-life street fight.",
                    "credit": "Test reel built for this project", "poster_at": 0.2},
    "reel_A.mp4": {"title": "Night Brawl", "genre": "AI test reel · Crime", "year": 2026,
                   "synopsis": "Strong abuse in English, Tanglish and Hinglish with an extended real-life fight.",
                   "credit": "Test reel built for this project", "poster_at": 0.08},
    "reel_A_reedit.mp4": {"title": "Night Brawl - Family Cut", "genre": "AI test reel · Re-edit", "year": 2026,
                          "synopsis": "The producer's re-edit after the AI cut list: strong lines muted, fight removed - revalidated to UA.",
                          "credit": "Revalidated version 2", "poster_at": 0.08},
}


def rating_of(state: dict) -> str:
    return (state.get("certificate") or {}).get("rating") or state["recommendation"]["certificate"]


def advisory(state: dict) -> list[str]:
    order = ["nudity", "gore", "strong_abuse", "violence", "weapon", "smoking_drugs", "mild_abuse"]
    cats = {s["category"] for s in state["segments"] if s["status"] != "dismissed"}
    return [c for c in order if c in cats]


def poster_path(state: dict) -> Path | None:
    """poster frame grabbed from the movie (generated once, stored in static/posters)"""
    mid = state["movie"]["id"]
    out = POSTER_DIR / f"{mid}.jpg"
    if out.exists():
        return out
    src = STATIC_DIR / "videos" / f"{mid}.mp4"
    if not src.exists():
        src = Path(state.get("video_path", ""))
    if not src.exists():
        return None
    meta = META.get(state["movie"].get("file_name") or "", {})
    cap = cv2.VideoCapture(str(src))
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * meta.get("poster_at", 0.35)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    h, w = frame.shape[:2]
    frame = cv2.resize(frame, (640, int(640 * h / w)))
    POSTER_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out


def catalog() -> list[dict]:
    items = []
    for p in OUTPUTS_DIR.glob("*/analysis.json"):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        m = s["movie"]
        meta = META.get(m.get("file_name") or "", {})
        items.append({
            "id": m["id"], "state": s, "title": meta.get("title", m["title"]), "genre": meta.get("genre", "Uploaded title"),
            "year": meta.get("year", ""), "synopsis": meta.get("synopsis", "Screened by the CineGuard AI censor board."),
            "credit": meta.get("credit", ""), "rating": rating_of(s), "advisory": advisory(s),
            "duration": s["info"]["duration"], "version": m.get("version", 1), "poster": poster_path(s),
            "certified": bool(s.get("certificate")), "mtime": p.stat().st_mtime,
            "actions": len(s.get("manifest", {}).get("actions", [])),
        })
    return sorted(items, key=lambda x: -x["mtime"])
