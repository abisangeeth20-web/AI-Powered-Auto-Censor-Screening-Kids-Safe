"""Step 7 - Certification & Revalidation workflow.

* apply_review     - censor officer approves / dismisses / re-labels segments, then re-score (rules)
* revalidate       - producer uploads a re-edited version; only CHANGED parts are re-analysed:
                       1. per-second fingerprints (frame perceptual hash + audio loudness) of old vs new
                       2. monotonic alignment maps every new second to an old second (or 'changed')
                       3. unchanged flags are carried over with shifted timestamps, removed ones drop out
                       4. changed ranges are cut out with FFmpeg and run through the audio + vision agents
* issue_certificate - PDF with SHA-256 + HMAC signature, stored in S3, recorded in RDS
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.agents.certification_agent import write_report
from src.agents.context_verifier import verify
from src.audio.audio_agent import analyze_audio
from src.certification.certificate_pdf import build_certificate_pdf, new_cert_id
from src.certification.manifest import build_manifest
from src.config import OUTPUTS_DIR
from src.preprocessing.media import (audio_rms_db, cut_clip, detect_scenes, extract_audio, hamming, probe,
                                     sample_frames, average_hash)
from src.scoring.severity import recommend_certificate, score_segments
from src.storage import db
from src.storage.s3 import get_storage
from src.utils import fmt_ts, get_logger, load_json, save_json
from src.vision.vision_agent import analyze_video

log = get_logger(__name__)
HASH_TOL = 10           # max Hamming distance for "same frame"
LOUDNESS_TOL = 12.0     # dB difference that marks audio as changed
SEARCH_WINDOW = 900     # seconds to look ahead in the old version


# ------------------------------------------------------------------ officer review
def apply_review(movie_id: str, decisions: dict[str, dict], officer: str = "censor_officer") -> dict:
    """decisions: segment_id -> {"status": approved|dismissed, "category": optional new category, "action": optional}"""
    path = OUTPUTS_DIR / movie_id / "analysis.json"
    state = load_json(path)
    for s in state["segments"]:
        d = decisions.get(s["segment_id"])
        if not d:
            continue
        old = (s["status"], s["category"], s["action"])
        s["status"] = d.get("status", s["status"])
        if d.get("category"):
            s["category"] = d["category"]
        if d.get("action"):
            s["action"] = d["action"]
        s["reviewed_by"] = officer
        db.log_decision(movie_id, f"human:{officer}", f"review:{s['status']}", s["segment_id"], s["confidence"],
                        {"before": old, "after": (s["status"], s["category"], s["action"])})
    state["segments"] = score_segments([{k: v for k, v in s.items() if k not in ("severity_score",)} for s in state["segments"]])
    state["recommendation"] = recommend_certificate(state["segments"], state["info"]["duration"])
    state.update(write_report(state["movie"]["title"], state["recommendation"], state["segments"], use_llm=state.get("use_llm", True)))
    state["manifest"] = build_manifest(state["movie"], state["segments"], state["recommendation"]["certificate"])
    save_json(state, path)
    save_json(state["manifest"], OUTPUTS_DIR / movie_id / "manifest.json")
    get_storage().put_file(OUTPUTS_DIR / movie_id / "manifest.json", f"manifests/{movie_id}.json")
    db.replace_segments(movie_id, state["segments"])
    db.update_movie(movie_id, recommended_certificate=state["recommendation"]["certificate"])
    return state


# ------------------------------------------------------------------ revalidation
def fingerprints(video: str | Path, wav: str | Path | None) -> tuple[list[int], list[float]]:
    hashes = [average_hash(f) for _, f in sample_frames(video, fps=1.0)]
    return hashes, audio_rms_db(wav, len(hashes))


def align(old_h, old_a, new_h, new_a) -> list[int | None]:
    """map each new second -> old second (monotonic), None when the content changed."""
    mapping, j = [], 0
    old_h = [int(h) for h in old_h]
    for i, h in enumerate(new_h):
        match = None
        for k in range(j, min(len(old_h), j + SEARCH_WINDOW)):
            if hamming(h, old_h[k]) <= HASH_TOL:
                match = k
                break
        if match is not None:
            if abs(new_a[i] - old_a[match]) > LOUDNESS_TOL and max(new_a[i], old_a[match]) > -45:
                mapping.append(None)          # picture same but audio changed (muted / re-dubbed line)
            else:
                mapping.append(match)
            j = match + 1
        else:
            mapping.append(None)
    return mapping


def changed_ranges(mapping: list[int | None], pad: int = 1) -> list[tuple[float, float]]:
    bad = [i for i, m in enumerate(mapping) if m is None]
    ranges = []
    for i in bad:
        if ranges and i - ranges[-1][1] <= 2:
            ranges[-1][1] = i
        else:
            ranges.append([i, i])
    return [(max(0.0, a - pad), min(len(mapping), b + 1 + pad)) for a, b in ranges]


def revalidate(original_id: str, new_video: str | Path, use_llm: bool = True, lite: bool = False,
               whisper_size: str | None = None, progress=None) -> dict:
    t0 = time.perf_counter()
    old = load_json(OUTPUTS_DIR / original_id / "analysis.json")
    new_video = Path(new_video)
    version = int(old["movie"].get("version", 1)) + 1
    movie = db.create_movie(title=old["movie"]["title"], language=old["movie"].get("language"), status="processing",
                            version=version, parent_id=original_id)
    work = OUTPUTS_DIR / movie.id
    work.mkdir(parents=True, exist_ok=True)
    storage = get_storage()
    raw_key = f"raw/{movie.id}/{new_video.name}"
    storage.put_file(new_video, raw_key)
    if progress:
        progress("fingerprint", None)

    info = probe(new_video)
    wav = extract_audio(new_video, work / "audio.wav")
    new_h, new_a = fingerprints(new_video, wav)
    old_h = [int(h) for h in old["vision"]["frame_hashes"]]
    old_a = old.get("audio_rms_db") or [-90.0] * len(old_h)
    mapping = align(old_h, old_a, new_h, new_a)
    ranges = changed_ranges(mapping)
    old_to_new = {}
    for i, m in enumerate(mapping):
        if m is not None:
            old_to_new.setdefault(m, i)

    # carry over unchanged flags
    carried, removed = [], []
    for s in old["segments"]:
        secs = range(int(s["start"]), int(np.ceil(s["end"])) or 1)
        hits = [old_to_new[k] for k in secs if k in old_to_new]
        if not hits:
            removed.append(s["segment_id"])
            continue
        shift = hits[0] - int(s["start"])
        c = {k: v for k, v in s.items() if k not in ("severity_score",)}
        c.update({"start": round(s["start"] + shift, 2), "end": round(s["end"] + shift, 2), "carried_from": s["segment_id"],
                  "segment_id": None})
        carried.append(c)

    # re-analyse only the changed ranges
    fresh, analysed_sec = [], 0.0
    for idx, (a, b) in enumerate(ranges):
        if progress:
            progress("reanalyse", a)
        clip = cut_clip(new_video, a, b, work / f"changed_{idx:03d}.mp4")
        analysed_sec += b - a
        cwav = extract_audio(clip, work / f"changed_{idx:03d}.wav")
        au = analyze_audio(cwav, language=old["movie"].get("language"), prefer_light=lite, whisper_size=whisper_size)
        vi = analyze_video(clip, work / f"changed_{idx:03d}", lite=lite)
        segs = [{**f, "status": "flagged"} for f in au["flags"]] + [{**v, "status": "flagged"} for v in vi["segments"]]
        segs = verify(segs, au.get("segments", []), use_llm=use_llm)
        for s in segs:
            s["start"], s["end"] = round(s["start"] + a, 2), round(s["end"] + a, 2)
            s["revalidated"] = True
        fresh += segs
    # drop carried flags that fall inside re-analysed ranges (they were re-checked)
    carried = [c for c in carried if not any(a <= c["start"] < b for a, b in ranges)]
    segments = score_segments(carried + fresh)
    rec = recommend_certificate(segments, info.duration)
    state = {
        "movie": {"id": movie.id, "title": old["movie"]["title"], "version": version, "parent_id": original_id,
                  "duration": info.duration, "sha256": info.sha256, "file_name": new_video.name,
                  "language": old["movie"].get("language"), "s3_key": raw_key},
        "video_path": str(new_video), "work_dir": str(work), "info": info.__dict__, "wav_path": str(wav) if wav else None,
        "scenes": detect_scenes(new_video), "audio": {"segments": [], "flags": [], "words": [], "language": old["movie"].get("language")},
        "vision": {"frame_hashes": [str(h) for h in new_h], "frame_times": list(range(len(new_h))), "scores": {}, "segments": []},
        "audio_rms_db": new_a, "segments": segments, "recommendation": rec, "use_llm": use_llm, "lite": lite,
        "revalidation": {"original_id": original_id, "changed_ranges": ranges, "changed_seconds": round(analysed_sec, 1),
                         "new_duration": info.duration, "old_duration": old["info"]["duration"],
                         "reanalysed_fraction": round(analysed_sec / max(info.duration, 1), 3),
                         "removed_segments": removed, "carried_segments": len(carried), "new_flags": len(fresh),
                         "previous_certificate": old["recommendation"]["certificate"]},
    }
    state.update(write_report(state["movie"]["title"], rec, segments, use_llm=use_llm))
    state["manifest"] = build_manifest(state["movie"], segments, rec["certificate"])
    total = round(time.perf_counter() - t0, 2)
    state["timings"] = {"total": total}
    state["processing_sec_per_hour"] = round(total / max(info.duration, 1) * 3600, 1)
    save_json(state, work / "analysis.json")
    save_json(state["manifest"], work / "manifest.json")
    storage.put_file(work / "analysis.json", f"reports/{movie.id}/analysis.json")
    storage.put_file(work / "manifest.json", f"manifests/{movie.id}.json")
    db.replace_segments(movie.id, segments)
    db.update_movie(movie.id, duration=info.duration, sha256=info.sha256, s3_key=raw_key,
                    status="cuts_required" if rec["certificate"] == "Cuts required" else "analysed",
                    recommended_certificate=rec["certificate"], processing_seconds=total)
    db.log_decision(movie.id, "revalidation", f"recommend:{rec['certificate']}", score=rec["total_severity"],
                    detail=state["revalidation"])
    log.info("revalidation v%d: %d changed range(s), %.0f s re-analysed of %.0f s -> %s", version, len(ranges),
             analysed_sec, info.duration, rec["certificate"])
    return state


# ------------------------------------------------------------------ certificate
def issue_certificate(movie_id: str, rating: str, officer: str = "censor_officer") -> dict:
    state = load_json(OUTPUTS_DIR / movie_id / "analysis.json")
    if rating == "Cuts required":
        raise ValueError("A certificate cannot be issued while cuts are required - upload a re-edited version.")
    rec = state["recommendation"]
    active = [s for s in state["segments"] if s["status"] not in ("dismissed",)]
    lines = [f"AI recommendation: {rec['certificate']} | final rating by {officer}: {rating}",
             f"Total severity {rec['total_severity']} ({rec['severity_per_10min']} per 10 min)",
             f"Flagged segments confirmed: {len(active)} | dismissed: {len(state['segments']) - len(active)}"]
    lines += [f"{k}: {v}" for k, v in rec["category_counts"].items()]
    if state.get("revalidation"):
        rv = state["revalidation"]
        lines.append(f"Revalidated re-edit of {rv['original_id'][:8]} (previous: {rv['previous_certificate']}), "
                     f"{rv['changed_seconds']} s re-analysed")
    lines += [r for r in rec["reasons"]]
    cert_id = new_cert_id()
    pdf, sig = build_certificate_pdf(cert_id, state["movie"]["title"], rating, state["movie"]["sha256"],
                                     state["info"]["duration"], state["movie"].get("version", 1), officer, lines)
    out = OUTPUTS_DIR / movie_id / f"{cert_id}.pdf"
    out.write_bytes(pdf)
    loc = get_storage().put_file(out, f"certificates/{cert_id}.pdf")
    db.add_certificate(id=cert_id, movie_id=movie_id, rating=rating, movie_sha256=state["movie"]["sha256"],
                       pdf_location=loc, issued_by=officer)
    db.update_movie(movie_id, final_certificate=rating, status="certified")
    db.log_decision(movie_id, f"human:{officer}", f"certificate:{rating}", detail={"cert_id": cert_id, "signature": sig})
    state["certificate"] = {"id": cert_id, "rating": rating, "signature": sig, "pdf": str(out), "location": loc,
                            "issued_by": officer}
    state["manifest"] = build_manifest(state["movie"], state["segments"], rating)
    save_json(state, OUTPUTS_DIR / movie_id / "analysis.json")
    save_json(state["manifest"], OUTPUTS_DIR / movie_id / "manifest.json")
    return state["certificate"]


def cut_list_text(state: dict) -> str:
    rec = state["recommendation"]
    items = rec["cut_list"] or rec["cuts_for_UA"]
    lines = [f"CUT LIST - {state['movie']['title']} (v{state['movie'].get('version', 1)})",
             f"Recommendation: {rec['certificate']}", ""]
    for c in items:
        lines.append(f"{c['segment_id']}\t{fmt_ts(c['start'])} - {fmt_ts(c['end'])}\t{c['category']}\t"
                     f"severity {c['severity_score']:.1f}\taction: cut / {c['action']}")
    return "\n".join(lines) if items else "No cuts required."
