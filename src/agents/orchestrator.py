"""Orchestrator agent (LangChain) - coordinates all agents through one shared
state dict:

    preprocess_tool
        -> RunnableParallel(audio_agent_tool, vision_agent_tool)     (DL screens 100 % of the movie)
        -> collect flags -> Context Verifier (LLM/VLM, flagged parts only)
        -> scoring_tool (rules) -> Certification agent (LLM report)
        -> Kids-Safe manifest + S3 upload + RDS audit log

Run from CLI:  python -m src.agents.orchestrator <video> --title "My Movie" [--lite] [--no-llm]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from src.agents.certification_agent import write_report
from src.agents.context_verifier import verify
from src.agents.tools import (audio_agent_tool, preprocess_tool, scoring_tool, set_progress_hook,
                              vision_agent_tool)
from src.certification.manifest import build_manifest
from src.config import OUTPUTS_DIR
from src.preprocessing.media import audio_rms_db
from src.storage import db
from src.storage.s3 import get_storage
from src.utils import get_logger, load_json, resolve_output_path, save_json

log = get_logger(__name__)


def _step(name, fn, progress):
    def run(state):
        if progress:
            progress(name, None)
        t0 = time.perf_counter()
        out = fn(state)
        state = {**state, **out} if isinstance(out, dict) else state
        state.setdefault("timings", {})[name] = round(time.perf_counter() - t0, 2)
        db.log_decision(state["movie"]["id"], "orchestrator", f"step:{name}", detail={"seconds": state["timings"][name]})
        return state
    return RunnableLambda(run, name=name)


def collect_flags(state):
    segs = []
    for f in state["audio"].get("flags", []):
        segs.append({**f, "status": "flagged"})
    for v in state["vision"].get("segments", []):
        segs.append({**v, "status": "flagged"})
    for s in segs:
        db.log_decision(state["movie"]["id"], s.get("detector", s["source"]), f"flag:{s['category']}",
                        score=s["confidence"], detail={"start": s["start"], "end": s["end"], "word": s.get("word")})
    return {"segments": segs}


def build_pipeline(lite: bool, use_llm: bool, language: str | None, whisper_size: str | None, progress=None):
    def pre(state):
        return preprocess_tool.invoke({"video_path": state["video_path"], "work_dir": state["work_dir"]})

    def audio(state):
        return audio_agent_tool.invoke({"wav_path": state["wav_path"], "language": language, "lite": lite,
                                        "whisper_size": whisper_size})

    def vision(state):
        return vision_agent_tool.invoke({"video_path": state["video_path"], "work_dir": state["work_dir"],
                                         "lite": lite, "scenes": state["scenes"]})

    def timed(name, fn):
        def run(state):
            if progress:
                progress(name, None)
            t0 = time.perf_counter()
            out = fn(state)
            out["_seconds"] = round(time.perf_counter() - t0, 2)
            return out
        return RunnableLambda(run, name=name)

    def verify_step(state):
        segs = verify(state["segments"], state["audio"].get("segments", []), use_llm=use_llm)
        for s in segs:
            db.log_decision(state["movie"]["id"], f"context_verifier:{s['verifier']['by']}",
                            f"verify:{s['verifier']['verdict']}", score=s["confidence"],
                            detail={"category": s["category"], "start": s["start"], "reason": s["verifier"]["reason"]})
        return {"segments": segs}

    def score_step(state):
        return scoring_tool.invoke({"segments": state["segments"], "duration": state["info"]["duration"]})

    def certify_step(state):
        rec = state["recommendation"]
        return write_report(state["movie"]["title"], rec, state["segments"], use_llm=use_llm)

    # assign() runs both branches as a RunnableParallel and merges them into the shared state
    parallel = RunnablePassthrough.assign(audio=timed("audio_agent", audio), vision=timed("vision_agent", vision))
    return (_step("preprocess", pre, progress) | parallel | _step("collect_flags", collect_flags, progress)
            | _step("context_verifier", verify_step, progress) | _step("scoring", score_step, progress)
            | _step("certification_agent", certify_step, progress))


def analyse_movie(video_path: str | Path, title: str, language: str | None = None, lite: bool = False,
                  use_llm: bool = True, whisper_size: str | None = None, parent_id: str | None = None,
                  version: int = 1, progress=None) -> dict:
    """Full pipeline for one movie file. Returns the shared state (also saved as analysis.json)."""
    t0 = time.perf_counter()
    video_path = Path(video_path)
    storage = get_storage()
    movie = db.create_movie(title=title, language=language, status="processing", version=version, parent_id=parent_id)
    work_dir = OUTPUTS_DIR / movie.id
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_key = f"raw/{movie.id}/{video_path.name}"
    storage.put_file(video_path, raw_key)
    db.log_decision(movie.id, "orchestrator", "upload", detail={"s3_key": raw_key, "storage": storage.backend})
    set_progress_hook((lambda t: progress("vision_agent", t)) if progress else None)

    state = {"movie": {"id": movie.id, "title": title, "version": version, "parent_id": parent_id},
             "video_path": str(video_path), "work_dir": str(work_dir), "lite": lite, "use_llm": use_llm}
    state = build_pipeline(lite, use_llm, language, whisper_size, progress).invoke(state)
    state["timings"]["audio_agent"] = state["audio"].pop("_seconds", None)
    state["timings"]["vision_agent"] = state["vision"].pop("_seconds", None)

    info = state["info"]
    rec = state["recommendation"]
    state["movie"].update({"duration": info["duration"], "sha256": info["sha256"], "file_name": video_path.name,
                           "language": state["audio"].get("language") or language, "s3_key": raw_key})
    state["audio_rms_db"] = audio_rms_db(state["wav_path"], int(info["duration"]) + 1)
    state["manifest"] = build_manifest(state["movie"], state["segments"], rec["certificate"])
    total = round(time.perf_counter() - t0, 2)
    state["timings"]["total"] = total
    state["processing_sec_per_hour"] = round(total / max(info["duration"], 1) * 3600, 1)

    save_json(state, work_dir / "analysis.json")
    save_json(state["manifest"], work_dir / "manifest.json")
    storage.put_file(work_dir / "analysis.json", f"reports/{movie.id}/analysis.json")
    storage.put_file(work_dir / "manifest.json", f"manifests/{movie.id}.json")
    if state["wav_path"]:
        storage.put_file(state["wav_path"], f"audio/{movie.id}/audio.wav")
    for s in state["segments"]:
        kf = resolve_output_path(s.get("keyframe"))
        if kf and kf.exists():
            storage.put_file(kf, f"frames/{movie.id}/{kf.name}")
    db.replace_segments(movie.id, state["segments"])
    status = "cuts_required" if rec["certificate"] == "Cuts required" else "analysed"
    db.update_movie(movie.id, duration=info["duration"], sha256=info["sha256"], s3_key=raw_key, status=status,
                    language=state["movie"]["language"], recommended_certificate=rec["certificate"],
                    processing_seconds=total)
    db.log_decision(movie.id, "scoring_agent", f"recommend:{rec['certificate']}", score=rec["total_severity"],
                    detail=rec["reasons"])
    log.info("'%s' -> %s in %.1fs (%s)", title, rec["certificate"], total, work_dir)
    return state


def load_analysis(movie_id: str) -> dict:
    return load_json(OUTPUTS_DIR / movie_id / "analysis.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--title")
    ap.add_argument("--language")
    ap.add_argument("--lite", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--whisper", default=None)
    a = ap.parse_args()
    st = analyse_movie(a.video, a.title or Path(a.video).stem, a.language, a.lite, not a.no_llm, a.whisper)
    print(st["recommendation"]["certificate"], st["recommendation"]["reasons"], st["timings"])
