"""Step 4 - Vision Agent: 1 fps frames -> flagged scenes.

Per sampled frame we compute
  violence (MobileNetV3+LSTM over a 5 s window), weapon (YOLO11n),
  smoking_drugs (YOLO26s cigarette + MobileNet LogReg), nudity (Marqo NSFW ViT, NudeNet boxes),
  gore (CLIP zero-shot) + CLIP context probabilities for the verifier.
Consecutive above-threshold seconds are merged into segments.

Output segments: scene start / end, category, confidence (spec).
Frame table (spec key variables): clip_id, frame_time, label, bounding_box, confidence.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

from src.config import FRAME_FPS, MERGE_GAP_SEC, MODELS_DIR, OUTPUTS_DIR, THRESHOLDS
from src.preprocessing.media import average_hash, sample_frames
from src.utils import get_logger, load_json
from src.vision.backbone import extract_features
from src.vision.detectors import load_vision_models, smoking_threshold
from src.vision.violence import VIOLENCE_DIR, violence_per_second

log = get_logger(__name__)
BATCH = 16


def vision_thresholds() -> dict:
    thr = dict(THRESHOLDS)
    try:
        thr["violence"] = float(load_json(VIOLENCE_DIR / "metadata.json")["threshold"])
    except Exception:
        pass
    thr["smoking_drugs"] = smoking_threshold(thr["smoking_drugs"])
    return thr


def merge_segments(times: np.ndarray, scores: np.ndarray, thr: float, step: float,
                   gap: float = MERGE_GAP_SEC) -> list[dict]:
    """Group above-threshold timestamps into [start, end] segments."""
    segs = []
    for t, s in zip(times, scores):
        if s < thr:
            continue
        if segs and t - segs[-1]["last_t"] <= gap + 1e-6:
            seg = segs[-1]
            seg["last_t"] = t
            seg["scores"].append(float(s))
            if s > seg["peak"]:
                seg["peak"], seg["peak_t"] = float(s), float(t)
        else:
            segs.append({"first_t": float(t), "last_t": float(t), "scores": [float(s)], "peak": float(s), "peak_t": float(t)})
    out = []
    for s in segs:
        out.append({"start": round(s["first_t"], 2), "end": round(s["last_t"] + step, 2),
                    "confidence": round(float(np.mean(s["scores"])), 3), "peak_confidence": round(s["peak"], 3),
                    "peak_time": s["peak_t"], "n_hits": len(s["scores"])})
    return out


def _keep_keyframe(src: Path, out_dir: Path) -> str:
    """copy the peak frame to keyframes/ (kept in the repo) and return a path relative to OUTPUTS_DIR"""
    dst = out_dir / "keyframes" / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.exists() and not dst.exists():
        shutil.copy(src, dst)
    try:
        return dst.resolve().relative_to(OUTPUTS_DIR.resolve()).as_posix()
    except ValueError:
        return str(dst)


def analyze_video(video: str | Path, out_dir: str | Path, lite: bool = False, fps: float = FRAME_FPS,
                  scenes: list[tuple[float, float]] | None = None, progress=None) -> dict:
    out_dir = Path(out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    models = load_vision_models(lite)
    thr = vision_thresholds()
    times, feats, hashes = [], [], []
    cat_scores = {c: [] for c in ("weapon", "smoking_drugs", "nudity", "gore")}
    clip_ctx, frame_rows = [], []

    def flush(batch_t, batch_f):
        f = extract_features(batch_f)
        feats.append(f)
        n = len(batch_f)
        nsfw = models["nsfw"].predict(batch_f) if "nsfw" in models else np.zeros(n)
        wdets = models["weapons"].detect(batch_f, conf=0.15) if "weapons" in models else [[] for _ in range(n)]
        if "smoking" in models:
            psmoke, sdets = models["smoking"].predict(batch_f, f)
        else:
            psmoke, sdets = np.zeros(n), [[] for _ in range(n)]
        ctx = models["clip"].predict(batch_f) if "clip" in models else [{} for _ in range(n)]
        for i, t in enumerate(batch_t):
            pw = max((d["confidence"] for d in wdets[i]), default=0.0)
            cat_scores["weapon"].append(pw)
            cat_scores["smoking_drugs"].append(float(psmoke[i]))
            cat_scores["nudity"].append(float(nsfw[i]))
            cat_scores["gore"].append(float(ctx[i].get("gore", 0.0)))
            clip_ctx.append(ctx[i])
            rows = [("weapon", d) for d in wdets[i] if d["confidence"] >= thr["weapon"]]
            rows += [("smoking_drugs", d) for d in sdets[i] if d["confidence"] >= 0.25]
            if nsfw[i] >= thr["nudity"] and "nudenet" in models:
                rows += [("nudity", d) for d in models["nudenet"].boxes(batch_f[i])]
            for cat, d in rows:
                frame_rows.append({"clip_id": out_dir.name, "frame_time": t, "category": cat, "label": d["label"],
                                   "bounding_box": d["bbox"], "confidence": d["confidence"]})

    bt, bf = [], []
    for t, frame in sample_frames(video, fps=fps):
        times.append(t)
        hashes.append(average_hash(frame))
        small = frame if frame.shape[1] <= 320 else cv2.resize(frame, (320, int(frame.shape[0] * 320 / frame.shape[1])))
        cv2.imwrite(str(frames_dir / f"{t:09.3f}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        bt.append(t)
        bf.append(frame)
        if len(bf) == BATCH:
            flush(bt, bf)
            bt, bf = [], []
            if progress:
                progress(t)
    if bf:
        flush(bt, bf)

    times_a = np.array(times)
    feats_a = np.concatenate(feats) if feats else np.zeros((0, 960))
    scores = {"violence": violence_per_second(feats_a)}
    scores.update({c: np.array(v) for c, v in cat_scores.items()})
    raw_scores = {}
    if "clip" not in models:
        scores.pop("gore")
    elif (MODELS_DIR / "fusion.json").exists():
        # CLIP context fusion (validated in src/training/eval_fusion.py): removes the domain-shift false alarms of
        # the RLVS / smoking models on animated or stylised footage
        fusion = load_json(MODELS_DIR / "fusion.json")
        for cat, cfg in fusion.items():
            rel = np.array([c.get(cat, 0.0) / max(c.get(cat, 0.0) + c.get("safe", 0.0), 1e-6) for c in clip_ctx])
            raw_scores[cat] = scores[cat]
            scores[cat] = cfg["w"] * scores[cat] + (1 - cfg["w"]) * rel
            thr[cat] = cfg["threshold"]

    step = 1.0 / fps
    segments = []
    for cat, arr in scores.items():
        for seg in merge_segments(times_a, arr, thr[cat], step):
            ctx = clip_ctx[int(np.argmin(np.abs(times_a - seg["peak_time"])))] if clip_ctx else {}
            seg.update({"category": cat, "source": "vision", "detector": DETECTOR_NAMES[cat],
                        "keyframe": _keep_keyframe(frames_dir / f"{seg['peak_time']:09.3f}.jpg", out_dir),
                        "clip_context": {k: round(v, 3) for k, v in ctx.items() if k != "top_label"},
                        "clip_top_label": ctx.get("top_label")})
            if cat == "nudity":
                seg["nudenet_boxes"] = sum(1 for r in frame_rows if r["category"] == "nudity"
                                           and seg["start"] <= r["frame_time"] < seg["end"])
            if scenes:
                sc = next(((a, b) for a, b in scenes if a <= seg["peak_time"] < b), None)
                if sc:
                    seg["scene_start"], seg["scene_end"] = round(sc[0], 2), round(sc[1], 2)
            segments.append(seg)
    segments.sort(key=lambda s: s["start"])
    log.info("vision agent: %d frames, %d flagged segments", len(times), len(segments))
    return {"frame_times": times_a.tolist(), "scores": {k: np.round(v, 4).tolist() for k, v in scores.items()},
            "thresholds": {k: thr[k] for k in scores}, "raw_scores": {k: np.round(v, 4).tolist() for k, v in raw_scores.items()},
            "fusion_applied": sorted(raw_scores), "segments": segments, "frame_detections": frame_rows,
            "frame_hashes": [str(h) for h in hashes], "models_used": sorted(models)}


DETECTOR_NAMES = {
    "violence": "MobileNetV3+BiLSTM (RLVS)", "weapon": "YOLO11n weapons", "smoking_drugs": "YOLO26s cigarette + MobileNet LR",
    "nudity": "Marqo NSFW ViT (+NudeNet boxes)", "gore": "CLIP zero-shot",
}
