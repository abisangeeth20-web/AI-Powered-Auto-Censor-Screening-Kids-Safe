"""Detector + CLIP context fusion (fixes domain shift found on animated films).

Problem found during system testing: the RLVS-trained violence model has only seen real-life footage and scores
almost every frame of a cartoon (Big Buck Bunny) as violent (median 0.97). The spec's CLIP "context check" is used
as a second opinion:

    clip_rel(cat) = p_CLIP(cat) / (p_CLIP(cat) + p_CLIP(safe))
    fused         = w * detector + (1 - w) * clip_rel(cat)

w and the threshold are chosen on the VALIDATION split (max F1, with w=1 meaning 'no fusion'); test metrics and the
false-alarm rate on cartoon footage (Big Buck Bunny, no violence / smoking) are reported.
"""
from __future__ import annotations

import io

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from src.config import MODELS_DIR, RAW_DIR, REPORTS_DIR, SAMPLES_DIR
from src.preprocessing.media import sample_frames
from src.training.metrics import best_threshold, binary_metrics
from src.training.train_violence import load_sequences
from src.utils import get_logger, load_json, save_json
from src.vision.backbone import extract_features
from src.vision.detectors import ClipContext
from src.vision.violence import LSTMClassifier, violence_per_second

log = get_logger(__name__)
W_GRID = [1.0, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]


def clip_rel(ctx: dict, cat: str) -> float:
    return ctx.get(cat, 0.0) / max(ctx.get(cat, 0.0) + ctx.get("safe", 0.0), 1e-6)


def lstm_clip_probs(items):
    meta = load_json(MODELS_DIR / "violence" / "metadata.json")
    m = LSTMClassifier(**meta["arch"])
    m.load_state_dict(torch.load(MODELS_DIR / "violence" / "lstm.pt", map_location="cpu"))
    m.eval()
    out = []
    with torch.no_grad():
        for it in items:
            x = torch.tensor(it["x"][:32]).unsqueeze(0)
            out.append(float(torch.sigmoid(m(x, torch.tensor([len(x[0])])))))
    return np.array(out)


def rlvs_clip(split: str, clip: ClipContext) -> dict:
    per_vid = {}
    for f in sorted((RAW_DIR / "rlvs").glob(f"{split}-*.parquet")):
        for rb in pq.ParquetFile(f).iter_batches(batch_size=32, columns=["video_id", "image"]):
            df = rb.to_pandas()
            frames = [cv2.cvtColor(np.array(Image.open(io.BytesIO(x["bytes"])).convert("RGB")), cv2.COLOR_RGB2BGR)
                      for x in df.image]
            for vid, ctx in zip(df.video_id, clip.predict(frames)):
                per_vid.setdefault(vid, []).append(clip_rel(ctx, "violence"))
    return {v: float(np.mean(p)) for v, p in per_vid.items()}


def precision_threshold(y, p, min_precision):
    """lowest threshold whose validation precision >= min_precision (movies have a low base rate of smoking)"""
    from sklearn.metrics import precision_score

    for t in np.linspace(0.1, 0.95, 86):
        pred = (p >= t).astype(int)
        if pred.sum() >= 5 and precision_score(y, pred) >= min_precision:
            return float(round(t, 3))
    return 0.95


def choose(y_val, det_val, clip_val, min_precision=None):
    best = None
    for w in W_GRID:
        fused = w * det_val + (1 - w) * clip_val
        thr = precision_threshold(y_val, fused, min_precision) if min_precision else best_threshold(y_val, fused)
        f1 = binary_metrics(y_val, fused, thr)["f1"]
        if best is None or f1 > best[0] + 0.005 or (abs(f1 - best[0]) <= 0.005 and w < best[1]):
            best = (f1, w, thr)
    return best


def cartoon_false_alarm(clip: ClipContext, w_v, thr_v, w_s, thr_s):
    """seconds of Big Buck Bunny (3 min, no violence / smoking) flagged before vs after fusion"""
    from src.vision.detectors import SmokingDetector

    frames = [f for _, f in sample_frames(SAMPLES_DIR / "big_buck_bunny_3min.mp4", fps=1.0)]
    feats = extract_features(frames)
    v = violence_per_second(feats)
    ctx = []
    for i in range(0, len(frames), 16):
        ctx += clip.predict(frames[i:i + 16])
    cv = np.array([clip_rel(c, "violence") for c in ctx])
    sm = SmokingDetector()
    ps = np.concatenate([sm.predict(frames[i:i + 16], feats[i:i + 16])[0] for i in range(0, len(frames), 16)])
    cs = np.array([clip_rel(c, "smoking_drugs") for c in ctx])
    vmeta = load_json(MODELS_DIR / "violence" / "metadata.json")
    smeta = load_json(MODELS_DIR / "smoking" / "metadata.json")
    return {
        "seconds": len(frames),
        "violence_flagged_before": float((v >= vmeta["threshold"]).mean()),
        "violence_flagged_after": float((w_v * v + (1 - w_v) * cv >= thr_v).mean()),
        "smoking_flagged_before": float((ps >= smeta["threshold"]).mean()),
        "smoking_flagged_after": float((w_s * ps + (1 - w_s) * cs >= thr_s).mean()),
    }


def main(smoking_only: bool = False):
    clip = ClipContext()
    if smoking_only:
        prev = load_json(REPORTS_DIR / "metrics" / "clip_fusion.json")
        res = {"violence": prev["violence"]}
        w_v, thr_v = prev["violence"]["w"], prev["violence"]["threshold"]
        return _smoking(clip, res, w_v, thr_v)
    # ---------------- violence (RLVS, per clip)
    seqs = load_sequences()
    val = [it for it in seqs["validation"] if it["aug"] == "orig"]
    test = [it for it in seqs["test"] if it["aug"] == "orig"]
    yv, yt = np.array([i["label"] for i in val]), np.array([i["label"] for i in test])
    dv, dt = lstm_clip_probs(val), lstm_clip_probs(test)
    cvv, cvt = rlvs_clip("validation", clip), rlvs_clip("test", clip)
    cv_val = np.array([cvv[i["vid"]] for i in val])
    cv_test = np.array([cvt[i["vid"]] for i in test])
    f1, w_v, thr_v = choose(yv, dv, cv_val)
    res = {"violence": {"w": w_v, "threshold": thr_v,
                        "test_lstm_only": binary_metrics(yt, dt, load_json(MODELS_DIR / "violence" / "metadata.json")["threshold"]),
                        "test_clip_only": binary_metrics(yt, cv_test, best_threshold(yv, cv_val)),
                        "test_fused": binary_metrics(yt, w_v * dt + (1 - w_v) * cv_test, thr_v)}}
    log.info("violence fusion w=%.1f thr=%.2f test %s", w_v, thr_v, res["violence"]["test_fused"])

    return _smoking(clip, res, w_v, thr_v)


def _smoking(clip, res, w_v, thr_v):
    # ---------------- smoking (image set)
    from src.training.eval_smoking import listing, load
    from src.vision.detectors import SmokingDetector

    sm = SmokingDetector()
    tr = listing("train")
    sval = tr.sample(frac=0.15, random_state=42)
    stest = listing("test")

    def smoke_scores(df):
        imgs = load(df.path.tolist())
        frames = [cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR) for im in imgs]
        det, cl = [], []
        for i in range(0, len(frames), 16):
            fb = frames[i:i + 16]
            det.append(sm.predict(fb, extract_features(fb))[0])
            cl += [clip_rel(c, "smoking_drugs") for c in clip.predict(fb)]
        return np.concatenate(det), np.array(cl)

    sdv, scv = smoke_scores(sval)
    sdt, sct = smoke_scores(stest)
    f1s, w_s, thr_s = choose(sval.label.values, sdv, scv, min_precision=0.95)
    res["smoking"] = {"w": w_s, "threshold": thr_s, "threshold_rule": "lowest threshold with validation precision >= 0.95",
                      "test_detector_only": binary_metrics(stest.label, sdt, load_json(MODELS_DIR / "smoking" / "metadata.json")["threshold"]),
                      "test_clip_only": binary_metrics(stest.label, sct, best_threshold(sval.label, scv)),
                      "test_fused": binary_metrics(stest.label, w_s * sdt + (1 - w_s) * sct, thr_s)}
    log.info("smoking fusion w=%.1f thr=%.2f test %s", w_s, thr_s, res["smoking"]["test_fused"])
    res["cartoon_false_alarm"] = cartoon_false_alarm(clip, w_v, thr_v, w_s, thr_s)
    log.info("cartoon: %s", res["cartoon_false_alarm"])
    save_json(res, REPORTS_DIR / "metrics" / "clip_fusion.json")
    save_json({"violence": {"w": w_v, "threshold": thr_v}, "smoking_drugs": {"w": w_s, "threshold": thr_s}},
              MODELS_DIR / "fusion.json")
    return res


if __name__ == "__main__":
    import sys

    main(smoking_only="--smoking-only" in sys.argv)
