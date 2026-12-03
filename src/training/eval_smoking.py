"""Smoking detection: evaluate on an independent labelled image set
(ccclllwww/smoking_img_final: smoking / not_smoking, image-level labels).

  1. yolo26s_cigarette_pretrained - basant18/Smoking-detection-YOLO26s (bbox detector, no training by us);
                                    image prob = max cigarette box confidence
  2. mobilenet_logreg             - MobileNetV3 features + Logistic Regression trained on the train split
  3. ensemble_mean                - mean of 1 and 2 (deployed for frame screening)

The dataset has no boxes, so detection mAP cannot be computed here; we report
image-level Precision / Recall / F1 / ROC-AUC (the decision the pipeline makes).
"""
from __future__ import annotations

import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression

from src.config import MODELS_DIR, RANDOM_STATE, RAW_DIR, REPORTS_DIR
from src.training.metrics import best_threshold, binary_metrics, plot_bars, plot_confusion, plot_roc
from src.utils import get_logger, save_json
from src.vision.backbone import extract_features

log = get_logger(__name__)
ROOT = RAW_DIR / "smoking_img" / "images"
OUT = MODELS_DIR / "smoking"
OUT.mkdir(parents=True, exist_ok=True)


def listing(split):
    rows = [(p, int(cls == "smoking")) for cls in ("smoking", "not_smoking") for p in (ROOT / split / cls).glob("*")
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    return pd.DataFrame(rows, columns=["path", "label"])


def load(paths):
    out = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        im.thumbnail((640, 640))
        out.append(im)
    return out


def yolo_probs(paths):
    from ultralytics import YOLO

    from src.vision.detectors import smoking_weights

    m = YOLO(str(smoking_weights()))
    probs = []
    for i in range(0, len(paths), 16):
        for r in m.predict(load(paths[i:i + 16]), imgsz=480, conf=0.05, device="cpu", verbose=False):
            probs.append(float(r.boxes.conf.max()) if len(r.boxes) else 0.0)
    return np.array(probs)


def main():
    random.seed(RANDOM_STATE)
    train, test = listing("train"), listing("test")
    # hold out 15% of train as validation for threshold selection
    val = train.sample(frac=0.15, random_state=RANDOM_STATE)
    train = train.drop(val.index)
    log.info("smoking images train=%d val=%d test=%d", len(train), len(val), len(test))

    feats = {n: extract_features(load(d.path.tolist())) .astype(np.float32) for n, d in (("train", train), ("val", val), ("test", test))}
    best = None
    for C in (0.01, 0.1, 1.0):
        lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(feats["train"], train.label)
        f1 = binary_metrics(val.label, lr.predict_proba(feats["val"])[:, 1])["f1"]
        if best is None or f1 > best[0]:
            best = (f1, C, lr)
    lr = best[2]
    joblib.dump(lr, OUT / "smoking_mobilenet_logreg.joblib", compress=3)
    p = {"mobilenet_logreg": (lr.predict_proba(feats["val"])[:, 1], lr.predict_proba(feats["test"])[:, 1]),
         "yolo26s_cigarette_pretrained": (yolo_probs(val.path.tolist()), yolo_probs(test.path.tolist()))}
    p["ensemble_mean"] = tuple((a + b) / 2 for a, b in zip(p["mobilenet_logreg"], p["yolo26s_cigarette_pretrained"]))

    rows, results = [], {}
    for name, (pv, pt) in p.items():
        thr = best_threshold(val.label, pv)
        r = {"model": name, "threshold": thr, "val": binary_metrics(val.label, pv, thr), "test": binary_metrics(test.label, pt, thr)}
        results[name] = r
        save_json(r, REPORTS_DIR / "metrics" / f"smoking_{name}.json")
        rows.append({"model": name, **{f"test_{k}": r["test"].get(k) for k in ("accuracy", "precision", "recall", "f1", "roc_auc")},
                     "threshold": thr})
    table = pd.DataFrame(rows).sort_values("test_f1", ascending=False)
    table.to_csv(REPORTS_DIR / "smoking_model_comparison.csv", index=False)
    plot_bars(table, "model", ["test_precision", "test_recall", "test_f1"], "Smoking detection - image level (test)", "smoking_comparison.png")
    plot_roc({n: (test.label.values, v[1]) for n, v in p.items()}, "Smoking ROC (test)", "smoking_roc.png")
    plot_confusion(results["ensemble_mean"]["test"]["confusion_matrix"], ["no smoking", "smoking"], "Smoking ensemble (test)", "smoking_confusion.png")
    save_json({"deployed": "ensemble_mean", "threshold": results["ensemble_mean"]["threshold"],
               "yolo_weights": "models/pretrained/smoking_yolo26s.pt (basant18/Smoking-detection-YOLO26s)",
               "logreg_C": best[1]}, OUT / "metadata.json")
    log.info("\n%s", table.to_string(index=False))


if __name__ == "__main__":
    main()
