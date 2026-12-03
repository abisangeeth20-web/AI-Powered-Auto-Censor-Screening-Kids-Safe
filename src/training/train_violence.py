"""Train + compare violence classifiers on RLVS (spec: Accuracy, F1, ROC-AUC).

All models are evaluated per *video clip* on the RLVS test split.
  1. vit_pretrained          - jaranohaal/vit-base-violence-detection (no training), mean over frames
  2. meanpool_logreg         - MobileNetV3 features, mean over frames, Logistic Regression (C tuned)
  3. meanpool_mlp            - same features, sklearn MLP
  4. mobilenet_lstm          - MobileNetV3 + BiLSTM over the frame sequence (spec model, deployed)
VideoMAE fine-tuning is documented as GPU future work (too slow on this CPU-only machine).
"""
from __future__ import annotations

import io
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from torch import nn

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE, RAW_DIR, REPORTS_DIR
from src.training.metrics import best_threshold, binary_metrics, plot_bars, plot_confusion, plot_roc
from src.utils import get_logger, save_json
from src.vision.violence import LSTMClassifier, WINDOW

log = get_logger(__name__)
OUT = MODELS_DIR / "violence"
OUT.mkdir(parents=True, exist_ok=True)
METRICS = REPORTS_DIR / "metrics"
METRICS.mkdir(parents=True, exist_ok=True)


def load_sequences():
    d = np.load(PROCESSED_DIR / "rlvs_features.npz", allow_pickle=False)
    df = pd.DataFrame({"video_id": d["video_id"], "label": d["label"], "split": d["split"],
                       "frame_id": d["frame_id"], "aug": d["aug"], "row": np.arange(len(d["label"]))})
    X = d["X"].astype(np.float32)
    seqs = {}
    for (vid, aug, split), g in df.groupby(["video_id", "aug", "split"]):
        g = g.sort_values("frame_id")
        seqs.setdefault(split, []).append({"vid": vid, "aug": aug, "label": int(g.label.iloc[0]), "x": X[g.row.values]})
    return seqs


def video_level(items):
    """mean-pooled features for original (non-augmented) + augmented items"""
    return np.stack([it["x"].mean(0) for it in items]), np.array([it["label"] for it in items])


def evaluate(name, yv, pv, yt, pt, extra=None):
    thr = best_threshold(yv, pv)
    res = {"model": name, "threshold": thr, "val": binary_metrics(yv, pv, thr), "test": binary_metrics(yt, pt, thr)}
    res.update(extra or {})
    save_json(res, METRICS / f"violence_{name}.json")
    np.save(METRICS / f"violence_{name}_testprob.npy", pt)
    log.info("%-18s thr=%.2f val F1=%.3f | test Acc=%.3f F1=%.3f AUC=%s", name, thr, res["val"]["f1"],
             res["test"]["accuracy"], res["test"]["f1"], res["test"].get("roc_auc"))
    return res


def train_lstm(train, val, epochs=25, lr=1e-3, bs=32):
    torch.manual_seed(RANDOM_STATE)
    random.seed(RANDOM_STATE)
    arch = {"in_dim": 960, "hidden": 128, "layers": 1, "dropout": 0.3}
    model = LSTMClassifier(**arch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss()

    def make_batch(items, crop):
        xs, ys = [], []
        for it in items:
            x = it["x"]
            if crop and len(x) > WINDOW:                 # random WINDOW-second crop (matches inference)
                s = random.randint(0, len(x) - WINDOW)
                x = x[s:s + WINDOW]
            elif not crop and len(x) > 32:
                x = x[:32]
            xs.append(torch.tensor(x))
            ys.append(it["label"])
        lengths = torch.tensor([len(x) for x in xs])
        return nn.utils.rnn.pad_sequence(xs, batch_first=True), lengths, torch.tensor(ys, dtype=torch.float32)

    @torch.no_grad()
    def predict(items):
        model.eval()
        out = []
        for i in range(0, len(items), 128):
            x, l, _ = make_batch(items[i:i + 128], crop=False)
            out.append(torch.sigmoid(model(x, l)).numpy())
        model.train()
        return np.concatenate(out)

    best, history = (-1, None), []
    yv = np.array([it["label"] for it in val])
    for ep in range(epochs):
        random.shuffle(train)
        losses = []
        for i in range(0, len(train), bs):
            x, l, y = make_batch(train[i:i + bs], crop=True)
            loss = lossf(model(x, l), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        pv = predict(val)
        f1 = binary_metrics(yv, pv)["f1"]
        auc = binary_metrics(yv, pv).get("roc_auc", 0)
        history.append({"epoch": ep + 1, "train_loss": round(float(np.mean(losses)), 4), "val_f1": f1, "val_auc": auc})
        log.info("lstm epoch %d loss=%.4f val F1=%.3f AUC=%.3f", ep + 1, np.mean(losses), f1, auc)
        if auc > best[0]:
            best = (auc, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    return model, arch, predict, history


def vit_pretrained(split_name: str) -> dict:
    """frame-level pretrained ViT -> mean prob per video.
    NOTE: this checkpoint was fine-tuned on the *whole* RLVS dataset with its own split, so some of our test clips
    were probably in its training data -> its score here is optimistic (leakage), shown for reference only."""
    import pyarrow.parquet as pq
    from PIL import Image
    from transformers import ViTForImageClassification, ViTImageProcessor

    name = "jaranohaal/vit-base-violence-detection"
    model = ViTForImageClassification.from_pretrained(name).eval()
    proc = ViTImageProcessor.from_pretrained(name)
    probs = {}
    for f in sorted((RAW_DIR / "rlvs").glob(f"{split_name}-*.parquet")):
        for rb in pq.ParquetFile(f).iter_batches(batch_size=32, columns=["video_id", "image"]):
            df = rb.to_pandas()
            imgs = [Image.open(io.BytesIO(x["bytes"])).convert("RGB") for x in df.image]
            with torch.no_grad():
                p = torch.softmax(model(**proc(images=imgs, return_tensors="pt")).logits, -1)[:, 1].numpy()
            for vid, pv in zip(df.video_id, p):
                probs.setdefault(vid, []).append(float(pv))
    return {v: float(np.mean(p)) for v, p in probs.items()}


def summarise(yt):
    rows, curves, results = [], {}, {}
    for n in ("vit_pretrained", "meanpool_logreg", "meanpool_mlp", "mobilenet_lstm"):
        p = METRICS / f"violence_{n}.json"
        if p.exists():
            import json as _json
            results[n] = _json.loads(p.read_text())
    for n, r in results.items():
        rows.append({"model": n, **{f"test_{k}": r["test"].get(k) for k in ("accuracy", "precision", "recall", "f1", "roc_auc")},
                     "val_f1": r["val"]["f1"], "threshold": r["threshold"],
                     "note": "pretrained on full RLVS - possible test leakage" if n == "vit_pretrained" else ""})
        curves[n] = (yt, np.load(METRICS / f"violence_{n}_testprob.npy"))
    table = pd.DataFrame(rows).sort_values("test_f1", ascending=False)
    table.to_csv(REPORTS_DIR / "violence_model_comparison.csv", index=False)
    plot_bars(table, "model", ["test_accuracy", "test_f1", "test_roc_auc"], "Violence models - RLVS test (per clip)", "violence_comparison.png")
    plot_roc(curves, "Violence ROC (RLVS test)", "violence_roc.png")
    plot_confusion(results["mobilenet_lstm"]["test"]["confusion_matrix"], ["non-violent", "violent"],
                   "MobileNetV3+LSTM (RLVS test)", "violence_confusion.png")
    log.info("\n%s", table.to_string(index=False))


def main(skip_vit: bool = False):
    t0 = time.time()
    seqs = load_sequences()
    orig = {s: [it for it in seqs[s] if it["aug"] == "orig"] for s in seqs}
    train_all, val, test = seqs["train"], orig["validation"], orig["test"]
    yv = np.array([it["label"] for it in val])
    yt = np.array([it["label"] for it in test])
    results = {}

    Xtr, ytr = video_level(train_all)
    Xv, _ = video_level(val)
    Xt, _ = video_level(test)
    best = None
    for C in (0.01, 0.1, 1.0):
        lr = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr)
        f1 = binary_metrics(yv, lr.predict_proba(Xv)[:, 1])["f1"]
        if best is None or f1 > best[0]:
            best = (f1, C, lr)
    results["meanpool_logreg"] = evaluate("meanpool_logreg", yv, best[2].predict_proba(Xv)[:, 1], yt,
                                          best[2].predict_proba(Xt)[:, 1], {"best_params": {"C": best[1]}})
    mlp = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, max_iter=300, early_stopping=True,
                        random_state=RANDOM_STATE).fit(Xtr, ytr)
    results["meanpool_mlp"] = evaluate("meanpool_mlp", yv, mlp.predict_proba(Xv)[:, 1], yt, mlp.predict_proba(Xt)[:, 1])

    model, arch, predict, history = train_lstm(list(train_all), val)
    pv, pt = predict(val), predict(test)
    results["mobilenet_lstm"] = evaluate("mobilenet_lstm", yv, pv, yt, pt, {"history": history})
    torch.save(model.state_dict(), OUT / "lstm.pt")
    save_json({"arch": arch, "threshold": results["mobilenet_lstm"]["threshold"], "window_sec": WINDOW,
               "backbone": "torchvision mobilenet_v3_large IMAGENET1K_V2 (frozen)", "fps": 1,
               "train_data": "RLVS (1 fps frames, flip + brightness augmentation)"}, OUT / "metadata.json")

    if not skip_vit:
        run_vit(val, test, yv, yt)
    summarise(yt)
    log.info("total %.1f min", (time.time() - t0) / 60)


def run_vit(val, test, yv, yt):
    vv, vt = vit_pretrained("validation"), vit_pretrained("test")
    evaluate("vit_pretrained", yv, np.array([vv[it["vid"]] for it in val]), yt, np.array([vt[it["vid"]] for it in test]),
             {"note": "fine-tuned on full RLVS by its author - likely overlaps our test split (leakage)"})


if __name__ == "__main__":
    import sys

    if "--vit-only" in sys.argv:
        seqs = load_sequences()
        val = [it for it in seqs["validation"] if it["aug"] == "orig"]
        test = [it for it in seqs["test"] if it["aug"] == "orig"]
        yv, yt = np.array([it["label"] for it in val]), np.array([it["label"] for it in test])
        run_vit(val, test, yv, yt)
        summarise(yt)
    else:
        main(skip_vit="--skip-vit" in sys.argv)
