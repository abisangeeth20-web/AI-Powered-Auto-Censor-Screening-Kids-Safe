"""Train + compare toxicity classifiers (spec metrics: Precision, Recall, F1).

Models compared
  1. lexicon_only        - custom multilingual word list (rule baseline)
  2. tfidf_logreg        - word 1-2 + char 2-5 TF-IDF, Logistic Regression (C tuned on val)
  3. tfidf_linsvm        - same features, calibrated Linear SVM (C tuned on val)
  4. toxic_bert_pretrained - unitary/toxic-bert (Detoxify) zero-shot, no training
  5. xlmr_finetuned      - XLM-RoBERTa-base, top 4 layers fine-tuned (CPU budget)
  + hybrid               - best model OR lexicon (what the Audio Agent uses)

Run:  python -m src.training.train_toxicity [--skip-transformer] [--only-transformer]
"""
from __future__ import annotations

import argparse
import math
import random
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.audio.profanity import lexicon_score
from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR
from src.training.metrics import best_threshold, binary_metrics, plot_bars, plot_confusion, plot_roc
from src.utils import get_logger, load_json, save_json

log = get_logger(__name__)
TOX_DIR = MODELS_DIR / "toxicity"
TOX_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR = REPORTS_DIR / "metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def load_splits():
    return [pd.read_csv(PROCESSED_DIR / f"toxicity_{s}.csv").fillna({"clean": ""}) for s in ("train", "val", "test")]


def features():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60_000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=120_000,
                                 sublinear_tf=True)),
    ])


def evaluate(name, val, test, p_val, p_test, extra=None) -> dict:
    thr = best_threshold(val.label, p_val)
    res = {"model": name, "threshold": thr,
           "val": binary_metrics(val.label, p_val, thr),
           "test": binary_metrics(test.label, p_test, thr),
           "test_by_source": {}}
    for src, idx in test.groupby("source").groups.items():
        res["test_by_source"][src] = binary_metrics(test.label.loc[idx], np.asarray(p_test)[test.index.get_indexer(idx)], thr)
    res.update(extra or {})
    save_json(res, METRICS_DIR / f"toxicity_{name}.json")
    np.save(METRICS_DIR / f"toxicity_{name}_testprob.npy", np.asarray(p_test))
    np.save(METRICS_DIR / f"toxicity_{name}_valprob.npy", np.asarray(p_val))
    log.info("%-24s thr=%.2f  val F1=%.3f  test P=%.3f R=%.3f F1=%.3f", name, thr, res["val"]["f1"],
             res["test"]["precision"], res["test"]["recall"], res["test"]["f1"])
    return res


def run_classical(train, val, test):
    evaluate("lexicon_only", val, test, val.clean.map(lexicon_score).values, test.clean.map(lexicon_score).values)

    best = None
    for C in (0.5, 1.0, 2.0, 4.0, 8.0):
        t0 = time.time()
        pipe = Pipeline([("tfidf", features()),
                         ("clf", LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))])
        pipe.fit(train.clean, train.label)
        f1 = binary_metrics(val.label, pipe.predict_proba(val.clean)[:, 1])["f1"]
        log.info("logreg C=%s val F1=%.4f (%.0fs)", C, f1, time.time() - t0)
        if best is None or f1 > best[0]:
            best = (f1, C, pipe)
    _, C, pipe = best
    joblib.dump(pipe, TOX_DIR / "tfidf_logreg.joblib", compress=("xz", 3))
    evaluate("tfidf_logreg", val, test, pipe.predict_proba(val.clean)[:, 1], pipe.predict_proba(test.clean)[:, 1],
             {"best_params": {"C": C}})

    best = None
    for C in (0.1, 0.3, 1.0):
        svm = Pipeline([("tfidf", features()),
                        ("clf", CalibratedClassifierCV(LinearSVC(C=C, class_weight="balanced"), cv=3))])
        svm.fit(train.clean, train.label)
        f1 = binary_metrics(val.label, svm.predict_proba(val.clean)[:, 1])["f1"]
        log.info("linsvm C=%s val F1=%.4f", C, f1)
        if best is None or f1 > best[0]:
            best = (f1, C, svm)
    _, C, svm = best
    evaluate("tfidf_linsvm", val, test, svm.predict_proba(val.clean)[:, 1], svm.predict_proba(test.clean)[:, 1],
             {"best_params": {"C": C}})


def run_pretrained(val, test):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = "unitary/toxic-bert"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()

    def prob(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                enc = tok(list(texts[i:i + 32]), padding=True, truncation=True, max_length=128, return_tensors="pt")
                # multi-label sigmoid head: 'toxic' is label 0 -> use max over all toxicity heads
                out.append(torch.sigmoid(model(**enc).logits).max(-1).values.numpy())
        return np.concatenate(out)

    evaluate("toxic_bert_pretrained", val, test, prob(val.clean.tolist()), prob(test.clean.tolist()))


def run_transformer(train, val, test, epochs: int = 1, top_layers: int = 4, max_len: int = 96, bs: int = 16):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(RANDOM_STATE)
    random.seed(RANDOM_STATE)
    torch.set_num_threads(4)
    name = "xlm-roberta-base"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
    for p in model.base_model.parameters():
        p.requires_grad = False
    for layer in model.base_model.encoder.layer[-top_layers:]:
        for p in layer.parameters():
            p.requires_grad = True
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=4e-5, weight_decay=0.01)
    steps = epochs * math.ceil(len(train) / bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    def batches(df, shuffle):
        idx = list(range(len(df)))
        if shuffle:
            random.shuffle(idx)
        for i in range(0, len(idx), bs):
            part = df.iloc[idx[i:i + bs]]
            enc = tok(part.clean.tolist(), padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            yield enc, torch.tensor(part.label.values)

    def predict(df):
        model.eval()
        out = []
        with torch.no_grad():
            for enc, _ in batches(df, False):
                out.append(torch.softmax(model(**enc).logits, -1)[:, 1].numpy())
        model.train()
        return np.concatenate(out)

    model.train()
    t0, step, history = time.time(), 0, []
    for ep in range(epochs):
        for enc, y in batches(train, True):
            loss = model(**enc, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(), sched.step(), opt.zero_grad()
            step += 1
            history.append(float(loss))
            if step % 25 == 0:
                log.info("xlmr step %d/%d loss=%.4f (%.0f min)", step, steps, np.mean(history[-25:]),
                         (time.time() - t0) / 60)
    train_min = (time.time() - t0) / 60
    out_dir = TOX_DIR / "xlmr"
    model.half().save_pretrained(out_dir)      # fp16 -> half the size
    tok.save_pretrained(out_dir)
    model.float()
    evaluate("xlmr_finetuned", val, test, predict(val), predict(test),
             {"train_minutes": round(train_min, 1), "epochs": epochs, "trainable_top_layers": top_layers,
              "loss_curve": history[::10]})


def summarise(val, test):
    names = ["lexicon_only", "tfidf_logreg", "tfidf_linsvm", "toxic_bert_pretrained", "xlmr_finetuned"]
    rows, curves = [], {}
    results = {n: load_json(METRICS_DIR / f"toxicity_{n}.json") for n in names
               if (METRICS_DIR / f"toxicity_{n}.json").exists()}
    # deployable = models whose weights are saved (linear SVM is reported for comparison only)
    trainable = {n: r for n, r in results.items() if n in ("tfidf_logreg", "xlmr_finetuned")}
    best = max(trainable, key=lambda n: trainable[n]["val"]["f1"])
    # hybrid = best model OR lexicon (deployed Audio Agent logic)
    pv = np.maximum(np.load(METRICS_DIR / f"toxicity_{best}_valprob.npy"), val.clean.map(lexicon_score).values)
    pt = np.maximum(np.load(METRICS_DIR / f"toxicity_{best}_testprob.npy"), test.clean.map(lexicon_score).values)
    results[f"hybrid_{best}+lexicon"] = evaluate(f"hybrid_{best}+lexicon", val, test, pv, pt)
    hybrid_thr = {best: results[f"hybrid_{best}+lexicon"]["threshold"]}
    if best != "tfidf_logreg":   # the light model used on Streamlit Cloud gets its own tuned hybrid threshold
        lv = np.maximum(np.load(METRICS_DIR / "toxicity_tfidf_logreg_valprob.npy"), val.clean.map(lexicon_score).values)
        lt = np.maximum(np.load(METRICS_DIR / "toxicity_tfidf_logreg_testprob.npy"), test.clean.map(lexicon_score).values)
        results["hybrid_tfidf_logreg+lexicon"] = evaluate("hybrid_tfidf_logreg+lexicon", val, test, lv, lt)
        hybrid_thr["tfidf_logreg"] = results["hybrid_tfidf_logreg+lexicon"]["threshold"]
    for n, r in results.items():
        rows.append({"model": n, **{f"test_{k}": r["test"].get(k) for k in ("precision", "recall", "f1", "roc_auc", "accuracy")},
                     "val_f1": r["val"]["f1"], "threshold": r["threshold"],
                     **{f"f1_{s}": m["f1"] for s, m in r["test_by_source"].items()}})
        if not n.startswith("hybrid_tfidf"):
            curves[n] = (test.label.values, np.load(METRICS_DIR / f"toxicity_{n}_testprob.npy"))
    table = pd.DataFrame(rows).sort_values("val_f1", ascending=False)
    table.to_csv(REPORTS_DIR / "toxicity_model_comparison.csv", index=False)
    plot_bars(table, "model", ["test_precision", "test_recall", "test_f1"], "Toxicity models - test set", "toxicity_comparison.png")
    plot_roc(curves, "Toxicity ROC (test)", "toxicity_roc.png")
    hyb = results[f"hybrid_{best}+lexicon"]
    plot_confusion(hyb["test"]["confusion_matrix"], ["clean", "toxic"], f"Hybrid {best}+lexicon (test)", "toxicity_confusion.png")
    deployed = best
    save_json({"deployed_model": deployed, "light_model": "tfidf_logreg", "threshold": results[best]["threshold"],
               "hybrid_threshold": hyb["threshold"], "hybrid_thresholds": hybrid_thr, "selection": "highest validation F1 among trained models",
               "languages": ["en", "hi", "ta (Tamil script + Tanglish)"]}, TOX_DIR / "metadata.json")
    log.info("\n%s", table.to_string(index=False))
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-transformer", action="store_true")
    ap.add_argument("--only-transformer", action="store_true")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--summary-only", action="store_true", help="re-run lexicon baseline + comparison table only")
    a = ap.parse_args()
    tr, va, te = load_splits()
    if a.summary_only:
        evaluate("lexicon_only", va, te, va.clean.map(lexicon_score).values, te.clean.map(lexicon_score).values)
        summarise(va, te)
        raise SystemExit
    if not a.only_transformer:
        run_classical(tr, va, te)
        run_pretrained(va, te)
    if not a.skip_transformer:
        run_transformer(tr, va, te, epochs=a.epochs)
    summarise(va, te)
