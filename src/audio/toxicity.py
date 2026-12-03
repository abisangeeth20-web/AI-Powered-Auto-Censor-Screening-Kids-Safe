"""Toxicity classifier used at inference time.

Loads whichever model ``train_toxicity`` selected as best (metadata in
models/toxicity/metadata.json): either the fine-tuned XLM-R transformer or the
TF-IDF + Logistic Regression pipeline. The final score is a hybrid with the
custom word list: score = max(model_prob, lexicon_score).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from src.audio.profanity import lexicon_score
from src.audio.text_clean import clean_text
from src.config import MODELS_DIR
from src.utils import get_logger, load_json

log = get_logger(__name__)
TOX_DIR = MODELS_DIR / "toxicity"


class ToxicityModel:
    def __init__(self, kind: str, path: Path, name: str):
        self.kind, self.name = kind, name
        if kind == "transformer":
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(path)
            self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        else:
            self.pipe = joblib.load(path)

    def predict_proba(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        clean = [clean_text(t) for t in texts]
        if self.kind != "transformer":
            return self.pipe.predict_proba(clean)[:, 1]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(clean), batch_size):
                enc = self.tok(clean[i:i + batch_size], padding=True, truncation=True,
                               max_length=96, return_tensors="pt")
                logits = self.model(**enc).logits
                out.append(self.torch.softmax(logits, -1)[:, 1].numpy())
        return np.concatenate(out) if out else np.zeros(0)


@lru_cache(maxsize=1)
def load_toxicity_model(prefer_light: bool = False) -> ToxicityModel | None:
    """Best model from metadata; ``prefer_light`` forces the small TF-IDF model (cloud)."""
    meta_path = TOX_DIR / "metadata.json"
    if not meta_path.exists():
        log.warning("No toxicity model trained yet - lexicon only")
        return None
    meta = load_json(meta_path)
    best = meta.get("deployed_model", "tfidf_logreg")
    tr_dir = TOX_DIR / "xlmr"
    if best == "xlmr_finetuned" and not prefer_light and tr_dir.exists():
        return ToxicityModel("transformer", tr_dir, "xlmr_finetuned")
    light = TOX_DIR / "tfidf_logreg.joblib"
    return ToxicityModel("sklearn", light, "tfidf_logreg") if light.exists() else None


def hybrid_threshold(prefer_light: bool = False, default: float = 0.5) -> float:
    """decision threshold (tuned on validation F1) of the hybrid model+lexicon for the model actually loaded"""
    model = load_toxicity_model(prefer_light)
    try:
        meta = load_json(TOX_DIR / "metadata.json")
        return float(meta["hybrid_thresholds"][model.name]) if model else 0.7
    except Exception:
        return default


def score_texts(texts: list[str], prefer_light: bool = False) -> list[dict]:
    """Hybrid score for each text: model probability and lexicon score."""
    model = load_toxicity_model(prefer_light)
    probs = model.predict_proba(texts) if (model and texts) else np.zeros(len(texts))
    res = []
    for t, p in zip(texts, probs):
        lex = lexicon_score(t)
        res.append({"text": t, "model_prob": float(p), "lexicon": lex, "score": float(max(p, lex))})
    return res
