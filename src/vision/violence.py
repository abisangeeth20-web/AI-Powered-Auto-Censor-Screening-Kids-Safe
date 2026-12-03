"""Violence classifier: MobileNetV3 frame features -> LSTM over a short window.

Training (src/training/train_violence.py) uses RLVS clips sampled at 1 fps;
at inference we slide a WINDOW-second window (stride 1 s) over the movie's
1 fps frame features and assign each second the max window probability.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from torch import nn

from src.config import MODELS_DIR
from src.utils import load_json

WINDOW = 5
VIOLENCE_DIR = MODELS_DIR / "violence"


class LSTMClassifier(nn.Module):
    def __init__(self, in_dim: int = 960, hidden: int = 128, layers: int = 1, dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(dropout), nn.Linear(in_dim, 256), nn.ReLU())
        self.lstm = nn.LSTM(256, hidden, num_layers=layers, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 2, 1))

    def forward(self, x, lengths):
        h = self.proj(x)
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        mask = (torch.arange(out.shape[1])[None, :] < lengths[:, None]).unsqueeze(-1)
        pooled = (out * mask).sum(1) / lengths[:, None]          # masked mean over time
        return self.head(pooled).squeeze(-1)


@lru_cache(maxsize=1)
def load_violence_model():
    meta = load_json(VIOLENCE_DIR / "metadata.json")
    model = LSTMClassifier(**meta["arch"])
    model.load_state_dict(torch.load(VIOLENCE_DIR / "lstm.pt", map_location="cpu"))
    return model.eval(), float(meta["threshold"])


@torch.no_grad()
def violence_per_second(features: np.ndarray) -> np.ndarray:
    """features: (T, 960) one row per second -> (T,) violence probability."""
    model, _ = load_violence_model()
    T = len(features)
    if T == 0:
        return np.zeros(0)
    x = torch.tensor(features.astype(np.float32))
    starts = list(range(0, max(1, T - WINDOW + 1)))
    wins = [x[s:s + WINDOW] for s in starts]
    lengths = torch.tensor([len(w) for w in wins])
    batch = nn.utils.rnn.pad_sequence(wins, batch_first=True)
    probs = torch.sigmoid(model(batch, lengths)).numpy()
    per_sec = np.zeros(T)
    for s, p in zip(starts, probs):
        per_sec[s:s + WINDOW] = np.maximum(per_sec[s:s + WINDOW], p)
    return per_sec
