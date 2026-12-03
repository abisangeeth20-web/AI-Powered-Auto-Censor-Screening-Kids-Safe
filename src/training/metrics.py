"""Metric + figure helpers shared by all training scripts."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from src.config import FIGURES_DIR


def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "n": int(len(y_true)),
    }
    if len(np.unique(y_true)) == 2 and len(np.unique(y_prob)) > 2:
        out["roc_auc"] = roc_auc_score(y_true, y_prob)
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def best_threshold(y_true, y_prob) -> float:
    """Threshold that maximises F1 on validation data."""
    grid = np.linspace(0.1, 0.9, 81)
    scores = [f1_score(y_true, (np.asarray(y_prob) >= t).astype(int), zero_division=0) for t in grid]
    return float(round(grid[int(np.argmax(scores))], 3))


def plot_confusion(cm, labels, title: str, fname: str):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / fname, dpi=120)
    plt.close(fig)


def plot_roc(curves: dict, title: str, fname: str):
    """curves: name -> (y_true, y_prob)"""
    fig, ax = plt.subplots(figsize=(4.8, 4))
    for name, (y, p) in curves.items():
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / fname, dpi=120)
    plt.close(fig)


def plot_bars(df, x: str, ys: list[str], title: str, fname: str):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.8 / len(ys)
    idx = np.arange(len(df))
    for i, y in enumerate(ys):
        ax.bar(idx + i * w, df[y], width=w, label=y)
    ax.set_xticks(idx + w * (len(ys) - 1) / 2, df[x], rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / fname, dpi=120)
    plt.close(fig)
