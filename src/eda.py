"""Exploratory data analysis for all training datasets -> reports/figures/eda_*.png
and reports/eda_summary.json (used by reports/EDA_Report.md and the notebook)."""
from __future__ import annotations

import io
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from src.audio.profanity import find_hits, load_lexicon
from src.config import FIGURES_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from src.utils import get_logger, save_json

log = get_logger(__name__)


def text_eda(summary):
    df = pd.concat([pd.read_csv(PROCESSED_DIR / f"toxicity_{s}.csv").assign(split=s) for s in ("train", "val", "test")])
    df["n_words"] = df.clean.astype(str).str.split().str.len()
    df["lex_hit"] = df.clean.astype(str).map(lambda t: len(find_hits(t.split())) > 0)
    g = df.groupby(["source", "label"])
    summary["text"] = {
        "rows_by_split": df.split.value_counts().to_dict(),
        "median_words_by_source": df.groupby("source").n_words.median().to_dict(),
        "lexicon_hit_rate": {f"{s}|{l}": round(v, 3) for (s, l), v in g.lex_hit.mean().items()},
        "toxic_subtypes_jigsaw": Counter(",".join(df[(df.source == "jigsaw_en") & (df.label == 1)].subtype).split(",")).most_common(6),
        "profile": json.loads((PROCESSED_DIR / "toxicity_profile.json").read_text()),
    }
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    ct = df.groupby(["source", "label"]).size().unstack()
    ct.plot.bar(ax=ax[0], color=["#4c9be8", "#d62728"], rot=0)
    ax[0].set_title("Balanced classes per source (all splits)")
    ax[0].legend(["clean", "toxic"])
    for s, c in zip(sorted(df.source.unique()), ["#1f77b4", "#ff7f0e", "#2ca02c"]):
        ax[1].hist(df[df.source == s].n_words.clip(upper=120), bins=40, alpha=.55, label=s, color=c)
    ax[1].set_title("Words per text (clipped at 120)")
    ax[1].legend()
    lh = g.lex_hit.mean().unstack()
    lh.plot.bar(ax=ax[2], color=["#4c9be8", "#d62728"], rot=0)
    ax[2].set_title("Share of texts with a word-list hit")
    ax[2].legend(["clean", "toxic"])
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_text.png", dpi=110)
    plt.close(fig)
    lex = load_lexicon()
    summary["lexicon"] = {"terms": int(len(lex)), "by_language": lex.language.value_counts().to_dict(),
                          "by_severity": lex.severity.value_counts().to_dict()}


def rlvs_eda(summary):
    prof = json.loads((PROCESSED_DIR / "rlvs_profile.json").read_text())
    f = next((RAW_DIR / "rlvs").glob("test-*.parquet"))
    t = pq.read_table(f, columns=["video_id", "label", "frame_id", "image"]).to_pandas()
    lens = t.groupby("video_id").size()
    summary["rlvs"] = {**prof, "frames_per_clip_test": lens.describe().round(2).to_dict()}
    fig, axes = plt.subplots(2, 4, figsize=(12, 5))
    for row, lab in enumerate((1, 0)):
        vids = t[t.label == lab].video_id.unique()[:4]
        for col, v in enumerate(vids):
            r = t[(t.video_id == v) & (t.frame_id == 2)].iloc[0] if ((t.video_id == v) & (t.frame_id == 2)).any() else t[t.video_id == v].iloc[0]
            axes[row, col].imshow(Image.open(io.BytesIO(r.image["bytes"])))
            axes[row, col].set_title(("violent " if lab else "non-violent ") + v.split("_", 1)[1], fontsize=8)
            axes[row, col].axis("off")
    fig.suptitle("RLVS test-split sample frames (1 fps)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_rlvs_samples.png", dpi=100)
    plt.close(fig)


def detection_eda(summary):
    root = PROCESSED_DIR / "weapons_yolo" / "labels"
    names = ["grenade", "knife", "pistol", "rifle"]
    rows = []
    for split in ("train", "val", "test"):
        for p in (root / split).glob("*.txt"):
            lines = [l.split() for l in p.read_text().splitlines() if l.strip()]
            rows += [{"split": split, "cls": names[int(l[0])], "w": float(l[3]), "h": float(l[4])} for l in lines]
            if not lines:
                rows.append({"split": split, "cls": "(no box)", "w": np.nan, "h": np.nan})
    d = pd.DataFrame(rows)
    summary["weapons"] = {"boxes_by_split_class": {f"{s}|{c}": int(n) for (s, c), n in d.groupby(["split", "cls"]).size().items()},
                          "median_box_area": round(float((d.w * d.h).median()), 4)}
    smoke = RAW_DIR / "smoking_img" / "images"
    summary["smoking_images"] = {f"{s}|{c}": len(list((smoke / s / c).glob("*"))) for s in ("train", "test")
                                 for c in ("smoking", "not_smoking")}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    d[d.cls != "(no box)"].groupby(["cls", "split"]).size().unstack().plot.bar(ax=ax[0], rot=0)
    ax[0].set_title("Weapon boxes per class / split")
    ax[1].hist((d.w * d.h).dropna(), bins=40, color="#8c564b")
    ax[1].set_title("Relative box area (w x h)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_weapons.png", dpi=110)
    plt.close(fig)


def main():
    summary = {}
    text_eda(summary)
    rlvs_eda(summary)
    detection_eda(summary)
    save_json(summary, REPORTS_DIR / "eda_summary.json")
    log.info("EDA done")
    return summary


if __name__ == "__main__":
    main()
