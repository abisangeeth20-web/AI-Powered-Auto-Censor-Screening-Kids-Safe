"""Build the multilingual toxicity dataset (Jigsaw EN + HASOC HI + DravidianLangTech TA).

Output: data/processed/toxicity_{train,val,test}.csv with columns
text, clean, label (1 = toxic/offensive), source, subtype.
Split 70 / 15 / 15 stratified by source x label (spec).
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.audio.text_clean import clean_text
from src.config import PROCESSED_DIR, RANDOM_STATE, RAW_DIR
from src.utils import get_logger, save_json

log = get_logger(__name__)
TEXT_DIR = RAW_DIR / "text"
JIGSAW_LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
DRAVIDIAN_NAMES = ["Not_offensive", "Offensive_Untargeted", "Offensive_Targeted_Insult_Individual",
                   "Offensive_Targeted_Insult_Group", "Offensive_Targeted_Insult_Other", "not-Tamil"]

# per-source cap on each class -> balanced and CPU-trainable
CAP_PER_CLASS = {"jigsaw_en": 3500, "dravidian_ta": 2500, "hasoc_hi": 2600}


def load_jigsaw() -> pd.DataFrame:
    df = pd.read_csv(TEXT_DIR / "jigsaw_train.csv")
    df["label"] = (df[JIGSAW_LABELS].sum(axis=1) > 0).astype(int)
    df["subtype"] = df[JIGSAW_LABELS].apply(
        lambda r: ",".join(c for c in JIGSAW_LABELS if r[c] == 1) or "none", axis=1)
    return pd.DataFrame({"text": df.comment_text, "label": df.label, "source": "jigsaw_en", "subtype": df.subtype})


def load_hasoc() -> pd.DataFrame:
    df = pd.read_csv(TEXT_DIR / "hasoc_train.csv")
    # conversational HASOC: parent tweet(s) + 'COMMENT' reply; label belongs to the last part
    text = df["cleaned Tweets"].astype(str).str.split("COMMENT").str[-1]
    return pd.DataFrame({"text": text, "label": (df["binary class"] == "HOF").astype(int),
                         "source": "hasoc_hi", "subtype": df["Context class"].str.lower()})


def load_dravidian() -> pd.DataFrame:
    parts = [pd.read_parquet(TEXT_DIR / f) for f in ("dravidian_tamil_train.parquet", "dravidian_tamil_val.parquet")]
    df = pd.concat(parts, ignore_index=True)
    df = df[df.label != 5]                                  # drop 'not-Tamil'
    return pd.DataFrame({"text": df.text, "label": (df.label > 0).astype(int),
                         "source": "dravidian_ta", "subtype": df.label.map(lambda i: DRAVIDIAN_NAMES[i].lower())})


def build() -> dict:
    raw = pd.concat([load_jigsaw(), load_hasoc(), load_dravidian()], ignore_index=True)
    profile = {"raw_rows": int(len(raw)), "raw_by_source": raw.groupby(["source", "label"]).size().to_dict()}
    profile["raw_nulls"] = int(raw.text.isna().sum())

    raw = raw.dropna(subset=["text"])
    raw["clean"] = raw.text.map(clean_text)
    raw = raw[raw.clean.str.len() >= 3]
    profile["empty_after_clean_dropped"] = int(profile["raw_rows"] - len(raw))
    # duplicates (also removes cross-split leakage) - keep conflicting labels out entirely
    dup_conflict = raw.groupby("clean").label.nunique()
    conflict = set(dup_conflict[dup_conflict > 1].index)
    profile["label_conflict_texts_dropped"] = len(conflict)
    raw = raw[~raw.clean.isin(conflict)]
    before = len(raw)
    raw = raw.drop_duplicates("clean")
    profile["duplicates_dropped"] = before - len(raw)

    # balance: cap each class per source
    parts = []
    for (src, lab), g in raw.groupby(["source", "label"]):
        cap = CAP_PER_CLASS[src]
        parts.append(g.sample(min(cap, len(g)), random_state=RANDOM_STATE))
    data = pd.concat(parts, ignore_index=True)
    strat = data.source + "_" + data.label.astype(str)
    train, tmp = train_test_split(data, test_size=0.30, stratify=strat, random_state=RANDOM_STATE)
    val, test = train_test_split(tmp, test_size=0.50, stratify=tmp.source + "_" + tmp.label.astype(str),
                                 random_state=RANDOM_STATE)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(PROCESSED_DIR / f"toxicity_{name}.csv", index=False)
        profile[f"{name}_rows"] = int(len(part))
        profile[f"{name}_by_source_label"] = {f"{s}|{l}": int(n) for (s, l), n in part.groupby(["source", "label"]).size().items()}
    profile["raw_by_source"] = {f"{s}|{l}": int(n) for (s, l), n in profile["raw_by_source"].items()}
    profile["leakage_check_overlap_train_test"] = int(len(set(train.clean) & set(test.clean)))
    save_json(profile, PROCESSED_DIR / "toxicity_profile.json")
    log.info("toxicity data: %s", {k: v for k, v in profile.items() if k.endswith("_rows")})
    return profile


if __name__ == "__main__":
    build()
