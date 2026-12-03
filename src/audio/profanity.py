"""Rule-based profanity layer: custom multilingual word list (EN / TA / HI,
including Tanglish & Hinglish). Catches local slang no model knows.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from src.audio.text_clean import clean_text
from src.config import LEXICON_DIR

LEXICON_PATH = LEXICON_DIR / "profanity_lexicon.csv"
# terms that are only abusive inside a phrase (avoid false positives)
PHRASE_ONLY = {"hell", "panni", "bc", "mc", "kill you"}


@dataclass
class LexHit:
    term: str
    severity: str        # strong | mild
    language: str
    start_token: int
    end_token: int       # exclusive


@lru_cache(maxsize=1)
def load_lexicon() -> pd.DataFrame:
    df = pd.read_csv(LEXICON_PATH, comment=None)
    df["term"] = df.term.map(clean_text)
    return df.drop_duplicates("term")


@lru_cache(maxsize=1)
def _patterns():
    lex = load_lexicon()
    single, multi = {}, []
    for row in lex.itertuples():
        if row.term in PHRASE_ONLY and " " not in row.term:
            continue
        toks = row.term.split()
        if len(toks) == 1:
            single[toks[0]] = row
        else:
            multi.append((toks, row))
    multi.sort(key=lambda x: -len(x[0]))
    # obfuscated forms: f*ck, sh!t, fuuuck -> regex over the single words
    fuzzy = []
    for w, row in single.items():
        if len(w) >= 4 and w.isascii():
            pat = "".join(f"[{re.escape(c)}*!@$#]+" if c.isalpha() else re.escape(c) for c in w)
            fuzzy.append((re.compile(f"^{pat}(s|ed|ing|er|ers)?$"), row))
    return single, multi, fuzzy


def find_hits(tokens: list[str]) -> list[LexHit]:
    """Match lexicon terms in an already-cleaned token list."""
    single, multi, fuzzy = _patterns()
    hits, used = [], set()
    for toks, row in multi:
        n = len(toks)
        for i in range(len(tokens) - n + 1):
            if tokens[i:i + n] == toks and not used & set(range(i, i + n)):
                hits.append(LexHit(row.term, row.severity, row.language, i, i + n))
                used |= set(range(i, i + n))
    for i, tok in enumerate(tokens):
        if i in used:
            continue
        row = single.get(tok)
        if row is None:
            for pat, r in fuzzy:
                if pat.match(tok):
                    row = r
                    break
        if row is not None:
            hits.append(LexHit(row.term, row.severity, row.language, i, i + 1))
    return sorted(hits, key=lambda h: h.start_token)


def lexicon_score(text: str) -> float:
    """1.0 if a strong term is present, 0.7 for mild, else 0."""
    hits = find_hits(clean_text(text).split())
    if any(h.severity == "strong" for h in hits):
        return 1.0
    return 0.7 if hits else 0.0
