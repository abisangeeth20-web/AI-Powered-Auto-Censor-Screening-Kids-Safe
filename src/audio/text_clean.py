"""Text normalisation shared by training and inference.

Spec: lowercase, remove noise, handle transliterated words (Tanglish /
Hinglish), tokenize. The same function is used on Whisper transcripts so the
classifier sees train-like text at inference time.
"""
from __future__ import annotations

import html
import re
import unicodedata

_URL = re.compile(r"https?\S+|www\.\S+|httpst\.co\S*")
_MENTION = re.compile(r"@\w+")
_RT = re.compile(r"^\s*rt\s+[\w_]*:?\s*", re.I)
_HASH = re.compile(r"#(\w+)")
_REPEAT = re.compile(r"(.)\1{2,}")          # "deyyyy" -> "deyy"
_SPACES = re.compile(r"\s+")
# keep word chars (Latin, Devanagari, Tamil incl. combining marks) and the
# symbols people use to obfuscate swear words (f*ck, sh!t, a$$)
_NOISE = re.compile(r"[^\w\s'*@$!ऀ-ॿ஀-௿]")
_EDGE_PUNCT = "'!*@$"

# Common Tanglish / Hinglish spelling variants -> one canonical spelling,
# so "ommaala", "omala" and "ommala" hit the same lexicon entry / n-gram.
TRANSLIT_MAP = {
    "ommaala": "ommala", "omala": "ommala", "oththa": "otha", "ottha": "otha", "ootha": "otha",
    "thevidya": "thevidiya", "thevudiya": "thevidiya", "thevadiya": "thevidiya",
    "pundai": "punda", "ota": "otha", "otta": "otha", "omala": "ommala", "lusu": "loosu", "loosey": "loosu",
    "nayee": "naaye", "naai": "naaye", "nayi": "naaye", "poonda": "punda", "koodhi": "koothi",
    "naayae": "naaye", "naayi": "naaye", "porki": "porukki",
    "bhenchod": "behenchod", "benchod": "behenchod", "maderchod": "madarchod",
    "chutia": "chutiya", "chootiya": "chutiya", "bhosdike": "bhosdike", "gandu": "gaandu",
    "f*ck": "fuck", "f**k": "fuck", "fck": "fuck", "fuk": "fuck", "fuckin": "fucking",
    "sh*t": "shit", "sh!t": "shit", "b*tch": "bitch", "biatch": "bitch", "a**hole": "asshole",
    "azzhole": "asshole", "mf": "motherfucker", "stfu": "shut up",
}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = html.unescape(text)
    t = unicodedata.normalize("NFC", t)
    t = _RT.sub(" ", t)
    t = _URL.sub(" ", t)
    t = _MENTION.sub(" ", t)
    t = _HASH.sub(r"\1", t)
    t = t.lower()
    t = _REPEAT.sub(r"\1\1", t)
    t = _NOISE.sub(" ", t)
    tokens = []
    for tok in t.split():
        if tok in TRANSLIT_MAP:
            tokens.append(TRANSLIT_MAP[tok])
            continue
        core = tok.strip(_EDGE_PUNCT)
        if core:
            tokens.append(TRANSLIT_MAP.get(core, core))
    return _SPACES.sub(" ", " ".join(tokens)).strip()


def tokenize(text: str) -> list[str]:
    """Simple word tokenizer that keeps Tamil / Devanagari words intact."""
    return re.findall(r"[\w'*!$@]+", clean_text(text))
