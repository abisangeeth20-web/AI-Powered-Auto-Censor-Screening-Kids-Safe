"""Central configuration: paths, category scheme, severity weights, thresholds.

Everything that the scoring agent uses is defined here so the rules stay
explicit and auditable (spec: "scoring must be rule-based and explainable").
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _secret(name: str, default: str | None = None) -> str | None:
    """Read a secret from env, then Streamlit secrets (cloud), then default."""
    val = os.getenv(name)
    if val:
        return val
    try:  # Streamlit Community Cloud stores secrets in st.secrets
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


# ---------------------------------------------------------------- paths
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLES_DIR = DATA_DIR / "samples"          # small test clips shipped with the repo
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
OUTPUTS_DIR = ROOT / "outputs"               # per-movie analysis results
STORAGE_DIR = ROOT / "storage"               # local mirror of the S3 bucket
STATIC_DIR = ROOT / "static"                 # served by Streamlit at /app/static
LEXICON_DIR = ROOT / "src" / "audio" / "lexicon"

for _d in (PROCESSED_DIR, MODELS_DIR, FIGURES_DIR, OUTPUTS_DIR, STORAGE_DIR, STATIC_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- cloud / services
GROQ_API_KEY = _secret("GROQ_API_KEY")
GROQ_MODEL = _secret("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_VISION_MODEL = _secret("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")

AWS_REGION = _secret("AWS_REGION", "ap-south-1")
S3_BUCKET = _secret("S3_BUCKET")                    # empty -> local storage/
DATABASE_URL = _secret("DATABASE_URL")              # postgresql://... (RDS) or empty -> SQLite
SQLITE_PATH = ROOT / "storage" / "censor.db"

# ---------------------------------------------------------------- preprocessing
AUDIO_SR = 16_000            # mono 16 kHz WAV for Whisper
FRAME_FPS = 1.0              # frames sampled per second for vision models
FRAME_SIZE = 224             # model input size
WHISPER_MODEL = _secret("WHISPER_MODEL", "base")   # tiny/base/small/medium/large-v3
WHISPER_COMPUTE = "int8"     # CPU friendly

# ---------------------------------------------------------------- category scheme
# One label scheme for every detector (spec: "Map all categories to one scheme").
CATEGORIES = ["nudity", "gore", "strong_abuse", "violence", "weapon", "smoking_drugs", "mild_abuse"]

# Severity weights (spec example: nudity 5, gore 5, strong abuse 4,
# violence 3, smoking/drugs 2, mild words 1). Weapon on screen = 2.
SEVERITY_WEIGHTS = {
    "nudity": 5.0,
    "gore": 5.0,
    "strong_abuse": 4.0,
    "violence": 3.0,
    "weapon": 2.0,
    "smoking_drugs": 2.0,
    "mild_abuse": 1.0,
}

# Kids-Safe action for each category in the JSON manifest.
CATEGORY_ACTION = {
    "nudity": "skip",
    "gore": "blur",
    "strong_abuse": "mute",
    "violence": "blur",
    "weapon": "blur",
    "smoking_drugs": "blur",
    "mild_abuse": "mute",
}

# Detection thresholds (a segment is flagged when confidence >= threshold).
THRESHOLDS = {
    "toxicity": 0.50,
    "violence": 0.60,
    "weapon": 0.40,
    "smoking_drugs": 0.60,
    "nudity": 0.70,
    "gore": 0.30,       # CLIP zero-shot probability among context labels
}

# Segment merging: flags of the same category closer than this are merged.
MERGE_GAP_SEC = 2.0
# Audio mute padding around a flagged word (keeps word fully muted).
MUTE_PAD_SEC = 0.15

# ---------------------------------------------------------------- certificate rules
# Certificate is decided from (a) per-category peak severity and (b) the
# total severity normalised per 10 minutes of runtime. Rules are evaluated
# top-down; the first match wins. All values documented in README.
CERT_RULES = {
    # any single segment this severe -> producer must cut before any certificate
    "cuts_required_segment": 12.0,
    # categories that force "A" if present with high confidence
    "adult_only_categories": ["nudity", "gore"],
    "adult_total_per10min": 25.0,
    "ua_total_per10min": 4.0,
    # strong abuse words count; >= this -> A
    "adult_strong_abuse_count": 6,
}

RANDOM_STATE = 42
