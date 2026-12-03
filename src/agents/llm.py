"""Groq chat models via LangChain (langchain-groq). Returns None when no
GROQ_API_KEY is configured so every LLM agent can fall back to rules."""
from __future__ import annotations

import json
import re
from functools import lru_cache

from src.config import GROQ_API_KEY, GROQ_MODEL, GROQ_VISION_MODEL
from src.utils import get_logger

log = get_logger(__name__)


@lru_cache(maxsize=4)
def get_llm(vision: bool = False, temperature: float = 0.0):
    if not GROQ_API_KEY:
        return None
    try:
        from langchain_groq import ChatGroq

        # free tier limits output tokens per minute -> short answers, no hidden reasoning for the vision model
        extra = {"reasoning_effort": "none", "max_tokens": 200} if vision else {"reasoning_effort": "low", "max_tokens": 2500}
        return ChatGroq(model=GROQ_VISION_MODEL if vision else GROQ_MODEL, temperature=temperature,
                        api_key=GROQ_API_KEY, max_retries=2, timeout=60, **extra)
    except Exception as exc:
        log.warning("Groq LLM unavailable: %s", exc)
        return None


def llm_name(vision: bool = False) -> str:
    return f"groq:{GROQ_VISION_MODEL if vision else GROQ_MODEL}" if GROQ_API_KEY else "rules (no GROQ_API_KEY)"


def parse_json(text: str):
    """Extract the first JSON object / array from an LLM reply."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    pairs = sorted((("[", "]"), ("{", "}")), key=lambda p: text.find(p[0]) if text.find(p[0]) != -1 else 1e9)
    for opener, closer in pairs:
        i, j = text.find(opener), text.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON in LLM reply")


def invoke_with_retry(llm, messages, attempts: int = 4, wait: float = 20.0):
    """Groq free tier returns 429 when the per-minute token budget is used up - wait and retry."""
    import time

    for i in range(attempts):
        try:
            return llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            daily = "per day" in msg or "(TPD)" in msg or "(RPD)" in msg
            if daily or ("429" not in msg and "rate" not in msg.lower()) or i == attempts - 1:
                raise
            log.info("Groq rate limit - waiting %.0fs", wait)
            time.sleep(wait)
