"""Speech-to-text with faster-whisper (CTranslate2 Whisper) + word timestamps.

Languages: auto-detect, or force 'ta' / 'hi' / 'en'. Silero VAD inside
faster-whisper skips long silences without shifting timestamps (spec: "trim
long silences before Whisper").
"""
from __future__ import annotations

import wave
from functools import lru_cache

import numpy as np

from src.config import WHISPER_COMPUTE, WHISPER_MODEL
from src.utils import get_logger

log = get_logger(__name__)


@lru_cache(maxsize=2)
def get_whisper(size: str = WHISPER_MODEL):
    from faster_whisper import WhisperModel

    log.info("loading faster-whisper '%s' (%s, cpu)", size, WHISPER_COMPUTE)
    return WhisperModel(size, device="cpu", compute_type=WHISPER_COMPUTE, cpu_threads=4)


def load_wav(path: str) -> np.ndarray:
    """16 kHz mono PCM WAV -> float32 array (avoids PyAV decoding)."""
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1:
            raise ValueError("expected mono 16 kHz WAV (use preprocessing.media.extract_audio)")
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def transcribe(wav_path: str, language: str | None = None, size: str = WHISPER_MODEL) -> dict:
    """Return {'language', 'segments': [{start, end, text, words: [{word, start, end, prob}]}]}"""
    model = get_whisper(size)
    audio = load_wav(wav_path)
    if len(audio) < 1600:
        return {"language": language, "language_prob": 0.0, "segments": []}
    segments, info = model.transcribe(audio, language=language, word_timestamps=True,
                                      vad_filter=True, vad_parameters={"min_silence_duration_ms": 700},
                                      beam_size=5, condition_on_previous_text=False)
    out = []
    for s in segments:
        words = [{"word": w.word.strip(), "start": round(w.start, 2), "end": round(w.end, 2),
                  "prob": round(w.probability, 3)} for w in (s.words or [])]
        out.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(), "words": words})
    return {"language": info.language, "language_prob": round(info.language_probability, 3), "segments": out}
