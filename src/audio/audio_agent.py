"""Step 3 - Audio Agent: Whisper transcript -> abusive word flags.

Two detectors are combined:
  * lexicon   - custom multilingual word list, gives the exact word + its timestamps
  * model     - sentence-level toxicity classifier (fine-tuned XLM-R or TF-IDF LR)
A sentence the model flags with no lexicon hit is flagged as a whole (start-end
of the Whisper segment) so the Context Verifier can re-check it.

Output rows (spec key variables): word, start_time, end_time, toxicity_label, confidence
"""
from __future__ import annotations

from src.audio.profanity import find_hits
from src.audio.text_clean import clean_text
from src.audio.toxicity import hybrid_threshold, score_texts
from src.audio.transcribe import transcribe
from src.config import MUTE_PAD_SEC, THRESHOLDS
from src.utils import get_logger

log = get_logger(__name__)
STRONG_MODEL_PROB = 0.85


def flags_from_transcript(transcript: dict, prefer_light: bool = False) -> dict:
    segs = transcript["segments"]
    scores = score_texts([s["text"] for s in segs], prefer_light=prefer_light)
    thr = hybrid_threshold(prefer_light, THRESHOLDS["toxicity"])
    flags, words_table = [], []
    for si, (seg, sc) in enumerate(zip(segs, scores)):
        words = seg["words"] or [{"word": seg["text"], "start": seg["start"], "end": seg["end"], "prob": 1.0}]
        tokens, tok2word = [], []
        for wi, w in enumerate(words):
            for t in clean_text(w["word"]).split():
                tokens.append(t)
                tok2word.append(wi)
        hits = find_hits(tokens)
        flagged_words = {}
        for h in hits:
            wis = sorted(set(tok2word[h.start_token:h.end_token]))
            strong = h.severity == "strong"
            conf = max(sc["model_prob"], 0.95 if strong else 0.8)
            flags.append({
                "category": "strong_abuse" if strong else "mild_abuse", "source": "audio", "detector": "lexicon",
                "start": max(0.0, words[wis[0]]["start"] - MUTE_PAD_SEC), "end": words[wis[-1]]["end"] + MUTE_PAD_SEC,
                "confidence": round(conf, 3), "word": " ".join(words[i]["word"] for i in wis), "term": h.term,
                "language": h.language, "context": seg["text"], "segment_index": si, "n_hits": 1,
            })
            for i in wis:
                flagged_words[i] = ("strong_abuse" if strong else "mild_abuse", conf)
        if not hits and sc["model_prob"] >= thr:
            cat = "strong_abuse" if sc["model_prob"] >= STRONG_MODEL_PROB else "mild_abuse"
            flags.append({
                "category": cat, "source": "audio", "detector": "toxicity_model",
                "start": seg["start"], "end": seg["end"], "confidence": round(sc["model_prob"], 3),
                "word": seg["text"], "term": None, "language": transcript.get("language"),
                "context": seg["text"], "segment_index": si, "n_hits": 1,
            })
            for i in range(len(words)):
                flagged_words[i] = (cat, sc["model_prob"])
        for i, w in enumerate(words):
            lab, conf = flagged_words.get(i, ("clean", 1 - sc["model_prob"]))
            words_table.append({"word": w["word"], "start_time": w["start"], "end_time": w["end"],
                                "toxicity_label": lab, "confidence": round(float(conf), 3), "segment_index": si})
    return {"flags": flags, "words": words_table, "sentence_scores": scores, "threshold": thr}


def analyze_audio(wav_path: str | None, language: str | None = None, prefer_light: bool = False,
                  whisper_size: str | None = None) -> dict:
    if wav_path is None:
        return {"language": None, "segments": [], "flags": [], "words": [], "note": "no audio track"}
    kw = {"size": whisper_size} if whisper_size else {}
    tr = transcribe(wav_path, language=language, **kw)
    res = flags_from_transcript(tr, prefer_light=prefer_light)
    log.info("audio agent: %d segments, %d words, %d flags (lang=%s)", len(tr["segments"]), len(res["words"]),
             len(res["flags"]), tr["language"])
    return {**tr, **res}
