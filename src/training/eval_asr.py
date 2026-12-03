"""Speech-to-text evaluation - Word Error Rate (spec metric).

Test sets
  * tts_*        - the 14 TTS utterances used in the test reels (EN, Tanglish, Hinglish, Tamil, Hindi),
                   reference = the exact script
  * tears_of_steel - real film dialogue (English, music + effects), reference = official English subtitles
Whisper sizes compared: tiny, base, small (faster-whisper int8 on CPU) + real-time factor.
"""
from __future__ import annotations

import re
import time
import wave

import jiwer
import pandas as pd

from src.audio.transcribe import transcribe
from src.config import RAW_DIR, REPORTS_DIR, SAMPLES_DIR
from src.preprocessing.media import extract_audio
from src.training.build_test_media import UTT
from src.training.metrics import plot_bars
from src.utils import get_logger, save_json

log = get_logger(__name__)
TMP = SAMPLES_DIR / "_build"


def norm(t: str) -> str:
    t = t.lower().replace("’", "'")
    t = re.sub(r"[^\w\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def wav_seconds(p) -> float:
    with wave.open(str(p)) as w:
        return w.getnframes() / w.getframerate()


def parse_srt(path) -> list[tuple[float, float, str]]:
    blocks = re.split(r"\n\s*\n", path.read_text(encoding="utf-8", errors="ignore").strip())
    out = []
    for b in blocks:
        lines = b.strip().splitlines()
        if len(lines) < 3:
            continue
        m = re.match(r"(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)", lines[1])
        if not m:
            continue
        g = list(map(int, m.groups()))
        s = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        e = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        out.append((s, e, " ".join(lines[2:]).replace('"Fourty years later"', "")))
    return out


def lang_group(key: str) -> str:
    if key.endswith("_ta"):
        return "tamil"
    if key.endswith("_hi"):
        return "hindi"
    if "tanglish" in key:
        return "tanglish"
    if "hinglish" in key:
        return "hinglish"
    return "english"


def run(sizes=("tiny", "base", "small")):
    rows, detail = [], []
    tos_wav = extract_audio(SAMPLES_DIR / "tears_of_steel.mp4", TMP / "tos.wav")
    subs = parse_srt(RAW_DIR / "movies" / "TOS-en.srt")
    for size in sizes:
        # ---- TTS utterances
        refs, hyps, t_audio, t_proc = {}, {}, 0.0, 0.0
        for key, (voice, text, _, _) in UTT.items():
            wav = TMP / f"{key}_16k.wav"
            if not wav.exists():
                extract_audio(TMP / f"{key}.wav", wav)
            lang = {"ta": "ta", "hi": "hi"}.get(voice[:2], "en")
            t0 = time.perf_counter()
            tr = transcribe(str(wav), language=lang, size=size)
            t_proc += time.perf_counter() - t0
            t_audio += wav_seconds(wav)
            hyp = " ".join(s["text"] for s in tr["segments"])
            g = lang_group(key)
            refs.setdefault(g, []).append(norm(text))
            hyps.setdefault(g, []).append(norm(hyp))
            detail.append({"whisper": size, "clip": key, "group": g, "reference": text, "hypothesis": hyp,
                           "wer": round(jiwer.wer(norm(text), norm(hyp) or "<empty>"), 3)})
        for g in refs:
            rows.append({"whisper": size, "test_set": f"tts_{g}", "wer": round(jiwer.wer(refs[g], [h or "<empty>" for h in hyps[g]]), 4),
                         "n_utterances": len(refs[g]), "rtf": round(t_proc / t_audio, 3)})
        # ---- Tears of Steel (real film)
        t0 = time.perf_counter()
        tr = transcribe(str(tos_wav), language="en", size=size)
        proc = time.perf_counter() - t0
        words = [w for s in tr["segments"] for w in s["words"]]
        ref_txt, hyp_txt = [], []
        for s, e, txt in subs:
            ref_txt.append(norm(txt))
            hyp_txt.append(norm(" ".join(w["word"] for w in words if s - 0.5 <= (w["start"] + w["end"]) / 2 <= e + 0.5)))
        rows.append({"whisper": size, "test_set": "tears_of_steel_en", "wer": round(jiwer.wer(" ".join(ref_txt), " ".join(hyp_txt)), 4),
                     "n_utterances": len(subs), "rtf": round(proc / wav_seconds(tos_wav), 3)})
        log.info("whisper %s done", size)
    table = pd.DataFrame(rows)
    table.to_csv(REPORTS_DIR / "asr_wer.csv", index=False)
    pd.DataFrame(detail).to_csv(REPORTS_DIR / "asr_wer_detail.csv", index=False)
    piv = table.pivot(index="test_set", columns="whisper", values="wer").reset_index()
    plot_bars(piv, "test_set", [c for c in sizes if c in piv], "Word Error Rate by Whisper size (lower is better)", "asr_wer.png")
    save_json({"table": rows}, REPORTS_DIR / "metrics" / "asr_wer.json")
    log.info("\n%s", table.to_string(index=False))
    return table


if __name__ == "__main__":
    run()
