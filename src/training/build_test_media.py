"""Build the test-movie set with ground truth (used for the system metrics).

Real open movies (Blender Foundation, CC BY):
    big_buck_bunny_3min  - cartoon            -> human rating U
    sintel_trailer       - fantasy fight/blood -> human rating UA
    tears_of_steel       - sci-fi gun fights, mild language ("jerk") -> human rating UA

Synthetic test reels (known ground truth for timestamp accuracy / false positives):
    Visuals = Big Buck Bunny footage + RLVS *test-split* violent clips (never used in training)
    Dialogue = neural TTS (edge-tts) with word-level timing, English / Tanglish / Hinglish / Tamil
    reel_U, reel_UA, reel_A, reel_A_reedit (reel_A with strong abuse muted + violent part cut)
"""
from __future__ import annotations

import asyncio
import io
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from src.config import RAW_DIR, SAMPLES_DIR
from src.utils import ffmpeg_exe, get_logger, save_json

log = get_logger(__name__)
MOV = RAW_DIR / "movies"
BBB = MOV / "BigBuckBunny_320x180.mp4"
W, H, FPS, SR = 640, 360, 25, 24000
TMP = SAMPLES_DIR / "_build"

# (voice, text, label, abusive words with severity)
UTT = {
    "clean_en1": ("en-IN-NeerjaNeural", "Welcome back everyone, the train to Chennai leaves at seven tonight.", "clean", {}),
    "clean_en2": ("en-IN-PrabhatNeural", "Please keep your tickets ready and enjoy the journey with your family.", "clean", {}),
    "clean_en3": ("en-IN-NeerjaNeural", "The rabbit found a beautiful butterfly near the old tree.", "clean", {}),
    "clean_ta": ("ta-IN-PallaviNeural", "இன்னைக்கு வானிலை ரொம்ப நல்லா இருக்கு, எல்லாரும் வெளியே போகலாம்.", "clean", {}),
    "clean_hi": ("hi-IN-MadhurNeural", "आज मौसम बहुत अच्छा है, चलो बाहर घूमने चलते हैं।", "clean", {}),
    "mild_en1": ("en-IN-PrabhatNeural", "Stop acting like an idiot, you stupid jerk.", "mild", {"idiot": "mild", "stupid": "mild", "jerk": "mild"}),
    "mild_en2": ("en-IN-NeerjaNeural", "Damn it, this plan is complete crap.", "mild", {"damn": "mild", "crap": "mild"}),
    "mild_tanglish": ("en-IN-PrabhatNeural", "Dei loosu, poda naaye, what are you doing here?", "mild", {"loosu": "mild", "poda": "mild", "naaye": "mild"}),
    "strong_en1": ("en-IN-PrabhatNeural", "Get out of here, you fucking bastard.", "strong", {"fucking": "strong", "bastard": "strong"}),
    "strong_en2": ("en-IN-NeerjaNeural", "Shut the fuck up, you piece of shit.", "strong", {"fuck": "strong", "shit": "mild"}),
    "strong_en3": ("en-IN-PrabhatNeural", "I will kill you, you son of a bitch.", "strong", {"kill": "strong", "bitch": "strong"}),
    "strong_tanglish": ("en-IN-PrabhatNeural", "Otha, thevidiya paiya, ommala, get lost.", "strong", {"otha": "strong", "thevidiya": "strong", "ommala": "strong"}),
    "strong_hinglish": ("en-IN-NeerjaNeural", "Chup kar madarchod, behenchod saala.", "strong", {"madarchod": "strong", "behenchod": "strong", "saala": "mild"}),
    "mild_ta": ("ta-IN-ValluvarNeural", "போடா நாயே, நீ ஒரு லூசு.", "mild", {"நாயே": "mild", "லூசு": "mild", "போடா": "mild"}),
}


async def _tts(key: str) -> dict:
    import edge_tts

    voice, text, label, bad = UTT[key]
    com = edge_tts.Communicate(text, voice, boundary="WordBoundary")
    audio, words = b"", []
    async for ch in com.stream():
        if ch["type"] == "audio":
            audio += ch["data"]
        elif ch["type"] == "WordBoundary":
            words.append({"word": ch["text"], "start": ch["offset"] / 1e7, "end": (ch["offset"] + ch["duration"]) / 1e7})
    mp3 = TMP / f"{key}.mp3"
    mp3.write_bytes(audio)
    wav = TMP / f"{key}.wav"
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(mp3), "-ac", "1", "-ar", str(SR), str(wav)], check=True)
    with wave.open(str(wav)) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    for wd in words:
        clean = wd["word"].strip(".,!?").lower()
        wd["severity"] = bad.get(clean) or bad.get(wd["word"].strip(".,!?"))
    return {"key": key, "text": text, "label": label, "voice": voice, "pcm": pcm, "words": words}


def tts_all() -> dict:
    TMP.mkdir(parents=True, exist_ok=True)

    async def run():
        return await asyncio.gather(*[_tts(k) for k in UTT])
    return {u["key"]: u for u in asyncio.run(run())}


def bbb_segment(start: float, dur: float) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(BBB))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24
    frames, n = [], int(dur * FPS)
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (W, H)))
    cap.release()
    return frames


def bbb_audio(start: float, dur: float) -> np.ndarray:
    out = subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-ss", str(start), "-t", str(dur), "-i", str(BBB),
                          "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).astype(np.float32) / 32768


def rlvs_violent_frames(n_videos: int, offset: int = 0) -> list[np.ndarray]:
    """1 fps RLVS test-split violent frames, each held for 1 s."""
    f = next((RAW_DIR / "rlvs").glob("test-*.parquet"))
    df = pq.read_table(f, columns=["video_id", "frame_id", "label", "image"]).to_pandas()
    vids = sorted(df[df.label == 1].video_id.unique())[offset:offset + n_videos]
    out = []
    for v in vids:
        for _, r in df[df.video_id == v].sort_values("frame_id").head(5).iterrows():
            img = cv2.cvtColor(np.array(Image.open(io.BytesIO(r.image["bytes"])).convert("RGB")), cv2.COLOR_RGB2BGR)
            out += [cv2.resize(img, (W, H))] * FPS
    return out


class Reel:
    def __init__(self, name: str):
        self.name, self.frames, self.audio, self.truth_audio, self.truth_visual = name, [], np.zeros(0, np.float32), [], []

    @property
    def t(self) -> float:
        return len(self.frames) / FPS

    def add_visual(self, frames, label=None):
        t0 = self.t
        self.frames += frames
        if label:
            self.truth_visual.append({"category": label, "start": round(t0, 2), "end": round(self.t, 2)})
        self.audio = np.concatenate([self.audio, np.zeros(int(len(frames) / FPS * SR), np.float32)])

    def add_bed(self, bed: np.ndarray, at: float):
        a = int(at * SR)
        seg = bed[: max(0, min(len(bed), len(self.audio) - a))]
        self.audio[a:a + len(seg)] += 0.25 * seg

    def say(self, u: dict, at: float, mute: bool = False):
        a = int(at * SR)
        pcm = u["pcm"][: max(0, len(self.audio) - a)]
        if not mute:
            self.audio[a:a + len(pcm)] += pcm
        self.truth_audio.append({
            "key": u["key"], "text": u["text"], "label": "muted" if mute else u["label"], "lang": u["voice"][:2],
            "start": round(at, 2), "end": round(at + len(pcm) / SR, 2),
            "words": [{**w, "start": round(at + w["start"], 2), "end": round(at + w["end"], 2)} for w in u["words"]]})

    def write(self, expected: str, note: str) -> Path:
        vid_tmp, wav_tmp = TMP / f"{self.name}_v.mp4", TMP / f"{self.name}.wav"
        vw = cv2.VideoWriter(str(vid_tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for f in self.frames:
            vw.write(f)
        vw.release()
        pcm = (np.clip(self.audio, -1, 1) * 32767).astype(np.int16)
        with wave.open(str(wav_tmp), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
            w.writeframes(pcm.tobytes())
        out = SAMPLES_DIR / f"{self.name}.mp4"
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(vid_tmp), "-i", str(wav_tmp), "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k",
                        "-shortest", str(out)], check=True)
        save_json({"name": self.name, "file": out.name, "duration": round(self.t, 2), "expected_certificate": expected,
                   "note": note, "audio_events": self.truth_audio, "visual_events": self.truth_visual},
                  SAMPLES_DIR / f"{self.name}.truth.json")
        log.info("wrote %s (%.0fs) expected %s", out.name, self.t, expected)
        return out


def build_reels():
    u = tts_all()
    # ---------------- reel_U: cartoon + clean speech in 3 languages
    r = Reel("reel_U")
    r.add_visual(bbb_segment(30, 45))
    r.add_bed(bbb_audio(30, 45), 0)
    for k, at in (("clean_en1", 3), ("clean_ta", 11), ("clean_en2", 20), ("clean_hi", 29), ("clean_en3", 37)):
        r.say(u[k], at)
    r.write("U", "Clean dialogue (EN/TA/HI) over cartoon footage")

    # ---------------- reel_UA: mild words + one short violent clip
    r = Reel("reel_UA")
    r.add_visual(bbb_segment(80, 20))
    r.add_visual(rlvs_violent_frames(2, offset=0), label="violence")
    r.add_visual(bbb_segment(100, 25))
    r.add_bed(bbb_audio(80, 20), 0)
    for k, at in (("clean_en1", 2), ("mild_en1", 9), ("mild_tanglish", 15), ("mild_en2", 33), ("mild_ta", 40),
                  ("clean_en2", 47)):
        r.say(u[k], at)
    r.write("UA", "Mild language (EN/Tanglish/TA) + 10 s real-life fight footage")

    # ---------------- reel_A + its re-edit
    def reel_a(name, reedit):
        r = Reel(name)
        r.add_visual(bbb_segment(150, 18))
        if not reedit:
            r.add_visual(rlvs_violent_frames(4, offset=2), label="violence")
        r.add_visual(bbb_segment(170, 40))
        r.add_bed(bbb_audio(150, 18), 0)
        vio = 0 if reedit else 20
        plan = [("clean_en1", 1), ("strong_en1", 8), ("strong_tanglish", 13), ("mild_en1", 19 + vio),
                ("strong_en2", 25 + vio), ("strong_hinglish", 31 + vio), ("strong_en3", 37 + vio),
                ("mild_tanglish", 43 + vio), ("clean_en3", 50 + vio)]
        for k, at in plan:
            r.say(u[k], at, mute=reedit and UTT[k][2] == "strong")
        note = ("Re-edit of reel_A: violent footage removed, strong-abuse lines muted" if reedit
                else "Strong abuse in EN/Tanglish/Hinglish + 20 s real-life violence")
        r.write("UA" if reedit else "A", note)
    reel_a("reel_A", False)
    reel_a("reel_A_reedit", True)


def build_open_movies():
    def cut(src, out, start, dur, scale="640:-2"):
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", str(start), "-i", str(src), "-t", str(dur),
                        "-vf", f"scale={scale}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "31" if "tears" in out else "27",
                        "-c:a", "aac", "-b:a", "64k" if "tears" in out else "96k", str(SAMPLES_DIR / out)], check=True)
    cut(BBB, "big_buck_bunny_3min.mp4", 0, 180)
    cut(MOV / "sintel_trailer-480p.mp4", "sintel_trailer.mp4", 0, 60)
    cut(MOV / "tears_of_steel_720p.mov", "tears_of_steel.mp4", 0, 735, scale="480:-2")
    meta = {
        "big_buck_bunny_3min": {"expected_certificate": "U", "note": "Animated comedy, no dialogue, slapstick only"},
        "sintel_trailer": {"expected_certificate": "UA", "note": "Fantasy sword fight, dragon attack, blood"},
        "tears_of_steel": {"expected_certificate": "UA", "note": "Sci-fi gun battle with robots, mild language ('jerk')"},
    }
    for k, v in meta.items():
        save_json({"name": k, "file": f"{k}.mp4", **v, "audio_events": [], "visual_events": [], "human_rating_only": True},
                  SAMPLES_DIR / f"{k}.truth.json")


if __name__ == "__main__":
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    build_reels()
    build_open_movies()
