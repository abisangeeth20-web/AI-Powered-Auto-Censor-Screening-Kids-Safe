"""Step 2 - Preprocessing: FFmpeg audio extraction, OpenCV frame sampling,
PySceneDetect scene split, perceptual hashes (used by revalidation)."""
from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.config import AUDIO_SR, FRAME_FPS
from src.utils import ffmpeg_exe, get_logger

log = get_logger(__name__)


@dataclass
class VideoInfo:
    path: str
    duration: float
    fps: float
    width: int
    height: int
    frames: int
    has_audio: bool
    sha256: str


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def has_audio_stream(path: str | Path) -> bool:
    out = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                         encoding="utf-8", errors="ignore")
    return "Audio:" in out.stderr


def probe(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return VideoInfo(str(path), round(n / fps, 3) if fps else 0.0, fps, w, h, n, has_audio_stream(path), file_sha256(path))


def extract_audio(video: str | Path, out_wav: str | Path, sr: int = AUDIO_SR) -> Path | None:
    """Mono 16 kHz PCM WAV (Whisper input). Returns None when the video has no audio."""
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if not has_audio_stream(video):
        return None
    cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1",
           "-ar", str(sr), "-c:a", "pcm_s16le", str(out_wav)]
    subprocess.run(cmd, check=True)
    return out_wav


def sample_frames(video: str | Path, fps: float = FRAME_FPS, max_side: int = 640):
    """Yield (timestamp_sec, BGR frame) sampled at ``fps`` frames per second."""
    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(vfps / fps)))
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                h, w = frame.shape[:2]
                s = max_side / max(h, w)
                if s < 1:
                    frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                yield round(idx / vfps, 3), frame
        idx += 1
    cap.release()


def detect_scenes(video: str | Path, threshold: float = 27.0) -> list[tuple[float, float]]:
    """PySceneDetect ContentDetector -> [(start, end), ...] in seconds."""
    try:
        from scenedetect import ContentDetector, detect

        scenes = detect(str(video), ContentDetector(threshold=threshold), show_progress=False)
        out = [(s.get_seconds(), e.get_seconds()) for s, e in scenes]
        if out:
            return out
    except Exception as exc:  # pragma: no cover - fallback keeps pipeline running
        log.warning("scene detection failed (%s) - using whole video as one scene", exc)
    return [(0.0, probe(video).duration)]


def audio_rms_db(wav_path: str | Path | None, n_seconds: int) -> list[float]:
    """Loudness per second (dBFS) - audio fingerprint used to spot muted / replaced dialogue."""
    if wav_path is None or not Path(wav_path).exists():
        return [-90.0] * n_seconds
    import wave

    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    out = []
    for i in range(n_seconds):
        chunk = x[i * sr:(i + 1) * sr]
        rms = float(np.sqrt(np.mean(chunk ** 2))) if len(chunk) else 0.0
        out.append(round(20 * np.log10(max(rms, 1e-5)), 1))
    return out


def cut_clip(video: str | Path, start: float, end: float, out_path: str | Path) -> Path:
    """Re-encode [start, end] into a small clip (used to re-analyse changed segments)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(video),
           "-t", f"{max(0.5, end - start):.3f}", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
           "-c:a", "aac", "-b:a", "128k", str(out_path)]
    subprocess.run(cmd, check=True)
    return out_path


def average_hash(frame: np.ndarray, size: int = 8) -> int:
    """64-bit perceptual hash of a frame (robust to re-encoding)."""
    g = cv2.cvtColor(cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    bits = (g > g.mean()).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")
