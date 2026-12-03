"""Small shared helpers: logging, timing, JSON IO, FFmpeg location."""
from __future__ import annotations

import json
import logging
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt="%H:%M:%S")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


@contextmanager
def timer(label: str, store: dict | None = None):
    """Time a block; optionally store seconds in ``store[label]``."""
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    if store is not None:
        store[label] = round(dt, 2)
    get_logger("timer").info("%s took %.1fs", label, dt)


class _NpEncoder(json.JSONEncoder):
    def default(self, o: Any):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, cls=_NpEncoder), encoding="utf-8")
    return path


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ffmpeg_exe() -> str:
    """FFmpeg binary: system one if present, else the one bundled by imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def fmt_ts(sec: float) -> str:
    """Seconds -> HH:MM:SS.s"""
    sec = max(0.0, float(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:04.1f}"


def resolve_output_path(p: str | None) -> Path | None:
    """analysis.json stores keyframes relative to outputs/ so they work on any machine."""
    if not p:
        return None
    from src.config import OUTPUTS_DIR

    path = Path(p)
    return path if path.is_absolute() else OUTPUTS_DIR / path
