"""DL models / Python functions exposed as LangChain tools (spec step 6).
The orchestrator invokes them through the standard LangChain Runnable
interface (``tool.invoke({...})``), so they can also be handed to any
tool-calling LLM agent."""
from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool

from src.audio.audio_agent import analyze_audio
from src.preprocessing.media import detect_scenes, extract_audio, probe
from src.scoring.severity import recommend_certificate, score_segments
from src.vision.vision_agent import analyze_video

_PROGRESS = {"hook": None}


def set_progress_hook(fn):
    _PROGRESS["hook"] = fn


@tool
def preprocess_tool(video_path: str, work_dir: str) -> dict:
    """Probe the movie, extract mono 16 kHz WAV audio with FFmpeg and split scenes with PySceneDetect."""
    info = probe(video_path)
    wav = extract_audio(video_path, f"{work_dir}/audio.wav")
    scenes = detect_scenes(video_path)
    return {"info": info.__dict__, "wav_path": str(wav) if wav else None, "scenes": scenes}


@tool
def audio_agent_tool(wav_path: Optional[str], language: Optional[str] = None, lite: bool = False,
                     whisper_size: Optional[str] = None) -> dict:
    """Transcribe speech with Whisper (word timestamps) and flag abusive words (word list + toxicity model)."""
    return analyze_audio(wav_path, language=language, prefer_light=lite, whisper_size=whisper_size)


@tool
def vision_agent_tool(video_path: str, work_dir: str, lite: bool = False, scenes: Optional[list] = None) -> dict:
    """Sample frames at 1 fps and flag violence, weapons, smoking/drugs, nudity and gore scenes."""
    return analyze_video(video_path, work_dir, lite=lite, scenes=scenes, progress=_PROGRESS["hook"])


@tool
def scoring_tool(segments: list[dict], duration: float) -> dict:
    """Rule-based severity = weight x confidence x duration x frequency, then U / UA / A / Cuts required."""
    scored = score_segments(segments)
    return {"segments": scored, "recommendation": recommend_certificate(scored, duration)}


ALL_TOOLS = [preprocess_tool, audio_agent_tool, vision_agent_tool, scoring_tool]
