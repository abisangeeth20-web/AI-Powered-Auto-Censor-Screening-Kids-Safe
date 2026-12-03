"""Context Verifier agent (LLM / VLM) - re-checks ONLY flagged segments to
reduce false positives (spec key design: DL screens 100 %, LLM reviews flags).

* audio flags  -> Groq LLM gets the word + surrounding transcript lines (one batched call)
* vision flags -> Groq vision model gets the keyframe + detector name + CLIP context
* nudity       -> never sent to an external API (responsible handling); verified
                  locally by agreement of the NSFW classifier, NudeNet boxes and CLIP
Without a Groq key the same decisions are made by transparent rules.
Each segment gets  verifier = {verdict, reason, by}  and status verified / dismissed.
"""
from __future__ import annotations

import base64
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.llm import get_llm, invoke_with_retry, llm_name, parse_json
from src.utils import get_logger, resolve_output_path

log = get_logger(__name__)
MAX_VISION_CALLS = 20
PREFILTER_MAX_DETECTOR = 0.8   # strong detections always go to the VLM
PREFILTER_MAX_CLIP_REL = 0.05

AUDIO_SYSTEM = (
    "You are a film-certification assistant reviewing dialogue flagged by an automatic profanity detector. "
    "Dialogue may be English, Tamil, Hindi, Tanglish or Hinglish. For each item decide if the flagged words are "
    "actually abusive/offensive in context (an insult, slur, swear word or threat), or a false positive "
    "(e.g. 'panni' meaning 'did', 'hell' in 'hello', names, harmless usage). Also give severity: strong "
    "(sexual/caste/gender slurs, f-words, threats) or mild (jerk, idiot, damn, loosu). "
    'Reply ONLY with a JSON list: [{"id": <id>, "offensive": true|false, "severity": "strong|mild", "reason": "<short>"}]'
)
VISION_SYSTEM = (
    "You verify scenes flagged by computer-vision models for a film-certification board. Look at the frame and "
    "decide whether the flagged category is really present. Cartoon/animated or fantasy violence still counts as "
    "violence but say so in the reason. Reply ONLY with JSON: "
    '{"confirmed": true|false, "reason": "<one short sentence>"}'
)


def _rule_audio(seg: dict) -> tuple[bool, str]:
    if seg.get("detector") == "lexicon":
        return True, f"word-list match '{seg.get('term')}'"
    if seg["confidence"] >= 0.8:
        return True, f"toxicity model probability {seg['confidence']:.2f} >= 0.80"
    return False, f"model-only flag with probability {seg['confidence']:.2f} < 0.80"


def _clip_rel(seg: dict) -> float | None:
    ctx = seg.get("clip_context") or {}
    if not ctx:
        return None
    p = ctx.get(seg["category"], 0.0)
    return p / max(p + ctx.get("safe", 0.0), 1e-6)


def _clip_prefilter(seg: dict) -> tuple[bool, str] | None:
    """CLIP / SigLIP-style pre-filter before the VLM: weak detection + CLIP clearly 'safe' -> dismiss locally."""
    rel = _clip_rel(seg)
    if rel is None or seg["category"] == "nudity":
        return None
    if seg.get("peak_confidence", seg["confidence"]) < PREFILTER_MAX_DETECTOR and rel < PREFILTER_MAX_CLIP_REL:
        return False, (f"CLIP pre-filter: scene looks safe ('{seg.get('clip_top_label')}', {seg['category']} "
                       f"share {rel:.2f}) and detector peak {seg.get('peak_confidence', 0):.2f} < {PREFILTER_MAX_DETECTOR}")
    return None


def _rule_vision(seg: dict) -> tuple[bool, str]:
    cat = seg["category"]
    rel = _clip_rel(seg)
    if cat == "nudity":
        # never confirmed by a single model: needs NudeNet exposed-body boxes or CLIP agreement
        boxes = seg.get("nudenet_boxes", 0)
        if boxes and (rel is None or rel >= 0.05):
            return True, f"NSFW classifier {seg['confidence']:.2f} + {boxes} NudeNet exposed-body box(es)"
        if rel is not None and rel >= 0.5:
            return True, f"NSFW classifier {seg['confidence']:.2f} + CLIP nudity share {rel:.2f}"
        return False, f"NSFW classifier only ({seg['confidence']:.2f}); no NudeNet box, CLIP nudity share {rel or 0:.2f}"
    if rel is not None:
        if rel >= 0.3:
            return True, f"CLIP agrees ({cat} share {rel:.2f})"
        if seg.get("peak_confidence", seg["confidence"]) >= 0.9 and rel >= 0.1:
            return True, f"strong detector peak {seg.get('peak_confidence', 0):.2f}, CLIP share {rel:.2f}"
        return False, f"CLIP disagrees ({cat} share {rel:.2f}, top label '{seg.get('clip_top_label')}')"
    if seg["n_hits"] >= 3 and seg["confidence"] >= 0.6:
        return True, f"persistent detection over {seg['n_hits']} frames (no CLIP in lite mode)"
    return False, f"weak evidence (conf {seg['confidence']:.2f}, {seg['n_hits']} frame(s))"


def _img_b64(path: str, width: int = 256) -> str | None:
    """small JPEG (fewer image tokens on the Groq free tier)"""
    import cv2

    p = resolve_output_path(path)
    if not p or not p.exists():
        return None
    img = cv2.imread(str(p))
    if img is None:
        return None
    if img.shape[1] > width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf.tobytes()).decode() if ok else None


def verify_audio(segments: list[dict], transcript_segments: list[dict], use_llm: bool = True) -> None:
    if not segments:
        return
    llm = get_llm() if use_llm else None
    verdicts = {}
    if llm is not None:
        items = []
        for i, s in enumerate(segments):
            si = s.get("segment_index", 0)
            ctx = " / ".join(t["text"] for t in transcript_segments[max(0, si - 1): si + 2])
            items.append({"id": i, "flagged": s.get("word"), "line": s.get("context"), "surrounding": ctx})
        try:
            for k in range(0, len(items), 40):
                reply = invoke_with_retry(llm, [SystemMessage(AUDIO_SYSTEM), HumanMessage(str(items[k:k + 40]))])
                for v in parse_json(reply.content):
                    verdicts[int(v["id"])] = v
        except Exception as exc:
            log.warning("LLM audio verification failed (%s) - using rules", exc)
            verdicts = {}
    for i, s in enumerate(segments):
        v = verdicts.get(i)
        if v is not None:
            ok, reason, by = bool(v.get("offensive")), v.get("reason", ""), llm_name()
            if ok and v.get("severity") in ("strong", "mild"):
                s["category"] = "strong_abuse" if v["severity"] == "strong" else "mild_abuse"
        else:
            (ok, reason), by = _rule_audio(s), "rules"
        s["verifier"] = {"verdict": "confirmed" if ok else "dismissed", "reason": reason, "by": by}
        s["status"] = "verified" if ok else "dismissed"


def verify_vision(segments: list[dict], use_llm: bool = True) -> None:
    llm = get_llm(vision=True) if use_llm else None
    calls = 0
    for s in sorted(segments, key=lambda x: -x["confidence"]):
        verdict = None
        pre = _clip_prefilter(s)
        if pre is not None:
            verdict = (pre[0], pre[1], "clip pre-filter")
        elif llm is not None and s["category"] != "nudity" and calls < MAX_VISION_CALLS:
            b64 = _img_b64(s.get("keyframe", ""))
            if b64:
                calls += 1
                prompt = (f"Flagged category: {s['category']} (detector: {s.get('detector')}, confidence "
                          f"{s['confidence']:.2f}, {s['n_hits']} frames, CLIP top label: {s.get('clip_top_label')}). "
                          f"Is '{s['category'].replace('_', '/')}' really shown?")
                try:
                    reply = invoke_with_retry(llm, [SystemMessage(VISION_SYSTEM), HumanMessage(content=[
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}])])
                    v = parse_json(reply.content)
                    verdict = (bool(v.get("confirmed")), v.get("reason", ""), llm_name(vision=True))
                except Exception as exc:
                    log.warning("VLM verification failed (%s) - rules", str(exc)[:160])
                    if "per day" in str(exc) or "TPD" in str(exc):
                        llm = None          # daily quota used up -> rules for the rest of this movie
        if verdict is None:
            ok, reason = _rule_vision(s)
            verdict = (ok, reason, "rules (local)" if s["category"] == "nudity" else "rules")
        ok, reason, by = verdict
        s["verifier"] = {"verdict": "confirmed" if ok else "dismissed", "reason": reason, "by": by}
        s["status"] = "verified" if ok else "dismissed"


def verify(segments: list[dict], transcript_segments: list[dict], use_llm: bool = True) -> list[dict]:
    verify_audio([s for s in segments if s["source"] == "audio"], transcript_segments, use_llm)
    verify_vision([s for s in segments if s["source"] == "vision"], use_llm)
    n_dis = sum(s["status"] == "dismissed" for s in segments)
    log.info("context verifier: %d segments, %d dismissed as false positives", len(segments), n_dis)
    return segments
