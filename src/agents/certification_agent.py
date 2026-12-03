"""Certification agent (LLM) - writes the verdict reasoning, cut list and
report from the rule-based scoring result. The LLM never changes the rating;
it only explains it (keeps DL detection / rules separate from LLM reasoning).
"""
from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.llm import get_llm, invoke_with_retry, llm_name
from src.utils import fmt_ts, get_logger

log = get_logger(__name__)

SYSTEM = (
    "You are the report writer for an AI film-certification board (Indian CBFC style ratings U, UA, A). "
    "You receive the rule-based recommendation and the verified flagged segments. Write a concise markdown report "
    "with sections: '### Verdict' (rating + 2-3 sentence reasoning), '### Key findings' (bullets with timestamps), "
    "'### Cut list / edits' (what to cut or edit, or 'None'), '### Advice for producer' (how to reach a lower rating, "
    "if possible) and '### Kids-Safe mode' (what will be muted / blurred / skipped). Do NOT change the rating. "
    "Never repeat slurs verbatim - mask them like f***."
)


def _mask(w: str | None) -> str:
    if not w:
        return ""
    return " ".join(t if len(t) <= 2 else t[0] + "*" * (len(t) - 2) + t[-1] for t in str(w).split())


def _summary(title: str, rec: dict, segments: list[dict]) -> dict:
    active = [s for s in segments if s["status"] != "dismissed"]
    return {
        "title": title, "recommended_certificate": rec["certificate"], "reasons": rec["reasons"],
        "severity_per_10min": rec["severity_per_10min"], "category_counts": rec["category_counts"],
        "dismissed_false_positives": sum(s["status"] == "dismissed" for s in segments),
        "segments": [{"id": s["segment_id"], "category": s["category"], "time": f"{fmt_ts(s['start'])}-{fmt_ts(s['end'])}",
                      "severity": s["severity_score"], "action": s["action"], "word": _mask(s.get("word"))}
                     for s in sorted(active, key=lambda x: -x["severity_score"])[:40]],
        "cut_list": rec["cut_list"], "cuts_for_UA": rec["cuts_for_UA"][:20],
    }


def template_report(title: str, rec: dict, segments: list[dict]) -> str:
    sm = _summary(title, rec, segments)
    lines = [f"### Verdict\n**{rec['certificate']}** for *{title}*. " + "; ".join(rec["reasons"]) + ".",
             "\n### Key findings"]
    for s in sm["segments"][:15]:
        lines.append(f"- `{s['time']}` **{s['category']}** severity {s['severity']:.1f} -> {s['action']}"
                     + (f" ({s['word']})" if s["word"] else ""))
    if not sm["segments"]:
        lines.append("- No objectionable content confirmed.")
    lines.append("\n### Cut list / edits")
    if rec["cut_list"]:
        lines += [f"- {c['segment_id']}: {c['category']} {fmt_ts(c['start'])}-{fmt_ts(c['end'])}" for c in rec["cut_list"]]
    else:
        lines.append("- None mandatory.")
    lines.append("\n### Advice for producer")
    if rec["cuts_for_UA"]:
        lines.append(f"- To target **UA**, cut/mute {len(rec['cuts_for_UA'])} segment(s): "
                     + ", ".join(f"{c['segment_id']} ({c['category']})" for c in rec["cuts_for_UA"][:10]))
    else:
        lines.append("- No changes needed for the recommended rating.")
    lines.append("\n### Kids-Safe mode")
    acts = {}
    for s in sm["segments"]:
        acts[s["action"]] = acts.get(s["action"], 0) + 1
    lines.append("- " + (", ".join(f"{v} segment(s) {k}d" for k, v in acts.items()) or "nothing to filter"))
    lines.append(f"\n*{sm['dismissed_false_positives']} detector flag(s) were dismissed by the Context Verifier.*")
    return "\n".join(lines)


def write_report(title: str, rec: dict, segments: list[dict], use_llm: bool = True) -> dict:
    llm = get_llm(temperature=0.2) if use_llm else None
    if llm is not None:
        try:
            reply = invoke_with_retry(llm, [SystemMessage(SYSTEM), HumanMessage(json.dumps(_summary(title, rec, segments), default=str))])
            return {"report_md": re.sub(r"<think>.*?</think>", "", reply.content, flags=re.S).strip(), "written_by": llm_name()}
        except Exception as exc:
            log.warning("certification LLM failed (%s) - template report", exc)
    return {"report_md": template_report(title, rec, segments), "written_by": "template (rules)"}
