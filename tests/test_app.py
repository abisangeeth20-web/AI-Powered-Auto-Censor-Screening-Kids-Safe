"""Smoke tests: every Streamlit page renders without exceptions, plus unit tests
for the rule-based parts.  Run:  python -m pytest -q tests   (or python tests/test_app.py)"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAGES = ["browse", "home", "studio", "review", "player", "dashboard", "insights", "models", "certificates"]


def test_pages_render():
    from streamlit.testing.v1 import AppTest

    for name in PAGES:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.run()
        at.switch_page(f"apps/pages/{name}.py")
        at.run()
        assert not at.exception, f"{name}: {at.exception}"


def test_lexicon():
    from src.audio.profanity import lexicon_score

    assert lexicon_score("you f*cking bastard") == 1.0
    assert lexicon_score("dei loosu") == 0.7
    assert lexicon_score("hello i panni the work") == 0.0
    assert lexicon_score("shellfish and hello") == 0.0


def test_scoring_rules():
    from src.scoring.severity import recommend_certificate, score_segments

    clean = recommend_certificate(score_segments([]), 600)
    assert clean["certificate"] == "U"
    mild = score_segments([{"category": "mild_abuse", "start": 1, "end": 1.5, "confidence": 0.8, "source": "audio"}])
    assert recommend_certificate(mild, 600)["certificate"] == "U"
    vio = score_segments([{"category": "violence", "start": 1, "end": 8, "confidence": 0.8, "source": "vision"}])
    assert recommend_certificate(vio, 600)["certificate"] == "UA"
    strong = score_segments([{"category": "strong_abuse", "start": i * 10, "end": i * 10 + 0.5, "confidence": 0.95,
                              "source": "audio"} for i in range(7)])
    assert recommend_certificate(strong, 600)["certificate"] == "A"
    dismissed = score_segments([{"category": "nudity", "start": 1, "end": 3, "confidence": 0.9, "source": "vision",
                                 "status": "dismissed"}])
    assert recommend_certificate(dismissed, 600)["certificate"] == "U"


def test_manifest_merge():
    from src.certification.manifest import build_manifest

    segs = [{"segment_id": "A", "category": "mild_abuse", "action": "mute", "start": 1, "end": 2, "status": "verified", "severity_score": 1},
            {"segment_id": "B", "category": "strong_abuse", "action": "mute", "start": 1.9, "end": 3, "status": "verified", "severity_score": 4},
            {"segment_id": "C", "category": "violence", "action": "blur", "start": 5, "end": 9, "status": "dismissed", "severity_score": 3}]
    m = build_manifest({"id": "x", "title": "t"}, segs, "UA")
    assert len(m["actions"]) == 1 and m["actions"][0]["segment_ids"] == ["A", "B"]


if __name__ == "__main__":
    for fn in (test_lexicon, test_scoring_rules, test_manifest_merge, test_pages_render):
        fn()
        print("passed", fn.__name__)
