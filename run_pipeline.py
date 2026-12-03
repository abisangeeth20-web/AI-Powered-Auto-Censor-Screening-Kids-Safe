"""Reproduce the whole project end to end.

    python run_pipeline.py                       # all steps
    python run_pipeline.py --steps text violence # selected steps
    python run_pipeline.py --steps system --no-llm

Steps (in order):
    download   public datasets + Blender test movies
    text       clean / balance / split toxicity data, train + compare 5 toxicity models
    violence   MobileNetV3 features for RLVS, train + compare violence models
    smoking    smoking classifier + pretrained cigarette detector evaluation
    detector   YOLO11n weapon detector training + mAP evaluation
    media      build test reels with ground truth + trimmed open movies
    eda        exploratory analysis figures
    asr        Whisper WER (tiny / base / small)
    system     screen all test movies with the multi-agent pipeline -> system metrics
    notebook   build + execute the walkthrough notebook
"""
from __future__ import annotations

import argparse
import subprocess
import sys

STEPS = ["download", "text", "violence", "smoking", "detector", "media", "eda", "asr", "system", "notebook"]


def run(step: str, no_llm: bool):
    if step == "download":
        from src.training.download_data import main
        main()
    elif step == "text":
        from src.training import prepare_text
        prepare_text.build()
        subprocess.run([sys.executable, "-m", "src.training.train_toxicity"], check=True)
    elif step == "violence":
        from src.training import prepare_violence, train_violence
        prepare_violence.run()
        train_violence.main()
    elif step == "smoking":
        from src.training import eval_smoking
        eval_smoking.main()
    elif step == "detector":
        from src.training import train_detector
        train_detector.train(epochs=12, imgsz=320)
    elif step == "media":
        from src.training import build_test_media
        build_test_media.build_reels()
        build_test_media.build_open_movies()
    elif step == "eda":
        from src import eda
        from src.training import draw_architecture
        eda.main()
        draw_architecture.main()
    elif step == "asr":
        from src.training import eval_asr
        eval_asr.run()
    elif step == "system":
        from src.training import eval_system
        eval_system.main(use_llm=not no_llm, whisper="base")
    elif step == "notebook":
        subprocess.run([sys.executable, "notebooks/build_notebook.py"], check=True)
        subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "notebooks/Censor_Pipeline_Walkthrough.ipynb"], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", default=STEPS, choices=STEPS)
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    for s in [s for s in STEPS if s in a.steps]:
        print(f"===== {s} =====", flush=True)
        run(s, a.no_llm)
