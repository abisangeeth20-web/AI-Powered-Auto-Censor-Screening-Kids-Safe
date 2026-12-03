"""Weapon object detector: YOLO11n fine-tuned on a Roboflow weapon dataset
(grenade / knife / pistol / rifle, CC BY 4.0, mirrored on HuggingFace as
fcakyon/gun-object-detection). Spec metrics: mAP@0.5, Precision, Recall.

Steps: COCO json -> YOLO txt labels; Roboflow 'valid' split is divided 50/50
into val / test so the final numbers come from images never used for model
selection. Smoking uses a pretrained YOLO cigarette detector (evaluated in
src/training/eval_smoking.py) because no open bbox smoking dataset was
available without an account.

Run: python -m src.training.train_detector [--epochs 12] [--imgsz 320]
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import zipfile
from pathlib import Path

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE, RAW_DIR, REPORTS_DIR
from src.utils import get_logger, save_json

log = get_logger(__name__)
YOLO_DIR = PROCESSED_DIR / "weapons_yolo"
CLASSES = ["grenade", "knife", "pistol", "rifle"]


def coco_to_yolo(zip_path: Path, split_map: dict[str, str]):
    z = zipfile.ZipFile(zip_path)
    coco = json.loads(z.read("_annotations.coco.json"))
    cat_map = {c["id"]: CLASSES.index(c["name"]) for c in coco["categories"] if c["name"] in CLASSES}
    anns = {}
    for a in coco["annotations"]:
        if a["category_id"] in cat_map:
            anns.setdefault(a["image_id"], []).append(a)
    stats = {}
    for img in coco["images"]:
        split = split_map(img["file_name"]) if callable(split_map) else split_map
        (YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
        with z.open(img["file_name"]) as src, open(YOLO_DIR / "images" / split / img["file_name"], "wb") as dst:
            shutil.copyfileobj(src, dst)
        W, H = img["width"], img["height"]
        lines = []
        for a in anns.get(img["id"], []):
            x, y, w, h = a["bbox"]
            if w <= 1 or h <= 1:
                continue
            lines.append(f"{cat_map[a['category_id']]} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        (YOLO_DIR / "labels" / split / (Path(img["file_name"]).stem + ".txt")).write_text("\n".join(lines))
        stats[split] = stats.get(split, 0) + 1
    return stats


def prepare() -> Path:
    if (YOLO_DIR / "data.yaml").exists():
        return YOLO_DIR / "data.yaml"
    random.seed(RANDOM_STATE)
    s1 = coco_to_yolo(RAW_DIR / "detect" / "gun_train.zip", "train")
    s2 = coco_to_yolo(RAW_DIR / "detect" / "gun_valid.zip", lambda f: "val" if random.random() < 0.5 else "test")
    yaml = YOLO_DIR / "data.yaml"
    yaml.write_text(f"path: {YOLO_DIR.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                    f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    save_json({"images": {**s1, **s2}, "classes": CLASSES, "source": "fcakyon/gun-object-detection (Roboflow, CC BY 4.0)"},
              PROCESSED_DIR / "weapons_profile.json")
    return yaml


def train(epochs: int, imgsz: int):
    from ultralytics import YOLO

    yaml = prepare()
    model = YOLO("yolo11n.pt")
    model.train(data=str(yaml), epochs=epochs, imgsz=imgsz, batch=16, device="cpu", workers=2,
                project=str(PROCESSED_DIR / "yolo_runs"), name="weapons", exist_ok=True, seed=RANDOM_STATE,
                fliplr=0.5, hsv_v=0.3, patience=5, plots=True, verbose=False, cache="ram", close_mosaic=1)
    best = PROCESSED_DIR / "yolo_runs" / "weapons" / "weights" / "best.pt"
    out = MODELS_DIR / "weapons"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, out / "weapons_yolo11n.pt")
    evaluate(out / "weapons_yolo11n.pt", imgsz, epochs)


def evaluate(weights: Path, imgsz: int = 320, epochs: int | None = None):
    from ultralytics import YOLO

    yaml = prepare()
    m = YOLO(str(weights))
    res = {"model": "yolo11n_weapons", "imgsz": imgsz, "epochs": epochs}
    for split in ("val", "test"):
        r = m.val(data=str(yaml), split=split, imgsz=imgsz, device="cpu", plots=split == "test",
                  project=str(PROCESSED_DIR / "yolo_runs"), name=f"eval_{split}", exist_ok=True, verbose=False)
        per_class = {CLASSES[int(c)]: round(float(r.box.ap50[i]), 4) for i, c in enumerate(r.box.ap_class_index)}
        res[split] = {"mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4),
                      "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
                      "mAP50_per_class": per_class}
    save_json(res, REPORTS_DIR / "metrics" / "detector_weapons.json")
    cm = PROCESSED_DIR / "yolo_runs" / "eval_test" / "confusion_matrix_normalized.png"
    if cm.exists():
        shutil.copy(cm, REPORTS_DIR / "figures" / "weapons_confusion.png")
    for f in ("results.png", "PR_curve.png", "BoxPR_curve.png"):
        p = PROCESSED_DIR / "yolo_runs" / "weapons" / f
        if p.exists():
            shutil.copy(p, REPORTS_DIR / "figures" / f"weapons_{f}")
    log.info("weapons detector: %s", res)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    if a.eval_only:
        evaluate(MODELS_DIR / "weapons" / "weapons_yolo11n.pt", a.imgsz)
    else:
        train(a.epochs, a.imgsz)
