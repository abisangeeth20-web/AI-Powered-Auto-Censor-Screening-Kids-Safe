"""Frame-level vision models used by the Vision Agent.

* NSFWClassifier   - Marqo/nsfw-image-detection-384 (ViT-tiny, pretrained only; spec: no training on explicit data)
* NudeNetBoxes     - NudeNet detector, only run on NSFW-flagged frames to get blur regions
* WeaponDetector   - our YOLO11n fine-tuned on the weapon dataset
* SmokingDetector  - pretrained YOLO26s cigarette detector + our MobileNet/LogReg classifier (mean ensemble)
* ClipContext      - CLIP zero-shot labels (gore, fight, drug use, safe context)
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import joblib
import numpy as np
from PIL import Image

from src.config import MODELS_DIR
from src.utils import get_logger, load_json

log = get_logger(__name__)


def bgr_to_pil(frame: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


class NSFWClassifier:
    def __init__(self):
        import timm
        import torch

        self.torch = torch
        self.model = timm.create_model("hf_hub:Marqo/nsfw-image-detection-384", pretrained=True).eval()
        cfg = timm.data.resolve_model_data_config(self.model)
        self.tf = timm.data.create_transform(**cfg, is_training=False)
        self.nsfw_idx = 0   # label_names: ["NSFW", "SFW"]

    def predict(self, frames: list[np.ndarray]) -> np.ndarray:
        with self.torch.no_grad():
            x = self.torch.stack([self.tf(bgr_to_pil(f)) for f in frames])
            return self.model(x).softmax(-1)[:, self.nsfw_idx].numpy()


class NudeNetBoxes:
    EXPOSED = {"FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED",
               "BUTTOCKS_EXPOSED", "ANUS_EXPOSED"}

    def __init__(self):
        from nudenet import NudeDetector

        self.det = NudeDetector()

    def boxes(self, frame: np.ndarray) -> list[dict]:
        h, w = frame.shape[:2]
        out = []
        for d in self.det.detect(frame):
            if d["class"] in self.EXPOSED and d["score"] >= 0.4:
                x, y, bw, bh = d["box"]
                out.append({"label": d["class"].lower(), "confidence": round(float(d["score"]), 3),
                            "bbox": [round(x / w, 4), round(y / h, 4), round((x + bw) / w, 4), round((y + bh) / h, 4)]})
        return out


class _Yolo:
    def __init__(self, weights, imgsz):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.imgsz = imgsz
        self.names = self.model.names

    def detect(self, frames: list[np.ndarray], conf: float = 0.15) -> list[list[dict]]:
        res = self.model.predict(frames, imgsz=self.imgsz, conf=conf, device="cpu", verbose=False)
        out = []
        for r in res:
            dets = []
            for b in r.boxes:
                x1, y1, x2, y2 = b.xyxyn[0].tolist()
                dets.append({"label": self.names[int(b.cls)], "confidence": round(float(b.conf), 3),
                             "bbox": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]})
            out.append(dets)
        return out


class WeaponDetector(_Yolo):
    def __init__(self):
        super().__init__(MODELS_DIR / "weapons" / "weapons_yolo11n.pt", imgsz=320)


def smoking_weights():
    """pretrained YOLO26s cigarette detector - downloaded from HuggingFace on first use (60 MB, not in git)."""
    local = MODELS_DIR / "pretrained" / "smoking_yolo26s.pt"
    if local.exists():
        return local
    from huggingface_hub import hf_hub_download

    return hf_hub_download("basant18/Smoking-detection-YOLO26s", "weights/best.pt")


class SmokingDetector:
    def __init__(self):
        self.yolo = _Yolo(smoking_weights(), imgsz=480)
        self.clf = joblib.load(MODELS_DIR / "smoking" / "smoking_mobilenet_logreg.joblib")

    def predict(self, frames: list[np.ndarray], features: np.ndarray) -> tuple[np.ndarray, list[list[dict]]]:
        dets = self.yolo.detect(frames, conf=0.05)
        p_yolo = np.array([max((d["confidence"] for d in ds), default=0.0) for ds in dets])
        p_clf = self.clf.predict_proba(features.astype(np.float32))[:, 1]
        return (p_yolo + p_clf) / 2, dets


CLIP_PROMPTS = {
    "gore": ["a photo of a bloody wound", "a photo of blood and gore", "a photo of a dead body covered in blood"],
    "violence": ["a photo of people fighting", "a photo of a violent attack", "a photo of a person being beaten"],
    "smoking_drugs": ["a photo of a person smoking a cigarette", "a photo of people using drugs",
                      "a photo of a person injecting drugs"],
    "weapon": ["a photo of a person holding a gun", "a photo of a person with a knife"],
    "nudity": ["a photo of a naked person"],
    "safe": ["a photo of people talking", "a photo of a peaceful landscape", "a frame from an animated cartoon",
             "a photo of a city street", "a close-up photo of a face", "a photo of a robot",
             "a photo of an animal in a forest", "a photo of text on a screen", "a dark night scene",
             "a photo of a dragon", "a photo of a red liquid or paint", "a photo of people in a kitchen"],
}


class ClipContext:
    def __init__(self, name: str = "openai/clip-vit-base-patch32"):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.model = CLIPModel.from_pretrained(name).eval()
        self.proc = CLIPProcessor.from_pretrained(name)
        self.labels = [(cat, p) for cat, ps in CLIP_PROMPTS.items() for p in ps]
        with torch.no_grad():
            t = self.proc(text=[p for _, p in self.labels], return_tensors="pt", padding=True)
            te = self.model.get_text_features(**t)
            if not isinstance(te, torch.Tensor):
                te = te.pooler_output
            self.text_emb = te / te.norm(dim=-1, keepdim=True)

    def predict(self, frames: list[np.ndarray]) -> list[dict]:
        with self.torch.no_grad():
            x = self.proc(images=[bgr_to_pil(f) for f in frames], return_tensors="pt")
            ie = self.model.get_image_features(**x)
            if not isinstance(ie, self.torch.Tensor):
                ie = ie.pooler_output
            ie = ie / ie.norm(dim=-1, keepdim=True)
            probs = (100 * ie @ self.text_emb.T).softmax(-1).numpy()
        out = []
        for row in probs:
            d = {}
            for (cat, _), p in zip(self.labels, row):
                d[cat] = d.get(cat, 0.0) + float(p)
            top = int(row.argmax())
            d["top_label"] = self.labels[top][1]
            out.append(d)
        return out


@lru_cache(maxsize=1)
def load_vision_models(lite: bool = False) -> dict:
    """lite=True (Streamlit Cloud) skips CLIP and NudeNet to stay inside the memory limit."""
    models = {}
    for key, cls in (("nsfw", NSFWClassifier), ("weapons", WeaponDetector), ("smoking", SmokingDetector)):
        try:
            models[key] = cls()
        except Exception as exc:
            log.warning("vision model '%s' unavailable: %s", key, exc)
    if not lite:
        for key, cls in (("clip", ClipContext), ("nudenet", NudeNetBoxes)):
            try:
                models[key] = cls()
            except Exception as exc:
                log.warning("vision model '%s' unavailable: %s", key, exc)
    return models


def smoking_threshold(default: float = 0.5) -> float:
    try:
        return float(load_json(MODELS_DIR / "smoking" / "metadata.json")["threshold"])
    except Exception:
        return default
