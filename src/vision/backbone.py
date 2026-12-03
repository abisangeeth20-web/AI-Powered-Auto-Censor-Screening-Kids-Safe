"""Frozen MobileNetV3-Large (ImageNet) feature extractor shared by the
violence model (training + inference). 224x224, ImageNet normalisation.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from src.config import FRAME_SIZE

FEAT_DIM = 960
_TF = transforms.Compose([
    transforms.Resize((FRAME_SIZE, FRAME_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@lru_cache(maxsize=1)
def get_backbone():
    torch.set_num_threads(4)
    m = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    m.classifier = torch.nn.Identity()          # output: pooled 960-d features
    return m.eval()


def to_tensor(img: Image.Image | np.ndarray, flip: bool = False, brightness: float = 1.0) -> torch.Tensor:
    if isinstance(img, np.ndarray):              # OpenCV BGR -> PIL RGB
        img = Image.fromarray(img[:, :, ::-1])
    img = img.convert("RGB")
    if flip:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if brightness != 1.0:
        from PIL import ImageEnhance

        img = ImageEnhance.Brightness(img).enhance(brightness)
    return _TF(img)


@torch.no_grad()
def extract_features(images: list, batch_size: int = 32, **aug) -> np.ndarray:
    model = get_backbone()
    out = []
    for i in range(0, len(images), batch_size):
        x = torch.stack([to_tensor(im, **aug) for im in images[i:i + batch_size]])
        out.append(model(x).numpy().astype(np.float16))
    return np.concatenate(out) if out else np.zeros((0, FEAT_DIM), np.float16)
