"""RLVS -> per-frame MobileNetV3 features (+ flip / brightness augmentation for train).

Input : data/raw/rlvs/*.parquet  (RLVS clips already sampled at 1 fps, 224px images)
Output: data/processed/rlvs_features.npz  (features, video_id, label, split, frame_id, aug)
"""
from __future__ import annotations

import io

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from src.config import PROCESSED_DIR, RAW_DIR
from src.utils import get_logger, save_json
from src.vision.backbone import extract_features

log = get_logger(__name__)


def run():
    feats, vids, labels, splits, fids, augs = [], [], [], [], [], []
    profile = {}
    for f in sorted((RAW_DIR / "rlvs").glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for rb in pf.iter_batches(batch_size=256):
            df = rb.to_pandas()
            imgs = [Image.open(io.BytesIO(x["bytes"])).convert("RGB") for x in df["image"]]
            split = df["split"].iloc[0]
            variants = [("orig", {})]
            if split == "train":   # spec augmentation: flip, brightness
                variants += [("flip", {"flip": True}), ("bright", {"brightness": 1.35})]
            for name, kw in variants:
                feats.append(extract_features(imgs, **kw))
                vids += df.video_id.tolist()
                labels += df.label.tolist()
                splits += df.split.tolist()
                fids += df.frame_id.tolist()
                augs += [name] * len(df)
            log.info("%s: %d frames done (total %d)", f.name, len(df), len(vids))
    X = np.concatenate(feats)
    np.savez_compressed(PROCESSED_DIR / "rlvs_features.npz", X=X, video_id=np.array(vids), label=np.array(labels),
                        split=np.array(splits), frame_id=np.array(fids), aug=np.array(augs))
    vids_a, splits_a, labels_a, augs_a = map(np.array, (vids, splits, labels, augs))
    o = augs_a == "orig"
    for s in ("train", "validation", "test"):
        m = o & (splits_a == s)
        uv = {v: l for v, l in zip(vids_a[m], labels_a[m])}
        profile[s] = {"frames": int(m.sum()), "videos": len(uv), "violent_videos": int(sum(uv.values()))}
    profile["video_overlap_train_test"] = len(set(vids_a[o & (splits_a == "train")]) & set(vids_a[o & (splits_a == "test")]))
    save_json(profile, PROCESSED_DIR / "rlvs_profile.json")
    log.info("profile %s", profile)


if __name__ == "__main__":
    run()
