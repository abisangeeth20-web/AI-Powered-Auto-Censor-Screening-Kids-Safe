"""Download every public dataset / test movie used by the project (no Kaggle account needed)."""
from __future__ import annotations

import zipfile

import requests
from huggingface_hub import hf_hub_download, snapshot_download

from src.config import RAW_DIR
from src.utils import get_logger

log = get_logger(__name__)

HF_FILES = [
    ("thesofakillers/jigsaw-toxic-comment-classification-challenge", "train.csv", "text/jigsaw_train.csv"),
    ("nikitadesai/hasoc", "traindata-basic.csv", "text/hasoc_train.csv"),
    ("community-datasets/offenseval_dravidian", "tamil/train-00000-of-00001.parquet", "text/dravidian_tamil_train.parquet"),
    ("community-datasets/offenseval_dravidian", "tamil/validation-00000-of-00001.parquet", "text/dravidian_tamil_val.parquet"),
    ("fcakyon/gun-object-detection", "data/train.zip", "detect/gun_train.zip"),
    ("fcakyon/gun-object-detection", "data/valid.zip", "detect/gun_valid.zip"),
] + [("henriquequeirozcunha/rlvs-violence-1fps-v2", f"data/{f}.parquet", f"rlvs/{f}.parquet")
     for f in ("train-00000-of-00002", "train-00001-of-00002", "validation-00000-of-00001", "test-00000-of-00001")]

MOVIES = [
    ("https://download.blender.org/peach/bigbuckbunny_movies/BigBuckBunny_320x180.mp4.zip", "BigBuckBunny_320x180.mp4.zip"),
    ("https://download.blender.org/durian/trailer/sintel_trailer-480p.mp4", "sintel_trailer-480p.mp4"),
    ("https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov", "tears_of_steel_720p.mov"),
    ("https://download.blender.org/demo/movies/ToS/subtitles/TOS-en.srt", "TOS-en.srt"),
]


def _get(url, dst):
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def main():
    import shutil

    for repo, path, dst in HF_FILES:
        out = RAW_DIR / dst
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(hf_hub_download(repo, path, repo_type="dataset"), out)
            log.info("downloaded %s", dst)
    snapshot_download("ccclllwww/smoking_img_final", repo_type="dataset", local_dir=RAW_DIR / "smoking_img")
    for url, name in MOVIES:
        _get(url, RAW_DIR / "movies" / name)
    z = RAW_DIR / "movies" / "BigBuckBunny_320x180.mp4.zip"
    if z.exists():
        zipfile.ZipFile(z).extractall(RAW_DIR / "movies")
        z.unlink()
    log.info("all data in %s", RAW_DIR)


if __name__ == "__main__":
    main()
