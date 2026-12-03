"""Object storage: AWS S3 when S3_BUCKET + AWS credentials are set, otherwise a
local folder (storage/) with the same key layout, so the code path is identical.

Key layout (spec):
    raw/<movie_id>/<file>              uploaded movies and re-edits
    audio/<movie_id>/audio.wav         extracted audio
    frames/<movie_id>/<t>.jpg          sampled frames
    reports/<movie_id>/analysis.json   full analysis
    manifests/<movie_id>.json          Kids-Safe manifest
    certificates/<cert_id>.pdf         digital certificates
"""
from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path

from src.config import AWS_REGION, S3_BUCKET, STORAGE_DIR
from src.utils import get_logger

log = get_logger(__name__)


class Storage:
    def __init__(self):
        self.backend = "local"
        self.bucket = S3_BUCKET
        if S3_BUCKET:
            try:
                import boto3

                self.s3 = boto3.client("s3", region_name=AWS_REGION)
                self.s3.head_bucket(Bucket=S3_BUCKET)
                self.backend = "s3"
            except Exception as exc:
                log.warning("S3 not reachable (%s) - falling back to local storage", exc)

    def put_file(self, local: str | Path, key: str) -> str:
        if self.backend == "s3":
            self.s3.upload_file(str(local), self.bucket, key)
            return f"s3://{self.bucket}/{key}"
        dst = STORAGE_DIR / key
        dst.parent.mkdir(parents=True, exist_ok=True)
        if Path(local).resolve() != dst.resolve():
            shutil.copy(local, dst)
        return str(dst)

    def put_bytes(self, data: bytes, key: str) -> str:
        if self.backend == "s3":
            self.s3.put_object(Bucket=self.bucket, Key=key, Body=data)
            return f"s3://{self.bucket}/{key}"
        dst = STORAGE_DIR / key
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        return str(dst)

    def get_file(self, key: str, local: str | Path) -> Path:
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "s3":
            self.s3.download_file(self.bucket, key, str(local))
        else:
            shutil.copy(STORAGE_DIR / key, local)
        return local

    def url(self, key: str, expires: int = 3600) -> str:
        if self.backend == "s3":
            return self.s3.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": key},
                                                  ExpiresIn=expires)
        return str(STORAGE_DIR / key)


@lru_cache(maxsize=1)
def get_storage() -> Storage:
    return Storage()
