"""Signed Cloudinary upload — host for IG media.

Why this exists: Meta's IG content-publish classifier rejects URLs from our
Postiz uploads and from R2's pub-*.r2.dev with error_subcode 2207052
("Media URI doesn't meet our requirements"). Cloudinary URLs at
res.cloudinary.com/<cloud_name>/image/upload/... pass.

We sign uploads ourselves rather than pulling in the cloudinary SDK; one HTTP
POST and a SHA-1, no extra dependency.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import httpx

from ..settings import settings


class CloudinaryConfigError(RuntimeError):
    """Raised when CLOUDINARY_* env vars are missing."""


def _sign(params: dict[str, str], secret: str) -> str:
    """Cloudinary signature: SHA1 of `k1=v1&k2=v2...` (alphabetized) + secret."""
    canonical = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
    return hashlib.sha1(f"{canonical}{secret}".encode()).hexdigest()


def _upload(
    path: str | Path,
    resource_type: str,
    *,
    public_id: str | None = None,
    folder: str | None = None,
    timeout: float = 120,
) -> str:
    if not (
        settings.cloudinary_cloud_name
        and settings.cloudinary_api_key
        and settings.cloudinary_api_secret
    ):
        raise CloudinaryConfigError(
            "CLOUDINARY_CLOUD_NAME / CLOUDINARY_API_KEY / CLOUDINARY_API_SECRET must be set"
        )

    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"cloudinary upload: {src}")

    params: dict[str, str] = {"timestamp": str(int(time.time()))}
    if public_id:
        params["public_id"] = public_id
    if folder:
        params["folder"] = folder
    signature = _sign(params, settings.cloudinary_api_secret)

    with src.open("rb") as fp:
        files = {"file": (src.name, fp)}
        data = {**params, "api_key": settings.cloudinary_api_key, "signature": signature}
        r = httpx.post(
            f"https://api.cloudinary.com/v1_1/{settings.cloudinary_cloud_name}/{resource_type}/upload",
            files=files,
            data=data,
            timeout=timeout,
        )
        r.raise_for_status()

    return r.json()["secure_url"]


def upload_image(
    path: str | Path, *, public_id: str | None = None, folder: str | None = None
) -> str:
    """Upload a local file to Cloudinary; return the secure_url.

    Raises CloudinaryConfigError if creds aren't set, FileNotFoundError if the
    source file is missing, and httpx.HTTPStatusError on a non-2xx response.
    """
    return _upload(path, "image", public_id=public_id, folder=folder)


def upload_video(
    path: str | Path, *, public_id: str | None = None, folder: str | None = None
) -> str:
    """Upload a video to Cloudinary; return the secure_url.

    Same purpose as upload_image but routes through /video/upload — used for
    IG Reels so Meta's content-publish classifier can fetch the source.
    Larger timeout since videos take longer to ingest server-side.
    """
    return _upload(path, "video", public_id=public_id, folder=folder, timeout=300)
