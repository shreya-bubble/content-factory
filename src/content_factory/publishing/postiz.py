"""Postiz publishing provider — primary backend for LinkedIn + IG + X.

Calls Postiz's public HTTP API at `/public/v1/...`. Verified against v2.21.7
self-hosted on EC2 (2026-04-29). Auth is the raw API key in the Authorization
header (no `Bearer ` prefix). On future upgrades re-check `/public/v1/posts`
payload + `/public/v1/upload` shapes.

IG media routes through Cloudinary, NOT Postiz/R2: Meta's IG content-publish
classifier rejects every URL we host ourselves or on pub-*.r2.dev with
error_subcode 2207052. Cloudinary URLs (res.cloudinary.com) are accepted.
LI/X media still uses Postiz's own /public/v1/upload (different downstream
fetchers, no classifier issue observed).

Fall back to direct Meta Graph API or Typefully if Postiz misbehaves.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from ..settings import settings
from . import cloudinary_uploader
from .base import (
    Channel,
    EngagementMetrics,
    MediaAsset,
    MediaKind,
    PublishingProvider,
    PublishResult,
)

# Auto-engagement features (auto-like, auto-comment, auto-follow) MUST stay off.
# Fake engagement costs a brand its credibility.
POSTIZ_AUTO_ENGAGEMENT_DISABLED = True


# Mime types for media upload. Postiz infers from extension but we send
# explicit content-types for reliability across S3-presigned upload paths.
_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
_VIDEO_MIME = {".mp4": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm"}


@dataclass
class _UploadedMedia:
    """One uploaded asset, identified by (id, public URL).

    For Postiz uploads, `id` is Postiz's media id and `path` is its served URL.
    For Cloudinary uploads, `id` is a synthetic UUID (Postiz doesn't validate
    against its Media table when posting via /public/v1/posts) and `path` is
    the Cloudinary secure_url.
    """

    id: str
    path: str
    kind: MediaKind = "image"


class PostizProvider(PublishingProvider):
    name = "postiz"

    def __init__(self) -> None:
        self.base_url = settings.postiz_base_url.rstrip("/")
        self.api_key = settings.postiz_api_key
        self._channel_ids: dict[str, str] = {
            "linkedin_brand": settings.postiz_channel_linkedin_brand,
            "linkedin_personal": settings.postiz_channel_linkedin_personal,
            "x_personal": settings.postiz_channel_x_personal,
            "instagram_brand": settings.postiz_channel_instagram_brand,
        }

    def supports_channel(self, channel: Channel) -> bool:
        return channel in self._channel_ids and bool(self._channel_ids[channel])

    def _headers(self) -> dict[str, str]:
        return {"Authorization": self.api_key}

    def _json_headers(self) -> dict[str, str]:
        return {**self._headers(), "Content-Type": "application/json"}

    # -------- Media upload ---------------------------------------------------

    def _mime_for(self, asset: MediaAsset) -> str:
        ext = Path(asset.path).suffix.lower()
        if asset.kind == "video":
            return _VIDEO_MIME.get(ext, "video/mp4")
        return _IMAGE_MIME.get(ext, "image/png")

    def _upload_to_cloudinary(self, asset: MediaAsset) -> _UploadedMedia:
        if asset.kind == "video":
            url = cloudinary_uploader.upload_video(asset.path)
        else:
            url = cloudinary_uploader.upload_image(asset.path)
        return _UploadedMedia(id=str(uuid.uuid4()), path=url, kind=asset.kind)

    def _upload_to_postiz(self, asset: MediaAsset) -> _UploadedMedia:
        path = Path(asset.path)
        if not path.exists():
            raise FileNotFoundError(f"Postiz upload: media not found at {asset.path}")

        with path.open("rb") as fp:
            files = {"file": (path.name, fp, self._mime_for(asset))}
            with httpx.Client(timeout=120) as client:
                r = client.post(
                    f"{self.base_url}/public/v1/upload",
                    files=files,
                    headers=self._headers(),
                )
                r.raise_for_status()
                data = r.json()

        media_id = data.get("id") or data.get("mediaId") or data.get("uuid")
        media_path = data.get("path", "")
        if not media_id:
            raise RuntimeError(
                f"Postiz upload returned no media id; payload keys={list(data.keys())}"
            )
        return _UploadedMedia(id=str(media_id), path=str(media_path), kind=asset.kind)

    def _upload_for_channel(self, asset: MediaAsset, channel: Channel) -> _UploadedMedia:
        # IG content publish needs a URL Meta will fetch. Cloudinary works,
        # Postiz/R2 do not. Route ALL IG uploads (image + video) to
        # Cloudinary — Reels were silently failing classifier when sourced
        # from Postiz.
        if channel == "instagram_brand":
            return self._upload_to_cloudinary(asset)
        return self._upload_to_postiz(asset)

    def _upload_all(self, media: list[MediaAsset] | None, channel: Channel) -> list[_UploadedMedia]:
        if not media:
            return []
        return [self._upload_for_channel(m, channel) for m in media]

    # -------- Scheduling -----------------------------------------------------

    def schedule(
        self,
        channel: Channel,
        body: str,
        scheduled_at: datetime,
        *,
        title: str | None = None,
        thread_segments: list[str] | None = None,
        media: list[MediaAsset] | None = None,
        first_comment: str | None = None,
    ) -> PublishResult:
        if not self.supports_channel(channel):
            raise ValueError(f"Postiz not configured for channel {channel!r}")

        uploaded = self._upload_all(media, channel)
        payload = self._build_payload(
            channel, body, title, thread_segments, scheduled_at, uploaded, first_comment
        )

        with httpx.Client(timeout=30) as client:
            r = client.post(
                f"{self.base_url}/public/v1/posts",
                json=payload,
                headers=self._json_headers(),
            )
            r.raise_for_status()
            data = r.json()

        # v2.21.7 returns a list of {postId, integration} pairs.
        post_id = ""
        if isinstance(data, list) and data:
            post_id = str(data[0].get("postId") or data[0].get("id") or "")
        elif isinstance(data, dict):
            post_id = str(data.get("id") or data.get("postId") or "")

        return PublishResult(
            provider_post_id=post_id,
            scheduled_at=scheduled_at,
            url=None,  # IG/LI URL is populated post-publish in `releaseURL`; fetch via DB if needed.
        )

    def publish_now(
        self,
        channel: Channel,
        body: str,
        *,
        title: str | None = None,
        thread_segments: list[str] | None = None,
        media: list[MediaAsset] | None = None,
        first_comment: str | None = None,
    ) -> PublishResult:
        return self.schedule(
            channel,
            body,
            datetime.now(UTC) + timedelta(minutes=1),
            title=title,
            thread_segments=thread_segments,
            media=media,
            first_comment=first_comment,
        )

    def cancel(self, provider_post_id: str) -> bool:
        with httpx.Client(timeout=30) as client:
            r = client.delete(
                f"{self.base_url}/public/v1/posts/{provider_post_id}",
                headers=self._headers(),
            )
            return r.status_code in (200, 204)

    def get_metrics(self, provider_post_id: str) -> EngagementMetrics | None:
        with httpx.Client(timeout=30) as client:
            r = client.get(
                f"{self.base_url}/public/v1/analytics/post/{provider_post_id}",
                headers=self._headers(),
            )
            if r.status_code != 200:
                return None
            data = r.json()

        return EngagementMetrics(
            post_id=provider_post_id,
            pulled_at=datetime.now(UTC),
            impressions=data.get("impressions"),
            reactions=data.get("reactions") or data.get("likes"),
            comments=data.get("comments"),
            reshares=data.get("reshares") or data.get("retweets"),
            link_clicks=data.get("linkClicks"),
            bookmarks=data.get("bookmarks"),
            profile_visits=data.get("profileVisits"),
            raw=data,
        )

    # -------- Payload builder ------------------------------------------------

    def _build_payload(
        self,
        channel: Channel,
        body: str,
        title: str | None,
        thread_segments: list[str] | None,
        scheduled_at: datetime,
        uploaded: list[_UploadedMedia],
        first_comment: str | None,
    ) -> dict[str, Any]:
        """Translate (channel, body, media, ...) into Postiz v2.21.7 /public/v1/posts shape.

        v2.21.7 payload:
            {type, shortLink, date, tags, posts: [
                {integration: {id}, value: [{content, image: [{id, path}]}, ...], settings: {...}}
            ]}

        Each `value[]` entry is one "slide" — for IG carousels, each image is a
        separate value entry. For LI/X with multiple media, all images go in
        the first value entry's `image[]`. X threads use multiple value entries.
        """
        channel_id = self._channel_ids[channel]
        media_dicts = [{"id": m.id, "path": m.path} for m in uploaded]

        # IG public-API post_type is only "post" or "story" in Postiz v2.21.7.
        # Reels are auto-classified by the internal IG provider when the asset
        # is a single .mp4 (it sends `media_type=REELS` to Meta). So we send
        # post_type="post" for both feed posts and Reels — the video extension
        # is the discriminator. Stories not yet wired (would need `"story"`).
        settings_block: dict[str, Any] = {}
        if channel == "instagram_brand":
            settings_block["post_type"] = "post"

        # IG carousel — Postiz's IG provider reads `firstPost.media` (only the
        # first value[] entry) and counts its images for carousel detection.
        # If we send N value entries with 1 image each, Postiz sees 1 image
        # and publishes as a single image (verified 2026-05-01 against Postiz
        # v2.21.7's instagram.provider.ts:540 `firstPost?.media?.length > 1`).
        # Correct shape: ONE value entry with all images in `image[]` and the
        # caption on `content`.
        if channel == "instagram_brand" and len(media_dicts) > 1:
            value = [{"content": body, "image": media_dicts}]

        # X thread (multi-tweet)
        elif thread_segments and channel == "x_personal":
            value = [{"content": s} for s in thread_segments]
            if media_dicts:
                value[0]["image"] = media_dicts

        # Default: single post (LI text+image, IG single image, IG Reel video)
        else:
            entry: dict[str, Any] = {"content": body}
            if media_dicts:
                entry["image"] = media_dicts
            value = [entry]

        post: dict[str, Any] = {
            "integration": {"id": channel_id},
            "value": value,
            "settings": settings_block,
        }
        if first_comment:
            post["firstComment"] = first_comment
        if title:
            post["title"] = title

        return {
            "type": "schedule",
            "shortLink": False,
            "date": scheduled_at.isoformat(),
            "tags": [],
            "posts": [post],
        }
