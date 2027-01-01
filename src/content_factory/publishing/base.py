"""PublishingProvider — the adapter interface every publishing backend implements.

Phase 1 ships with a Postiz primary implementation and a Substack email-in stub.
Typefully remains available as a fallback if Postiz proves flaky in week 1.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

Channel = Literal[
    "linkedin_brand",
    "linkedin_personal",
    "x_personal",
    "substack_personal",
    "instagram_brand",
]


MediaKind = Literal["image", "video"]


@dataclass
class MediaAsset:
    """One piece of media to attach to a post.

    For carousels (IG, LI), pass multiple MediaAssets in display order. For
    Reels/Stories pass a single video. For text posts with a hero image pass a
    single image.
    """
    path: str  # local file path; provider uploads to its media endpoint
    kind: MediaKind = "image"
    alt_text: str | None = None


@dataclass
class PublishResult:
    provider_post_id: str
    scheduled_at: datetime
    url: str | None = None


@dataclass
class EngagementMetrics:
    post_id: str
    pulled_at: datetime
    impressions: int | None = None
    reactions: int | None = None
    comments: int | None = None
    reshares: int | None = None
    link_clicks: int | None = None
    bookmarks: int | None = None
    profile_visits: int | None = None
    raw: dict | None = None


@dataclass
class PostSpec:
    """A single post extracted from a markdown packet, ready to schedule.

    The packet ingestor produces these; the router consumes them. Lives at
    base.py so any provider can accept it without an import cycle.
    """
    channel: Channel
    body: str
    scheduled_at: datetime
    title: str | None = None
    media: list[MediaAsset] = field(default_factory=list)
    first_comment: str | None = None
    thread_segments: list[str] | None = None  # for X threads, IG carousel slide captions
    reviewers_required: list[str] = field(default_factory=list)  # Slack user IDs
    source_packet_path: str | None = None  # back-reference for debugging


class PublishingProvider(ABC):
    """Contract every publishing backend must implement."""

    name: str

    @abstractmethod
    def supports_channel(self, channel: Channel) -> bool: ...

    @abstractmethod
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
    ) -> PublishResult: ...

    @abstractmethod
    def publish_now(
        self,
        channel: Channel,
        body: str,
        *,
        title: str | None = None,
        thread_segments: list[str] | None = None,
        media: list[MediaAsset] | None = None,
        first_comment: str | None = None,
    ) -> PublishResult: ...

    @abstractmethod
    def cancel(self, provider_post_id: str) -> bool: ...

    @abstractmethod
    def get_metrics(self, provider_post_id: str) -> EngagementMetrics | None:
        """Return None if metrics not available (e.g., X without paid API tier)."""
        ...
