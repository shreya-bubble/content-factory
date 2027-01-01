"""Router that picks the right PublishingProvider for a given channel.

Adding a new channel or swapping a provider = edit this file only. Everything
upstream (drafting, scoring, approval) just calls router.schedule(channel, ...).
"""

from __future__ import annotations

from datetime import datetime

from .base import (
    Channel,
    EngagementMetrics,
    MediaAsset,
    PublishingProvider,
    PublishResult,
)
from .postiz import PostizProvider
from .substack import SubstackProvider


class PublishingRouter:
    def __init__(self) -> None:
        self._providers: list[PublishingProvider] = [
            PostizProvider(),
            SubstackProvider(),
        ]

    def _provider_for(self, channel: Channel) -> PublishingProvider:
        for p in self._providers:
            if p.supports_channel(channel):
                return p
        raise ValueError(f"No publishing provider configured for channel {channel!r}")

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
        return self._provider_for(channel).schedule(
            channel,
            body,
            scheduled_at,
            title=title,
            thread_segments=thread_segments,
            media=media,
            first_comment=first_comment,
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
        return self._provider_for(channel).publish_now(
            channel,
            body,
            title=title,
            thread_segments=thread_segments,
            media=media,
            first_comment=first_comment,
        )

    def cancel(self, channel: Channel, provider_post_id: str) -> bool:
        return self._provider_for(channel).cancel(provider_post_id)

    def get_metrics(self, channel: Channel, provider_post_id: str) -> EngagementMetrics | None:
        return self._provider_for(channel).get_metrics(provider_post_id)
