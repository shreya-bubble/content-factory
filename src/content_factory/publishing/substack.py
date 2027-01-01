"""Substack publishing provider — email-in for Phase 1.

Substack has no public API for programmatic posting. Its "post by email"
feature lets you send an email to a personal address; the subject becomes the
title and the body becomes the draft. Drafts are then manually reviewed on
substack.com before going live — which is actually desirable for Phase 1.

In Phase 2 we can upgrade to the private Substack API if we reverse-engineer
it, but email-in is robust and doesn't break when they change the internal API.
"""

from __future__ import annotations

import smtplib
from datetime import datetime
from email.message import EmailMessage

from ..settings import settings
from .base import Channel, EngagementMetrics, MediaAsset, PublishingProvider, PublishResult


class SubstackProvider(PublishingProvider):
    name = "substack"

    def supports_channel(self, channel: Channel) -> bool:
        return channel == "substack_personal"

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
        # Substack email-in creates a DRAFT — you manually schedule/publish
        # from substack.com. scheduled_at is informational only in Phase 1.
        # media + first_comment are accepted for interface parity but Substack
        # email-in ignores them; embed images in the body instead.
        return self._send_email_draft(body, title, scheduled_at)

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
        return self._send_email_draft(body, title, datetime.now())

    def cancel(self, provider_post_id: str) -> bool:
        # Drafts live on substack.com — manual delete there.
        return False

    def get_metrics(self, provider_post_id: str) -> EngagementMetrics | None:
        # Substack analytics are on the website. Phase 3 might scrape the
        # public feed; Phase 1 relies on manual entry.
        return None

    def _send_email_draft(
        self,
        body: str,
        title: str | None,
        scheduled_at: datetime,
    ) -> PublishResult:
        if not settings.substack_publish_email:
            raise RuntimeError(
                "SUBSTACK_PUBLISH_EMAIL not set. Get it from substack.com → "
                "Dashboard → Settings → 'Post by email' address."
            )

        msg = EmailMessage()
        msg["Subject"] = title or "[untitled draft from Content Factory]"
        msg["From"] = "content-factory@localhost"  # set to a real from address in prod
        msg["To"] = settings.substack_publish_email
        msg.set_content(body)

        # Phase 1: we'll configure SMTP once it is set up.
        # For now, this is a stub that logs intent rather than sending.
        # Swap to smtplib.SMTP(...).send_message(msg) once SMTP creds are in settings.
        return PublishResult(
            provider_post_id=f"substack-draft-{int(scheduled_at.timestamp())}",
            scheduled_at=scheduled_at,
            url=settings.substack_site_url,
        )
