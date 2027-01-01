"""Slack client — two surfaces, one module.

1. **Webhook surface** (Phase 1): posts topic cards and draft cards to #content.
   Unauthenticated, one-way, no bot token required. Ships today.

2. **Bot-token surface** (Phase 1 read-only, Phase 2 interactive): reads
   messages from #content-briefs to ingest as briefs, and (Phase 2) handles
   interactive button callbacks on approval cards.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from ..settings import settings

log = logging.getLogger(__name__)


class SlackClient:
    def __init__(self) -> None:
        self.webhook_url = settings.slack_webhook_url
        self.bot_token = settings.slack_bot_token

    # ---- Webhook (one-way, posts only) ----

    def post_card(self, blocks: list[dict[str, Any]], fallback_text: str) -> bool:
        # #content is now link-only: the only message we send to that channel
        # is the public URL of a freshly-published post. Calendar drafting,
        # calendar regen, morning digest, and packet draft cards all funnel
        # through this method, so silencing it here keeps the channel quiet
        # without having to disable each cron individually.
        log.info("[slack_client] post_card suppressed (#content link-only): %s", fallback_text[:120])
        return True

    # ---- Bot token (read side only in Phase 1) ----

    def _bot_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.bot_token}",
            "Content-Type": "application/json; charset=utf-8",
        }

    def fetch_channel_history(
        self, channel_id: str, oldest_ts: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Read recent messages from a channel. Requires channels:history scope."""
        if not self.bot_token:
            log.warning("SLACK_BOT_TOKEN not set — cannot fetch channel history")
            return []

        params: dict[str, Any] = {"channel": channel_id, "limit": limit}
        if oldest_ts:
            params["oldest"] = oldest_ts

        with httpx.Client(timeout=15) as client:
            r = client.get(
                "https://slack.com/api/conversations.history",
                params=params,
                headers=self._bot_headers(),
            )
            data = r.json()

        if not data.get("ok"):
            log.error("Slack history fetch failed: %s", data.get("error"))
            return []
        return data.get("messages", [])

    def resolve_channel_id(self, channel_name: str) -> str | None:
        """Map a #channel-name to its Slack channel ID. Requires channels:read."""
        if not self.bot_token:
            return None
        channel_name = channel_name.lstrip("#")
        with httpx.Client(timeout=15) as client:
            cursor = None
            while True:
                params: dict[str, Any] = {"limit": 1000}
                if cursor:
                    params["cursor"] = cursor
                r = client.get(
                    "https://slack.com/api/conversations.list",
                    params=params,
                    headers=self._bot_headers(),
                )
                data = r.json()
                if not data.get("ok"):
                    log.error("Slack conversations.list failed: %s", data.get("error"))
                    return None
                for ch in data.get("channels", []):
                    if ch.get("name") == channel_name:
                        return ch.get("id")
                cursor = data.get("response_metadata", {}).get("next_cursor")
                if not cursor:
                    return None

    def resolve_user(self, user_id: str) -> dict[str, Any] | None:
        """Look up a Slack user by ID. Requires users:read."""
        if not self.bot_token:
            return None
        with httpx.Client(timeout=10) as client:
            r = client.get(
                "https://slack.com/api/users.info",
                params={"user": user_id},
                headers=self._bot_headers(),
            )
            data = r.json()
        if not data.get("ok"):
            return None
        return data.get("user")
