"""On-disk state for packet posts.

Lightweight JSON store at `state/packets/<date>/<idx>.json`. One file per
post block. The fields capture everything the auto-publish hook + Slack-poller
need to know without a DB schema change.

State machine:

    drafted        — packet card posted to #content, awaiting sign-offs
    signed_off     — all required reviewers ✅, ready to push to Postiz
    scheduled      — pushed to Postiz, awaiting publish
    published      — Postiz reported the post live
    cancelled      — manual kill (anything from rejected reviewer to bad image)
    error          — last action failed, see `last_error`

The packet_signoff_poller writes `signed_off` when all flags clear; the
daily_packet_runner (or auto-publish hook) reads `signed_off`, calls
router.schedule, writes `scheduled` + `provider_post_id`. Postiz webhook (or
post-publish poll) writes `published` + `url`.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from ..settings import REPO_ROOT

PacketStatus = Literal[
    "drafted", "signed_off", "scheduled", "published", "cancelled", "error",
]

STATE_ROOT = REPO_ROOT / "state" / "packets"


@dataclass
class PacketState:
    """One persisted packet post.

    `block_index` is the 0-based H2 position in the day's packet file. Combined
    with `date`, it uniquely identifies a post block for the lifetime of the
    factory; we never reorder packet H2s mid-flight.
    """
    date: str  # "2026-04-26"
    block_index: int
    channel: str  # Channel literal, persisted as str so deserialization is robust
    h2_line: str  # for human debugging only
    scheduled_at_iso: str  # the scheduled IST datetime, ISO 8601
    body: str
    first_comment: str | None = None
    media_paths: list[str] = field(default_factory=list)
    reviewers_required: list[str] = field(default_factory=list)
    status: PacketStatus = "drafted"
    slack_ts: str | None = None  # parent ts of the packet card in #content
    provider_post_id: str | None = None  # Postiz post id once scheduled
    published_url: str | None = None
    last_error: str | None = None
    category: str = ""  # for audit + future routing (e.g. "factual_claim", "lifestyle")
    published_announced: bool = False  # post-publish nudges already fired
    created_at_iso: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at_iso: str = field(default_factory=lambda: datetime.now().isoformat())

    def path(self) -> Path:
        return _path_for(self.date, self.block_index)

    def save(self) -> None:
        self.updated_at_iso = datetime.now().isoformat()
        path = self.path()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write atomically via tmp + rename so a crash mid-write doesn't leave
        # a partially-written JSON file.
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))
        os.replace(tmp, path)


def _path_for(date: str, block_index: int) -> Path:
    return STATE_ROOT / date / f"{block_index:02d}.json"


def load(date: str, block_index: int) -> PacketState | None:
    path = _path_for(date, block_index)
    if not path.exists():
        return None
    raw = json.loads(path.read_text())
    return PacketState(**raw)


def list_for_date(date: str) -> list[PacketState]:
    """Return all persisted packet states for a date, ordered by block_index."""
    day_dir = STATE_ROOT / date
    if not day_dir.exists():
        return []
    items: list[PacketState] = []
    for json_path in sorted(day_dir.glob("*.json")):
        try:
            items.append(PacketState(**json.loads(json_path.read_text())))
        except Exception as exc:
            print(f"[packet_state] failed to load {json_path}: {exc}")
    return items


def list_with_status(status: PacketStatus) -> list[PacketState]:
    """Walk the entire packet state tree and return every entry in `status`.

    Used by the auto-publish hook to find posts that just cleared sign-off,
    and by the daily runner to find stale `drafted` entries past their
    scheduled time.
    """
    if not STATE_ROOT.exists():
        return []
    items: list[PacketState] = []
    for json_path in STATE_ROOT.rglob("*.json"):
        try:
            data = json.loads(json_path.read_text())
            if data.get("status") == status:
                items.append(PacketState(**data))
        except Exception:
            continue
    return items
