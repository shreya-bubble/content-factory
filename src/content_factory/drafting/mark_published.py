"""CLI: mark a draft as published to a real channel.

Used for manual publishes (e.g., you copied a draft into LinkedIn by hand) or
when Postiz isn't wired yet. Once called, the draft's state moves to
'approve' + 'published' and scoring runs know not to re-surface its underlying
atom as a topic card.

Usage:
  python -m content_factory.drafting.mark_published \\
      --draft-id <uuid> --url <linkedin_post_url> \\
      [--published-at "2026-04-15 14:32"] \\
      [--provider-post-id <postiz_or_linkedin_id>]

Or to mark an ATOM as manually published (without a draft ever existing,
e.g. a post written by hand):
  python -m content_factory.drafting.mark_published \\
      --atom-id <atom_id> --channel linkedin_brand --url <url>
"""

from __future__ import annotations

import argparse
import uuid
from datetime import datetime

import psycopg

from ..brain import db as brain_db
from ..settings import settings


def mark_draft_published(
    draft_id: str, url: str, published_at: datetime, provider_post_id: str | None
) -> None:
    sql = """
    UPDATE drafts
       SET decision = 'approve',
           decided_at = COALESCE(decided_at, NOW()),
           published_post_id = COALESCE(%s, published_post_id),
           published_at = %s
     WHERE id = %s
    RETURNING id, title, channel
    """
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (provider_post_id, published_at, draft_id))
            row = cur.fetchone()
    if not row:
        print(f"[mark-published] draft {draft_id} not found")
        return

    print(f"[mark-published] ✓ draft {row[0]} published")
    print(f"    title: {row[1]}")
    print(f"    channel: {row[2]}")
    print(f"    url: {url}")
    print(f"    published_at: {published_at}")


def mark_atom_published_manually(
    atom_id: str, channel: str, url: str, published_at: datetime
) -> None:
    """For when content went out without a factory draft (e.g., a post written by hand).

    Creates a synthetic topic_approval + draft row so the learning loop can
    track the atom as a published post.
    """
    approval_id = uuid.uuid4().hex
    synthetic_draft_id = uuid.uuid4().hex

    with brain_db.connect() as conn:
        # Grab the most recent score for this atom, if any (otherwise skip)
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM atom_scores WHERE atom_id = %s ORDER BY scored_at DESC LIMIT 1",
                (atom_id,),
            )
            row = cur.fetchone()
            if row:
                score_id = row[0]
                cur.execute(
                    """
                    INSERT INTO topic_approvals (id, score_id, final_angle, decision, decided_at)
                    VALUES (%s, %s, 'manual import', 'approve', NOW())
                    """,
                    (approval_id, score_id),
                )
            else:
                approval_id = None

        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO drafts (
                    id, topic_approval_id, channel, angle, title, body,
                    citation_atom_ids, draft_confidence, decision, decided_at,
                    published_post_id, published_at
                ) VALUES (
                    %s, %s, %s, 'manual import', 'manual publish', '(not drafted by factory)',
                    ARRAY[%s], 'high', 'approve', NOW(), %s, %s
                )
                """,
                (synthetic_draft_id, approval_id, channel, atom_id, url, published_at),
            )

    print(f"[mark-published] ✓ atom {atom_id} logged as manually published")
    print(f"    synthetic draft id: {synthetic_draft_id}")
    print(f"    channel: {channel}  url: {url}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--draft-id", help="Existing draft UUID to mark published")
    p.add_argument("--atom-id", help="Atom to mark as manually published (no prior draft)")
    p.add_argument("--channel", help="Channel key (required with --atom-id)")
    p.add_argument("--url", required=True, help="Published URL")
    p.add_argument("--published-at", help="ISO timestamp, defaults to now")
    p.add_argument("--provider-post-id", help="Postiz/LinkedIn post id")
    args = p.parse_args()

    published_at = (
        datetime.fromisoformat(args.published_at) if args.published_at else datetime.now()
    )

    if args.draft_id:
        mark_draft_published(args.draft_id, args.url, published_at, args.provider_post_id)
    elif args.atom_id:
        if not args.channel:
            raise SystemExit("--channel is required when using --atom-id")
        mark_atom_published_manually(args.atom_id, args.channel, args.url, published_at)
    else:
        raise SystemExit("Provide either --draft-id or --atom-id")


if __name__ == "__main__":
    main()
