"""Thin Postgres/pgvector layer. Uses psycopg (v3) synchronously.

Async is overkill for Phase 1 — cron jobs are single-process."""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg
from pgvector.psycopg import register_vector

from ..ingestion.atom import ContentAtom
from ..settings import settings


@contextmanager
def connect() -> Iterator[psycopg.Connection]:
    with psycopg.connect(settings.database_url, autocommit=False) as conn:
        register_vector(conn)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def upsert_atom(conn: psycopg.Connection, atom: ContentAtom) -> None:
    sql = """
    INSERT INTO content_atoms (
        id, source, source_tier, title, body, url, author, published_at,
        topics, focus_drivers, audience_fit, sentiment_to_brand, embedding, raw,
        evidence_tier, approval_status, gap_publishability, gap_type,
        visual_signature
    ) VALUES (
        %(id)s, %(source)s, %(source_tier)s, %(title)s, %(body)s, %(url)s,
        %(author)s, %(published_at)s, %(topics)s, %(focus_drivers)s,
        %(audience_fit)s, %(sentiment_to_brand)s, %(embedding)s, %(raw)s,
        %(evidence_tier)s, %(approval_status)s, %(gap_publishability)s, %(gap_type)s,
        %(visual_signature)s
    )
    ON CONFLICT (id) DO UPDATE SET
        body = EXCLUDED.body,
        title = EXCLUDED.title,
        topics = EXCLUDED.topics,
        focus_drivers = EXCLUDED.focus_drivers,
        audience_fit = EXCLUDED.audience_fit,
        sentiment_to_brand = EXCLUDED.sentiment_to_brand,
        embedding = EXCLUDED.embedding,
        raw = EXCLUDED.raw,
        visual_signature = EXCLUDED.visual_signature,
        ingested_at = NOW()
    """
    params = {
        "id": atom.id,
        "source": atom.source,
        "source_tier": atom.source_tier,
        "title": atom.title,
        "body": atom.body,
        "url": atom.url,
        "author": atom.author,
        "published_at": atom.published_at,
        "topics": atom.topics,
        "focus_drivers": atom.focus_drivers,
        "audience_fit": json.dumps(atom.audience_fit),
        "sentiment_to_brand": atom.sentiment_to_brand,
        "embedding": atom.embedding,
        "raw": json.dumps(atom.raw),
        "evidence_tier": atom.evidence_tier,
        "approval_status": atom.approval_status,
        "gap_publishability": atom.gap_publishability,
        "gap_type": atom.gap_type,
        "visual_signature": json.dumps(atom.visual_signature) if atom.visual_signature is not None else None,
    }
    with conn.cursor() as cur:
        cur.execute(sql, params)


def insert_score(conn: psycopg.Connection, atom_id: str, result: dict[str, Any]) -> int:
    sql = """
    INSERT INTO atom_scores (
        atom_id, brand_fit, audience_resonance, founder_pov_credibility,
        trend_velocity, repeat_risk, composite, suggested_angle, best_channel,
        recommended_template, evidence_atom_ids, rationale
    ) VALUES (
        %(atom_id)s, %(brand_fit)s, %(audience_resonance)s,
        %(founder_pov_credibility)s, %(trend_velocity)s, %(repeat_risk)s,
        %(composite)s, %(suggested_angle)s, %(best_channel)s,
        %(recommended_template)s, %(evidence_atom_ids)s, %(rationale)s
    ) RETURNING id
    """
    best_channel = result.get("best_channel", "linkedin_brand")
    # Map our 4-channel names back to the DB check constraint's legacy 3 options
    # by truncating to the base channel type.
    if best_channel.startswith("linkedin"):
        db_channel = "linkedin"
    elif best_channel.startswith("x_"):
        db_channel = "x"
    elif best_channel == "multi":
        db_channel = "both"
    else:
        db_channel = "linkedin"

    params = {
        "atom_id": atom_id,
        "brand_fit": int(result.get("brand_fit", 0)),
        "audience_resonance": int(result.get("audience_resonance", 0)),
        "founder_pov_credibility": int(result.get("founder_pov_credibility", 0)),
        "trend_velocity": int(result.get("trend_velocity", 0)),
        "repeat_risk": int(result.get("repeat_risk", 0)),
        "composite": float(result.get("_composite", 0)),
        "suggested_angle": result.get("suggested_angle"),
        "best_channel": db_channel,
        "recommended_template": result.get("recommended_template"),
        "evidence_atom_ids": result.get("evidence_atom_ids", []),
        "rationale": result.get("rationale"),
    }
    with conn.cursor() as cur:
        cur.execute(sql, params)
        row = cur.fetchone()
        assert row is not None
        return row[0]


def upsert_topic_approval(
    conn: psycopg.Connection,
    *,
    approval_id: str,
    score_id: int,
    slack_ts: str,
    final_angle: str,
) -> None:
    sql = """
    INSERT INTO topic_approvals (id, score_id, slack_ts, final_angle)
    VALUES (%s, %s, %s, %s)
    ON CONFLICT (id) DO UPDATE SET slack_ts = EXCLUDED.slack_ts
    """
    with conn.cursor() as cur:
        cur.execute(sql, (approval_id, score_id, slack_ts, final_angle))


def mark_topic_approval_decision(
    conn: psycopg.Connection,
    *,
    approval_id: str,
    decision: str,
    note: str | None = None,
) -> None:
    sql = """
    UPDATE topic_approvals
       SET decision = %s, decided_at = NOW(), decision_note = %s
     WHERE id = %s
    """
    with conn.cursor() as cur:
        cur.execute(sql, (decision, note, approval_id))


def fetch_pending_topic_approvals(conn: psycopg.Connection) -> list[dict[str, Any]]:
    sql = """
    SELECT ta.id, ta.slack_ts, ta.final_angle, ta.sent_at,
           s.atom_id, s.best_channel, s.recommended_template, s.suggested_angle
    FROM topic_approvals ta
    JOIN atom_scores s ON s.id = ta.score_id
    WHERE ta.decision IS NULL
    ORDER BY ta.sent_at DESC
    """
    with conn.cursor() as cur:
        cur.execute(sql)
        cols = [d.name for d in cur.description or []]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def insert_draft(conn: psycopg.Connection, draft: dict[str, Any]) -> None:
    """Persist a full draft record. draft dict matches drafts table columns loosely."""
    sql = """
    INSERT INTO drafts (
        id, topic_approval_id, channel, template, angle, title, hook, body,
        citation_atom_ids, draft_confidence, risk_flags, hook_candidates,
        chosen_hook_index, slack_ts, image_prompt, image_path,
        image_path_overlay, image_overlay_spec
    ) VALUES (
        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
    )
    ON CONFLICT (id) DO UPDATE SET
        body = EXCLUDED.body,
        slack_ts = EXCLUDED.slack_ts,
        image_prompt = EXCLUDED.image_prompt,
        image_path = EXCLUDED.image_path,
        image_path_overlay = EXCLUDED.image_path_overlay,
        image_overlay_spec = EXCLUDED.image_overlay_spec
    """
    import json
    overlay_spec = draft.get("image_overlay_spec")
    overlay_spec_json = json.dumps(overlay_spec) if overlay_spec is not None else None
    with conn.cursor() as cur:
        cur.execute(sql, (
            draft["id"],
            draft.get("topic_approval_id"),
            draft["channel"],
            draft.get("template"),
            draft.get("angle", ""),
            draft.get("title"),
            draft.get("hook"),
            draft.get("body", ""),
            draft.get("citations", []),
            draft.get("draft_confidence"),
            draft.get("risk_flags", []),
            json.dumps(draft.get("hook_candidates", [])),
            draft.get("chosen_index"),
            draft.get("slack_ts"),
            draft.get("image_prompt"),
            draft.get("image_path"),
            draft.get("image_path_overlay"),
            overlay_spec_json,
        ))


def mark_draft_decision(
    conn: psycopg.Connection,
    *,
    draft_id: str,
    decision: str,
    note: str | None = None,
) -> None:
    sql = """
    UPDATE drafts
       SET decision = %s, decided_at = NOW(), redraft_note = %s
     WHERE id = %s
    """
    with conn.cursor() as cur:
        cur.execute(sql, (decision, note, draft_id))


def fetch_pending_drafts(conn: psycopg.Connection) -> list[dict[str, Any]]:
    sql = """
    SELECT id, topic_approval_id, channel, title, slack_ts, draft_confidence
    FROM drafts
    WHERE decision IS NULL AND slack_ts IS NOT NULL
    ORDER BY created_at DESC
    """
    with conn.cursor() as cur:
        cur.execute(sql)
        cols = [d.name for d in cur.description or []]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def upsert_content_brief(conn: psycopg.Connection, brief: dict[str, Any]) -> None:
    """Insert a raw brief (Slack/Drive/CLI/email input). Idempotent on id."""
    sql = """
    INSERT INTO content_briefs (
        id, source, author_name, author_slack_id, hashtags, body,
        attachment_urls, received_at, processing_status, atom_id
    ) VALUES (
        %s, %s, %s, %s, %s, %s, %s, to_timestamp(%s), %s, %s
    )
    ON CONFLICT (id) DO NOTHING
    """
    with conn.cursor() as cur:
        cur.execute(sql, (
            brief["id"],
            brief["source"],
            brief.get("author_name"),
            brief.get("author_slack_id"),
            brief.get("hashtags", []),
            brief.get("body", ""),
            brief.get("attachment_urls", []),
            brief.get("received_at"),
            brief.get("processing_status", "pending"),
            brief.get("atom_id"),
        ))


def mark_brief_processed(
    conn: psycopg.Connection,
    brief_id: str,
    *,
    atom_id: str | None,
    status: str = "processed",
    error: str | None = None,
) -> None:
    sql = """
    UPDATE content_briefs
       SET processing_status = %s, processed_at = NOW(),
           atom_id = %s, error_message = %s
     WHERE id = %s
    """
    with conn.cursor() as cur:
        cur.execute(sql, (status, atom_id, error, brief_id))


def brief_id_exists(conn: psycopg.Connection, brief_id: str) -> bool:
    sql = "SELECT 1 FROM content_briefs WHERE id = %s LIMIT 1"
    with conn.cursor() as cur:
        cur.execute(sql, (brief_id,))
        return cur.fetchone() is not None


def fetch_recent_atoms(conn: psycopg.Connection, hours: int = 168) -> list[dict[str, Any]]:
    """Fetch atoms ingested in the last N hours, EXCLUDING any with an active draft.

    "Active draft" = a draft whose decision is NULL (pending) or 'redraft'
    (in-flight regen). When a topic is in flight or was just published, we
    don't want scoring to re-surface it as a topic card.

    Cross-source dedup at the scoring level: when multiple atoms share the
    same body content (Hormonal Blindspot ingested as content_factory_docs +
    gdrive_briefs + gdrive_published_posts = 3 different rows for
    the same content), we keep only ONE canonical per body-hash cluster:
    the most recent one in the highest tier (internal_published > internal_expert
    > internal_product > external_*). This prevents the scorer from posting
    3 identical topic cards.

    Default 168h = 1 week.
    """
    sql = """
    WITH active_draft_atoms AS (
        SELECT DISTINCT s.atom_id
        FROM drafts d
        JOIN topic_approvals ta ON ta.id = d.topic_approval_id
        JOIN atom_scores s ON s.id = ta.score_id
        WHERE d.decision IS NULL OR d.decision = 'redraft'
    ),
    ranked AS (
        SELECT
            c.id, c.source, c.source_tier, c.title, c.body, c.url, c.author,
            c.published_at, c.ingested_at, c.topics, c.focus_drivers, c.audience_fit, c.raw,
            md5(left(c.body, 1500)) AS content_hash,
            CASE c.source_tier
                WHEN 'internal_published' THEN 4
                WHEN 'internal_expert'  THEN 3
                WHEN 'internal_product'   THEN 2
                ELSE 1
            END AS tier_rank,
            row_number() OVER (
                PARTITION BY md5(left(c.body, 1500))
                ORDER BY
                    CASE c.source_tier
                        WHEN 'internal_published' THEN 4
                        WHEN 'internal_expert'  THEN 3
                        WHEN 'internal_product'   THEN 2
                        ELSE 1
                    END DESC,
                    c.ingested_at DESC
            ) AS dedup_rank
        FROM content_atoms c
        WHERE c.ingested_at >= NOW() - INTERVAL '%s hours'
          AND c.duplicate_of IS NULL
          AND c.used = FALSE
          AND c.id NOT IN (SELECT atom_id FROM active_draft_atoms)
    )
    SELECT id, source, source_tier, title, body, url, author, published_at,
           topics, focus_drivers, audience_fit, raw
    FROM ranked
    WHERE dedup_rank = 1
    ORDER BY tier_rank DESC, ingested_at DESC NULLS LAST
    """
    with conn.cursor() as cur:
        cur.execute(sql % hours)
        cols = [d.name for d in cur.description or []]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def find_atom_by_url(conn: Any, source: str, url: str) -> str | None:
    """Return the atom id of an existing row with this (source, url) pair,
    or None if no such row exists.

    Used by the reference-reels poller to short-circuit re-shares of
    the same public URL before paying for transcribe/Gemini."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id FROM content_atoms
            WHERE source = %s AND url = %s
            LIMIT 1
            """,
            (source, url),
        )
        row = cur.fetchone()
    return row[0] if row else None


def mark_atom_used(conn: psycopg.Connection, atom_id: str, also_dups: bool = True) -> int:
    """Mark an atom (and optionally its cross-source content duplicates) as used,
    so future scoring runs skip them. Returns count of atoms marked.

    Called when a topic_approval is created from an atom — i.e., a draft is
    about to be generated. Even if the draft eventually gets killed, we don't
    want the same topic re-surfacing twice in a row.
    """
    if also_dups:
        sql = """
        UPDATE content_atoms
           SET used = TRUE
         WHERE md5(left(body, 1500)) = (
            SELECT md5(left(body, 1500)) FROM content_atoms WHERE id = %s
         )
        """
    else:
        sql = "UPDATE content_atoms SET used = TRUE WHERE id = %s"
    with conn.cursor() as cur:
        cur.execute(sql, (atom_id,))
        return cur.rowcount
