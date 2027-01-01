"""Semantic retrieval helpers for drafting.

Pulls the top-N atoms similar to a target atom (for the evidence pool) and
the voice anchor from config/channels/<channel>.yaml.
"""

from __future__ import annotations

from typing import Any

import psycopg
import yaml

from .. import brand
from ..settings import CONFIG_DIR


def retrieve_evidence_pool(
    conn: psycopg.Connection, target_atom_id: str, limit: int = 15
) -> list[dict[str, Any]]:
    """Return atoms most semantically similar to the target (excluding the target itself)."""
    sql = """
    WITH target AS (
        SELECT embedding FROM content_atoms WHERE id = %s
    )
    SELECT
        c.id, c.source, c.source_tier, c.title,
        substring(c.body FROM 1 FOR 600) AS body_preview,
        1 - (c.embedding <=> (SELECT embedding FROM target)) AS similarity
    FROM content_atoms c, target
    WHERE c.id != %s
      AND c.embedding IS NOT NULL
      AND (SELECT embedding FROM target) IS NOT NULL
    ORDER BY c.embedding <=> (SELECT embedding FROM target)
    LIMIT %s
    """
    with conn.cursor() as cur:
        cur.execute(sql, (target_atom_id, target_atom_id, limit))
        cols = [d.name for d in cur.description or []]
        return [dict(zip(cols, row, strict=False)) for row in cur.fetchall()]


def fetch_target_atom(conn: psycopg.Connection, atom_id: str) -> dict[str, Any] | None:
    sql = """
    SELECT id, source, source_tier, title, body, author,
           topics, focus_drivers, audience_fit
    FROM content_atoms
    WHERE id = %s
    """
    with conn.cursor() as cur:
        cur.execute(sql, (atom_id,))
        row = cur.fetchone()
        if not row:
            return None
        cols = [d.name for d in cur.description or []]
        return dict(zip(cols, row, strict=False))


def load_voice_anchor(channel: str) -> str:
    """Return the locked voice anchor text for the target channel."""
    # Channel configs live under config/channels/<channel>.yaml and carry
    # voice anchors + strategy playbook + packet contract in one file.
    # Substack currently reuses the LinkedIn anchor until its own file exists.
    filename = {
        "linkedin_brand": "channels/linkedin.yaml",
        "linkedin_personal": "channels/linkedin.yaml",
        "x_personal": "voice_x.yaml",
        "substack_personal": "channels/linkedin.yaml",
    }.get(channel, "channels/linkedin.yaml")

    with open(CONFIG_DIR / filename) as f:
        data = yaml.safe_load(f)

    anchors = data.get("anchors", [])
    if isinstance(anchors, list):
        for a in anchors:
            if isinstance(a, dict) and a.get("status") == "locked":
                return a.get("full_text", "")
    return ""


def load_banned_claims_block() -> str:
    with open(CONFIG_DIR / "taxonomy.yaml") as f:
        data = yaml.safe_load(f)
    bc = data.get("banned_claims", {})
    # Flatten hard-banned phrases into a single bullet list for the prompt
    lines = ["HARD BANNED (never appear in output):"]
    hard = bc.get("hard_banned", {})
    for _category, phrases in hard.items():
        for p in phrases:
            lines.append(f"  - {p}")
    rules = data.get("claim_rules") or []
    if rules:
        lines.append("")
        lines.append("RULES:")
        lines.extend(f"  - {r}" for r in rules)
    return "\n".join(lines)


def format_evidence_pool(pool: list[dict[str, Any]]) -> str:
    lines = []
    for i, atom in enumerate(pool, 1):
        sim = atom.get("similarity", 0)
        lines.append(
            f"[{i}] atom_id={atom['id']} similarity={sim:.2f} tier={atom['source_tier']}\n"
            f"    title: {atom.get('title', '')}\n"
            f"    preview: {(atom.get('body_preview', '') or '')[:400]}"
        )
    return "\n".join(lines)


def format_atom_summary(atom: dict[str, Any]) -> str:
    author = atom.get("author") or "(no named author)"
    return (
        f"atom_id: {atom['id']}\n"
        f"source: {atom['source']} (tier={atom['source_tier']})\n"
        f"author: {author}\n"
        f"title: {atom.get('title', '')}\n"
        f"topics: {atom.get('topics', [])}\n"
        f"focus_drivers: {atom.get('focus_drivers', [])}\n"
        f"body:\n{(atom.get('body', '') or '')[:3000]}"
    )


def build_author_credit_block(atom: dict[str, Any]) -> str:
    """Return a block telling the drafting model how to credit the source atom's author."""
    author = (atom.get("author") or "").strip()
    if not author:
        return (
            "This source has no named author, so do not credit it to anyone."
        )

    team = _load_team_config()
    member = None
    author_lower = author.lower()
    for d in team.get("team") or []:
        display = (d.get("display_name") or "").lower()
        real = (d.get("real_name") or "").lower()
        if author_lower in (display, real) or author_lower.replace("dr ", "") in display.replace(
            "dr ", ""
        ):
            member = d
            break

    if member:
        full_name = member.get("real_name") or member.get("display_name", "")
        short_name = member.get("display_name", "")
        return (
            f"The source atom is authored by **{full_name}** (display: {short_name}, "
            f"{brand.name()} team). You MUST credit them by name in the body where "
            f"referring to this work. Use the full name '{full_name}' on the FIRST "
            f"mention in the post, then '{short_name}' for all subsequent references. "
            f"DO NOT invent or guess any other surname or middle name. The full name "
            f"as stored above is canonical, do not modify it."
        )

    # Author is set but not a known team member 
    return (
        f"The source atom is authored by **{author}** ({brand.name()} team). Credit them "
        f"by name in the body where referring to their work."
    )


def _load_team_config() -> dict[str, Any]:
    import yaml

    with open(CONFIG_DIR / "team.yaml") as f:
        return yaml.safe_load(f)


def linkedin_tags_for_author(atom: dict[str, Any]) -> list[dict[str, str]]:
    """Return [{name, linkedin_url}] for the source's author, to tag at publish time."""
    author = (atom.get("author") or "").strip()
    if not author:
        return []
    team = _load_team_config()
    author_lower = author.lower()
    tags: list[dict[str, str]] = []
    for d in team.get("team") or []:
        display = (d.get("display_name") or "").lower()
        if author_lower in display or author_lower.replace("dr ", "") in display.replace("dr ", ""):
            url = d.get("linkedin_profile_url") or ""
            tags.append(
                {
                    "name": d.get("display_name", ""),
                    "linkedin_url": url,
                }
            )
    return tags
