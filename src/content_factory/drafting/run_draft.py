"""CLI: draft a post for a given atom and post the card to Slack.

Usage:
  python -m content_factory.drafting.run_draft \\
    --atom-id <atom_id> \\
    --angle "approved angle from the topic card" \\
    --channel linkedin_brand \\
    --template contrarian_reframe
"""

from __future__ import annotations

import argparse
import os
import uuid

import httpx
import yaml

from ..approval.draft_card import post_draft_card
from ..brain import db as brain_db
from ..imaging.generate import generate_image, is_draw_things_available
from ..imaging.generate_gemini import generate_image_gemini, is_gemini_available
from ..imaging.overlay import compose_overlay
from ..imaging.prompt_builder import build_image_prompt
from ..settings import CONFIG_DIR, settings
from .draft_linkedin import draft_for_atom
from .draft_x import draft_for_atom_x


def _enforce_channel_gate(channel: str) -> str:
    """Clamp the draft channel to the allowed-channels list from config.

    Posting went to the brand LinkedIn only during the week of
    2026-04-21 — personal handles unlock on/after 2026-04-28 pending his
    explicit go-ahead. Scoring still suggests whatever channel it thinks
    fits, but drafting must not honor a suggestion that would post to a
    disabled surface.
    """
    try:
        with open(CONFIG_DIR / "scoring_weights.yaml") as f:
            cfg = yaml.safe_load(f) or {}
        allowed = cfg.get("allowed_channels") or []
    except FileNotFoundError:
        allowed = []
    if allowed and channel not in allowed:
        fallback = allowed[0]
        print(f"[draft] channel gate: {channel!r} not in allowed_channels, overriding to {fallback!r}")
        return fallback
    return channel


def _delete_superseded_draft_cards(channel_id: str, topic_approval_id: str | None) -> None:
    """When regenerating a draft, delete the old Slack card(s) for the same topic.

    Keeps #content clean: never more than one card per approved topic.
    """
    if not topic_approval_id or not settings.slack_bot_token:
        return

    try:
        with brain_db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT slack_ts FROM drafts "
                    "WHERE topic_approval_id = %s AND slack_ts IS NOT NULL "
                    "AND decision IS DISTINCT FROM 'approve'",
                    (topic_approval_id,),
                )
                stale = cur.fetchall()
    except Exception as exc:
        print(f"  [delete-stale] lookup failed: {exc}")
        return

    if not stale:
        return

    stale_ts_list = [row[0] for row in stale if row[0]]
    print(f"  [delete-stale] removing {len(stale_ts_list)} previous draft card(s) from Slack")
    with httpx.Client(timeout=10) as client:
        for ts in stale_ts_list:
            r = client.post(
                "https://slack.com/api/chat.delete",
                headers={"Authorization": f"Bearer {settings.slack_bot_token}"},
                data={"channel": channel_id, "ts": ts},
            )
            data = r.json()
            if not data.get("ok"):
                print(f"    [warn] could not delete ts={ts}: {data.get('error')}")


def _ensure_topic_approval(atom_id: str, angle: str) -> str | None:
    """Create a topic_approval row if one isn't already linked to this atom.

    Background: drafts.topic_approval_id is NOT NULL in schema. The normal
    Phase-1 flow populates it in scoring.run_once when a topic card is
    posted. But manual draft runs (CLI, forced drafts for below-threshold
    atoms) can happen without a prior card, and the crash then orphans a
    Slack draft card because the DB write fails.

    This helper looks up the atom's most recent score row, creates a
    topic_approval tied to it, and leaves `decision` NULL — i.e., it does
    NOT pretend a human approved the topic. The link exists for schema
    integrity only. Decision still gets set by the reaction poller when
    someone actually reacts on the resulting draft card.
    """
    with brain_db.connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT id FROM atom_scores WHERE atom_id = %s "
            "ORDER BY scored_at DESC LIMIT 1",
            (atom_id,),
        )
        row = cur.fetchone()
        if not row:
            print(f"[draft] no atom_scores row for atom={atom_id}; cannot create topic_approval")
            return None
        score_id = row[0]

        approval_id = uuid.uuid4().hex
        brain_db.upsert_topic_approval(
            conn,
            approval_id=approval_id,
            score_id=score_id,
            slack_ts=None,
            final_angle=angle,
        )
    print(f"[draft] created topic_approval id={approval_id} (score_id={score_id}, decision left unset)")
    return approval_id


def run_draft_flow(
    atom_id: str,
    angle: str,
    channel: str,
    template: str,
    topic_approval_id: str | None = None,
    human_redraft_note: str = "",
) -> dict | None:
    """Run the two-stage draft pipeline, persist the draft, and post it to Slack for approval."""

    if not topic_approval_id:
        topic_approval_id = _ensure_topic_approval(atom_id, angle)

    channel = _enforce_channel_gate(channel)

    print(f"[draft] starting for atom={atom_id}")
    print(f"[draft] angle: {angle}")
    print(f"[draft] channel: {channel}, template: {template}")
    if human_redraft_note:
        print(f"[draft] redraft feedback ({len(human_redraft_note)} chars): {human_redraft_note[:120]}")

    if channel == "x_personal":
        draft = draft_for_atom_x(
            atom_id=atom_id,
            angle=angle,
            template=template,
            human_redraft_note=human_redraft_note,
        )
    else:
        draft = draft_for_atom(
            atom_id=atom_id,
            angle=angle,
            channel=channel,
            template=template,
            human_redraft_note=human_redraft_note,
        )
    draft["id"] = uuid.uuid4().hex
    draft["angle"] = angle
    draft["topic_approval_id"] = topic_approval_id
    draft["template"] = template

    print(f"\n[draft] DONE")
    print(f"  title: {draft.get('title')}")
    print(f"  hook: {draft.get('chosen_hook')}")
    print(f"  confidence: {draft.get('draft_confidence')}")
    print(f"  word count: {draft.get('word_count')}")
    print(f"  risk flags: {draft.get('risk_flags')}")
    if draft.get("em_dashes_stripped"):
        print(f"  ⚠️  em dashes stripped: {draft['em_dashes_stripped']}")

    # --- Image generation (Gemini primary, Draw Things fallback) ---
    use_gemini = settings.image_backend == "gemini" and is_gemini_available()
    use_draw_things = not use_gemini and is_draw_things_available()

    if use_gemini or use_draw_things:
        backend_name = "Gemini (Nano Banana)" if use_gemini else "Draw Things (FLUX.1-schnell)"
        print(f"\n[image] generating image prompt via Haiku...")
        try:
            img_prompt_result = build_image_prompt(draft)
            image_prompt = img_prompt_result["prompt"]
            overlay_spec = img_prompt_result.get("overlay")
            print(f"  prompt: {image_prompt[:120]}...")
            print(f"  rationale: {img_prompt_result['rationale']}")
            if overlay_spec:
                print(f"  overlay: {overlay_spec}")

            print(f"[image] generating via {backend_name}...")
            if use_gemini:
                img_result = generate_image_gemini(
                    image_prompt,
                    channel=channel,
                    draft_id=draft["id"],
                )
            else:
                img_result = generate_image(
                    image_prompt,
                    channel=channel,
                    draft_id=draft["id"],
                )
            draft["image_prompt"] = image_prompt
            draft["image_path"] = img_result["image_path"]
            draft["image_overlay_spec"] = overlay_spec
            print(f"  image saved: {img_result['image_path']} ({img_result['elapsed_s']}s)")
        except Exception as exc:
            print(f"  [image] {backend_name} failed (non-fatal): {exc}")
            # Try fallback to Draw Things if Gemini was primary and failed
            if use_gemini and is_draw_things_available():
                print(f"  [image] falling back to Draw Things...")
                try:
                    img_result = generate_image(
                        image_prompt,
                        channel=channel,
                        draft_id=draft["id"],
                    )
                    draft["image_prompt"] = image_prompt
                    draft["image_path"] = img_result["image_path"]
                    draft["image_overlay_spec"] = overlay_spec
                    print(f"  image saved (fallback): {img_result['image_path']}")
                except Exception as exc2:
                    print(f"  [image] fallback also failed (non-fatal): {exc2}")

        # Compose text overlay variant alongside the plain image (best-effort).
        if draft.get("image_path") and draft.get("image_overlay_spec"):
            overlay_path = compose_overlay(draft["image_path"], draft["image_overlay_spec"])
            if overlay_path:
                draft["image_path_overlay"] = overlay_path
                print(f"  overlay saved: {overlay_path}")
            else:
                print(f"  [overlay] no overlay produced (template=none or compose failed)")
    else:
        print(f"\n[image] no image backend available, skipping image generation")

    print(f"\n[draft] posting card to Slack...")
    channel_id = os.environ.get("SLACK_CHANNEL_CONTENT_ID") or ""

    # Delete any previous live card for this topic so Slack never shows
    # multiple draft iterations. Rule: one card per approved topic.
    _delete_superseded_draft_cards(channel_id, topic_approval_id)

    ts = post_draft_card(channel_id, draft)
    if not ts:
        print(f"[draft] ✗ failed to post draft card")
        return None

    print(f"[draft] ✓ posted draft card (ts={ts})")
    draft["slack_ts"] = ts

    # Persist the draft so the reaction poller can detect approvals
    with brain_db.connect() as conn:
        brain_db.insert_draft(conn, draft)
    print(f"[draft] ✓ persisted draft row id={draft['id']}")

    # Anyone's ✅ on the draft card approves it.

    return draft


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--atom-id", required=True)
    p.add_argument("--angle", required=True)
    p.add_argument("--channel", default="linkedin_brand")
    p.add_argument("--template", default="contrarian_reframe")
    p.add_argument("--topic-approval-id", default=None)
    args = p.parse_args()

    run_draft_flow(
        atom_id=args.atom_id,
        angle=args.angle,
        channel=args.channel,
        template=args.template,
        topic_approval_id=args.topic_approval_id,
    )


if __name__ == "__main__":
    main()
