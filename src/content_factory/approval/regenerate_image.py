"""Image-only regeneration for an existing draft.

Triggered from the mention poller when a reviewer @-mentions the bot in a
draft thread with image-related feedback ("make it less stocky", "no people
this time", etc.). Avoids the full text-redraft path so we don't burn tokens
just to change a picture.

Flow:
  1. Load draft from DB
  2. Re-build the image prompt with the reviewer's feedback as steering
  3. Generate via Gemini
  4. Upload to the draft thread (replaces the previous in-thread image)
  5. Update drafts.image_path / image_prompt
  6. Reply in-thread so the reviewer sees the bot acted
"""

from __future__ import annotations

from typing import Any

from ..brain import db as brain_db
from ..imaging.generate_gemini import generate_image_gemini, is_gemini_available
from ..imaging.overlay import compose_overlay
from ..imaging.prompt_builder import build_image_prompt
from .draft_card import _upload_image_to_thread


def _load_draft(draft_id: str) -> dict[str, Any] | None:
    sql = """
    SELECT id, channel, title, hook, body, slack_ts, image_path, image_prompt,
           image_path_overlay, image_overlay_spec
    FROM drafts WHERE id = %s
    """
    with brain_db.connect() as conn, conn.cursor() as cur:
        cur.execute(sql, (draft_id,))
        row = cur.fetchone()
        if not row:
            return None
        cols = [d.name for d in cur.description or []]
        return dict(zip(cols, row))


def _persist_new_image(
    draft_id: str,
    image_path: str,
    image_prompt: str,
    image_path_overlay: str | None,
    image_overlay_spec: dict[str, Any] | None,
) -> None:
    import json
    sql = """
    UPDATE drafts
       SET image_path = %s,
           image_prompt = %s,
           image_path_overlay = %s,
           image_overlay_spec = %s
     WHERE id = %s
    """
    spec_json = json.dumps(image_overlay_spec) if image_overlay_spec is not None else None
    with brain_db.connect() as conn, conn.cursor() as cur:
        cur.execute(sql, (image_path, image_prompt, image_path_overlay, spec_json, draft_id))


def regenerate_image_for_draft(
    *,
    draft_id: str,
    channel_id: str,
    feedback: str,
) -> dict[str, Any] | None:
    """Regenerate the companion image for `draft_id` using reviewer feedback.

    Returns dict with new image_path + prompt + uploaded slack file_id, or
    None on any failure.
    """
    if not is_gemini_available():
        print(f"[image-regen] Gemini not available — cannot regenerate image for draft {draft_id[:12]}")
        return None

    draft = _load_draft(draft_id)
    if not draft:
        print(f"[image-regen] draft {draft_id[:12]} not found")
        return None

    print(f"[image-regen] draft={draft_id[:12]} feedback={feedback[:80]!r}")

    img_prompt_result = build_image_prompt(draft, human_image_note=feedback)
    image_prompt = img_prompt_result["prompt"]
    overlay_spec = img_prompt_result.get("overlay")
    print(f"[image-regen] new prompt: {image_prompt[:120]}...")

    img = generate_image_gemini(
        image_prompt,
        channel=draft["channel"],
        draft_id=draft_id,
    )
    new_path = img["image_path"]
    print(f"[image-regen] saved {new_path} ({img['elapsed_s']}s)")

    overlay_path = compose_overlay(new_path, overlay_spec) if overlay_spec else None
    if overlay_path:
        print(f"[image-regen] overlay saved: {overlay_path}")

    _persist_new_image(draft_id, new_path, image_prompt, overlay_path, overlay_spec)

    # Upload into the original draft thread so the reviewer sees the new image
    # in the same place they asked for it. Post overlay variant first when
    # present — it's the version most likely to ship.
    if draft.get("slack_ts"):
        feedback_caption = f"Regenerated based on feedback: {feedback[:160]}"
        if overlay_path:
            _upload_image_to_thread(
                channel_id, draft["slack_ts"], overlay_path,
                feedback_caption, variant="overlay",
            )
        _upload_image_to_thread(
            channel_id, draft["slack_ts"], new_path,
            feedback_caption, variant="plain",
        )

    return {
        "image_path": new_path,
        "image_path_overlay": overlay_path,
        "image_prompt": image_prompt,
        "draft_slack_ts": draft.get("slack_ts"),
    }
