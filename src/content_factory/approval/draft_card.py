"""Slack draft card builder.

Posts a draft preview to #content so anyone can read + approve in-channel.
For Phase 1, interaction is via emoji reaction on the card:
  ✅ approve and schedule (later — needs Postiz setup)
  ✏️ you'll edit in Postiz UI yourself
  🔁 redraft with a threaded note
  ❌ kill
"""

from __future__ import annotations

from typing import Any

import httpx

from ..settings import settings

SLACK_POST_URL = "https://slack.com/api/chat.postMessage"
SLACK_FILES_UPLOAD_URL = "https://slack.com/api/files.upload"


def build_draft_card(draft: dict[str, Any]) -> dict[str, Any]:
    """Block Kit card that previews the hook + first chunk of the body."""
    hook = draft.get("chosen_hook", "")
    body = draft.get("body", "")
    title = draft.get("title", "(no title)")
    confidence = draft.get("draft_confidence", "medium")
    risk_flags = draft.get("risk_flags", [])
    word_count = draft.get("word_count", 0)
    channel = draft.get("channel", "linkedin_brand")
    linkedin_tags = draft.get("linkedin_tags", [])
    em_dash_note = (
        f" · ⚠️ {draft.get('em_dashes_stripped')} em dash(es) were auto-stripped"
        if draft.get("em_dashes_stripped")
        else ""
    )

    channel_label = {
        "linkedin_brand": "LinkedIn page",
        "linkedin_personal": "LinkedIn personal",
        "x_personal": "X",
        "substack_personal": "Substack",
    }.get(channel, channel)

    # Slack Block Kit text limit per block ~3000 chars — use first 800 chars of body as preview
    preview = body[:800]
    if len(body) > 800:
        preview += "\n\n..."

    risk_line = ", ".join(risk_flags) if risk_flags else "none"

    blocks = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": f"✍️ Draft · {channel_label}"},
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"*Title:* {title}\n"
                    f"*Confidence:* {confidence}  ·  *Words:* {word_count}  ·  *Risk flags:* {risk_line}{em_dash_note}"
                ),
            },
        },
        {"type": "divider"},
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*Hook (first 210 chars, LinkedIn preview):*\n> {hook}"},
        },
        {"type": "divider"},
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*Body preview:*\n```\n{preview}\n```"},
        },
    ]

    # LinkedIn tags sidebar — people to @-mention at publish time
    if linkedin_tags:
        lines = []
        for tag in linkedin_tags:
            name = tag.get("name", "")
            url = tag.get("linkedin_url", "")
            if url:
                lines.append(f"• *{name}*: {url}")
            else:
                lines.append(f"• *{name}*: _(LinkedIn URL not yet in team.yaml)_")
        blocks.extend([
            {"type": "divider"},
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        "🔗 *Tag these profiles when you copy-paste to LinkedIn:*\n"
                        + "\n".join(lines)
                    ),
                },
            },
        ])

    blocks.extend([
        {"type": "divider"},
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": (
                        "React ✅ to approve · 🔁 to redraft with a threaded note · ❌ to kill"
                    ),
                }
            ],
        },
    ])
    return {"blocks": blocks, "text": f"Draft: {title}"}


def post_draft_card(channel_id: str, draft: dict[str, Any]) -> str | None:
    card = build_draft_card(draft)

    with httpx.Client(timeout=15) as client:
        r = client.post(
            SLACK_POST_URL,
            headers={
                "Authorization": f"Bearer {settings.slack_bot_token}",
                "Content-Type": "application/json; charset=utf-8",
            },
            json={"channel": channel_id, "text": card["text"], "blocks": card["blocks"]},
        )
        data = r.json()

    if not data.get("ok"):
        print(f"[error] draft card post failed: {data.get('error')}")
        return None

    ts = data.get("ts")

    # Post the full body as a threaded reply so people can read the whole thing
    # without leaving Slack. Bounded at 40k chars per Slack message.
    full_body = draft.get("body", "")
    if ts and full_body:
        with httpx.Client(timeout=15) as client:
            client.post(
                SLACK_POST_URL,
                headers={
                    "Authorization": f"Bearer {settings.slack_bot_token}",
                    "Content-Type": "application/json; charset=utf-8",
                },
                json={
                    "channel": channel_id,
                    "thread_ts": ts,
                    "text": f"*Full draft:*\n\n{full_body[:38000]}",
                },
            )

    # Upload generated image(s) as threaded replies. When a text-overlay
    # variant is present, post it first (it's the scroll-stopper) and the
    # plain image second so reviewers can compare both in-thread.
    if ts:
        overlay_path = draft.get("image_path_overlay")
        plain_path = draft.get("image_path")
        image_prompt = draft.get("image_prompt", "")
        if overlay_path:
            _upload_image_to_thread(
                channel_id, ts, overlay_path, image_prompt, variant="overlay",
            )
        if plain_path:
            _upload_image_to_thread(
                channel_id, ts, plain_path, image_prompt, variant="plain",
            )

    return ts


def _upload_image_to_thread(
    channel_id: str, thread_ts: str, image_path: str, image_prompt: str,
    *, variant: str = "plain",
) -> None:
    """Upload a generated image to the draft card thread.

    `variant` controls the Slack caption — "overlay" labels the text-composited
    scroll-stopper, "plain" labels the bare AI image. Reviewers compare both
    in-thread before approving; the label keeps the two visibly distinct.

    Uses Slack's new 3-step external upload flow (files.getUploadURLExternal
    → PUT → files.completeUploadExternal). The legacy files.upload endpoint
    was retired in 2025 and now returns missing_scope / method_deprecated
    for fresh tokens.
    """
    from pathlib import Path

    path = Path(image_path)
    if not path.exists():
        print(f"  [image-upload] file not found: {image_path}")
        return

    if variant == "overlay":
        header = "*Generated image · with text overlay*"
        title = "Draft companion image (overlay)"
    else:
        header = "*Generated image · plain*"
        title = "Draft companion image (plain)"
    comment = f"{header}\n_Prompt: {image_prompt[:200]}_" if image_prompt else header
    auth = {"Authorization": f"Bearer {settings.slack_bot_token}"}
    file_bytes = path.read_bytes()

    try:
        with httpx.Client(timeout=30) as client:
            # Step 1: ask Slack for an upload URL + file_id
            r1 = client.get(
                "https://slack.com/api/files.getUploadURLExternal",
                headers=auth,
                params={"filename": path.name, "length": len(file_bytes)},
            )
            d1 = r1.json()
            if not d1.get("ok"):
                print(f"  [image-upload] getUploadURL failed: {d1.get('error')}")
                return
            upload_url = d1["upload_url"]
            file_id = d1["file_id"]

            # Step 2: PUT the bytes to that URL (no auth header — it's signed)
            r2 = client.post(
                upload_url,
                content=file_bytes,
                headers={"Content-Type": "image/png"},
            )
            if r2.status_code not in (200, 201):
                print(f"  [image-upload] PUT failed: {r2.status_code} {r2.text[:120]}")
                return

            # Step 3: complete the upload, attaching to the thread
            r3 = client.post(
                "https://slack.com/api/files.completeUploadExternal",
                headers={**auth, "Content-Type": "application/json; charset=utf-8"},
                json={
                    "files": [{"id": file_id, "title": title}],
                    "channel_id": channel_id,
                    "thread_ts": thread_ts,
                    "initial_comment": comment,
                },
            )
            d3 = r3.json()
            if d3.get("ok"):
                print(f"  [image-upload] ✓ uploaded to thread (file_id={file_id})")
            else:
                print(f"  [image-upload] complete failed: {d3.get('error')}")
    except Exception as exc:
        print(f"  [image-upload] error: {exc}")
