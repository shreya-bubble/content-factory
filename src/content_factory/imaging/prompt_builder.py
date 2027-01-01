"""Turn a content draft into an image generation prompt via Haiku.

Keeps image prompts on-brand using config/brand.yaml. Avoids text-in-image since FLUX.1-schnell
is weak at text rendering — overlays are composed separately if needed.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .. import brand

# Words we never want surfaced in overlay copy (internal jargon). Haiku is told
# not to use them, but we also filter defensively — if any survive, the overlay
# step falls back to template="none" rather than shipping a jargony overlay.
_JARGON_WORDS = {"atom", "atoms", "draft", "signal", "brief", "briefs"}


def _sanitize_overlay_text(text: str) -> str:
    """Apply the same voice rules the post body uses, to the overlay copy.

    Em/en dashes become ", " (matches the hard-strip in drafting.filters).
    Strips surrounding quotes, ellipses, and runs of whitespace. Returns the
    cleaned string — callers decide whether the result is empty-enough to drop.
    """
    if not text:
        return ""
    cleaned = text.strip()
    # Strip wrapping quotes ("...", '...', “...”, '...', “”)
    for q in ('"', "'", "\u201c", "\u201d", "\u2018", "\u2019"):
        if cleaned.startswith(q):
            cleaned = cleaned[1:]
        if cleaned.endswith(q):
            cleaned = cleaned[:-1]
    # Dashes with any surrounding whitespace → ", " (mirrors the spirit of
    # drafting.filters em_dash hard-strip but also absorbs the spaces around
    # the dash, which would otherwise leave " , " floating mid-sentence)
    cleaned = re.sub(r"\s*[\u2014\u2013]\s*", ", ", cleaned)
    # Ellipses → drop entirely, the line must land
    cleaned = cleaned.replace("\u2026", "").replace("...", "")
    # Collapse whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Trim trailing comma/whitespace that the dash-strip may have left
    cleaned = cleaned.rstrip(",; ").strip()
    return cleaned


def _contains_jargon(text: str) -> bool:
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    return any(t in _JARGON_WORDS for t in tokens)

SYSTEM_PROMPT = """\
You are an image prompt engineer for the brand below. Your job is to convert a social media post draft into \
a concise, effective image generation prompt for FLUX.1-schnell (a Stable Diffusion \
variant), AND to pick a short text overlay that will be composited on top of the \
generated image to anchor it to the post's specific claim.

{brand}

BRAND CONSTRAINTS (image):
- Follow the visual style above if one is given. Otherwise warm and natural.
- No text or typography in the image itself (a text overlay is composited separately)
- No logos or brand names
- Prefer real, everyday moments over stock-photo poses

PROMPT STYLE:
- Be specific and visual, not abstract
- Lead with the subject, then setting, then style/mood
- Include lighting and composition cues
- Keep under 120 words
- End with style modifiers: "editorial photography, golden-hour light, shallow depth of field"
- CRITICAL: explicitly leave white space / a softly blurred plain area on the \
  LEFT ~55% of the frame so the text overlay panel has clean backdrop. Subject and \
  busy detail go on the RIGHT side. Say this out loud in the prompt.

OVERLAY — rules:
- Pick ONE template that best matches the post:
  * "pull_quote" — a single punchy line from the post (max 8 words). DEFAULT for \
    most posts. Good for stat-driven, story, or insight posts.
  * "myth_fact" — use only when the post structurally busts a specific myth. \
    Provide "myth" (max 7 words, the wrong idea) and "fact" (max 7 words, the \
    correct idea). Do not force this template if the post is not myth-busting.
  * "none" — use sparingly, only if no short phrase reads well out of context.

OVERLAY VOICE (same voice rules as the post body — violating these makes the \
image look AI-generic):
- No em dashes (—) or en dashes (–). Use a comma or period instead.
- No ellipses (…, ...). The line must land, not trail off.
- No hashtags, no emoji, no quote marks wrapping the phrase.
- No internal jargon. NEVER use the words: "atom", "atoms", "draft", "signal", "brief".
- Sentence case, not ALL CAPS and not Title Case. ("MYTH"/"FACT" labels are \
  rendered separately — do not include them in the text fields.)
- Must read as a complete thought on its own, without the body for context.
- Use plain, human language (no "revolutionary", "game-changing", \
  "unlock", "journey"). Specific numbers and concrete nouns beat abstract claims.

OUTPUT: Return ONLY a JSON object with these keys:
- "prompt": the image generation prompt
- "rationale": one sentence explaining why this image fits the post (for Slack preview)
- "overlay": an object of shape:
    { "template": "pull_quote", "pull_quote": "..." }
    OR { "template": "myth_fact", "myth": "...", "fact": "..." }
    OR { "template": "none" }
"""


def build_image_prompt(
    draft: dict[str, Any],
    *,
    human_image_note: str = "",
) -> dict[str, str]:
    """Generate an image prompt from a draft dict.

    `human_image_note` is optional reviewer feedback (e.g. from a Slack
    mention asking for a regeneration). When present, Haiku is told to
    incorporate it as steering, which is the whole point of the mention-
    based image-regen path — otherwise we'd just produce a near-identical
    image and waste tokens.

    Returns dict with keys: prompt, rationale.
    """
    channel = draft.get("channel", "linkedin_brand")
    title = draft.get("title", "")
    hook = draft.get("chosen_hook", "") or draft.get("hook", "")
    body = draft.get("body", "")
    # Send first 500 chars of body to keep Haiku input small
    body_preview = body[:500] if body else ""

    feedback_block = ""
    if human_image_note.strip():
        feedback_block = (
            f"\n\nREVIEWER FEEDBACK ON THE PREVIOUS IMAGE (treat as binding steering):\n"
            f"{human_image_note.strip()}\n\n"
            f"Generate a meaningfully different image that addresses this feedback. "
            f"Do not produce a near-duplicate of the previous attempt."
        )

    user_msg = f"""\
Channel: {channel}
Title: {title}
Hook: {hook}

Body (first 500 chars):
{body_preview}{feedback_block}

Generate an image prompt that would make a compelling visual companion for this post \
on {_channel_label(channel)}."""

    from ..llm import call_messages

    raw = call_messages(
        messages=[{"role": "user", "content": user_msg}],
        max_tokens=500,
        system=brand.fill(SYSTEM_PROMPT),
        timeout=30.0,
    ).strip()

    # Parse JSON response — handle markdown code fences if present
    cleaned = raw
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: treat entire response as the prompt
        result = {"prompt": raw, "rationale": "auto-generated from draft"}

    overlay = _normalize_overlay(result.get("overlay"), fallback_hook=hook)

    return {
        "prompt": result.get("prompt", raw),
        "rationale": result.get("rationale", ""),
        "overlay": overlay,
    }


def _normalize_overlay(raw: Any, *, fallback_hook: str) -> dict[str, Any]:
    """Coerce Haiku's overlay payload into a known shape.

    If Haiku omits overlay entirely or emits a malformed spec, fall back to a
    pull_quote built from the hook's first sentence (trimmed to 8 words). The
    overlay step is always best-effort — a bad spec should never break drafting.
    """
    if isinstance(raw, dict):
        template = (raw.get("template") or "").strip().lower()
        if template == "pull_quote":
            text = _sanitize_overlay_text(raw.get("pull_quote") or "")
            if text and not _contains_jargon(text):
                return {"template": "pull_quote", "pull_quote": text}
        elif template == "myth_fact":
            myth = _sanitize_overlay_text(raw.get("myth") or "")
            fact = _sanitize_overlay_text(raw.get("fact") or "")
            if myth and fact and not (_contains_jargon(myth) or _contains_jargon(fact)):
                return {"template": "myth_fact", "myth": myth, "fact": fact}
        elif template == "none":
            return {"template": "none"}

    # Fallback: derive a short pull-quote from the hook
    snippet = _sanitize_overlay_text(fallback_hook or "")
    words = snippet.split()
    if not words:
        return {"template": "none"}
    snippet = " ".join(words[:8]).rstrip(".,;:!?")
    if _contains_jargon(snippet):
        return {"template": "none"}
    return {"template": "pull_quote", "pull_quote": snippet}


def _channel_label(channel: str) -> str:
    return {
        "linkedin_brand": "LinkedIn (brand page)",
        "linkedin_personal": "LinkedIn (personal)",
        "x_personal": "X / Twitter",
        "substack_personal": "Substack newsletter",
    }.get(channel, channel)
