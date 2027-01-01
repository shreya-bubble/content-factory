"""Calendar-row → draft. The calendar-driven entrypoint.

Unlike drafting/draft_linkedin.py (atom-driven, DB-heavy, Hook Lab + Deliver
two-stage), this is a lightweight single-stage drafter built for the
calendar queue:

  Calendar row → brief + handle + format + template
       ↓
  Load voice anchor + playbook from config/channels/<channel>.yaml
       ↓
  Compose prompt
       ↓
  Claude via Bedrock (content_factory.llm.call_messages)
       ↓
  voice_check → redraft up to 2x on violations → hard-strip em/en/ellipsis
       ↓
  Return DraftResult

v1 is LinkedIn-only — Substack/Instagram/X channel yamls land later. The
entrypoint raises NotImplementedError for channels with no config yet, so
the scheduler skips cleanly.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

import yaml

from .. import brand
from ..llm import call_messages
from ..settings import CONFIG_DIR
from .crawler_citations import (
    Citation,
    find_citations,
    format_citations_block,
)
from .voice_check import (
    CheckResult,
    build_redraft_note,
    fix_fixable,
)
from .voice_check import (
    check as voice_check,
)

log = logging.getLogger(__name__)

MAX_REDRAFTS = 2  # each redraft is a full Claude call; cap the cost
MAX_TOKENS = 3500
CITATION_K = 3  # per-brief crawler search depth; keeps HTTP cost bounded


@dataclass
class DraftResult:
    draft: str
    handle: str
    format_key: str
    template: str
    brief: str
    voice_violations_initial: list[str] = field(default_factory=list)
    voice_violations_final: list[str] = field(default_factory=list)
    hard_strips: list[str] = field(default_factory=list)
    redraft_attempts: int = 0
    confidence: str = "medium"  # "high" | "medium" | "low"
    citation_urls: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.voice_violations_final


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def draft_from_brief(
    handle: str,
    format_key: str,
    template: str,
    brief: str,
    *,
    extra_context: str = "",
    cite: bool = True,
    niche_slug: str | None = None,
) -> DraftResult:
    """Produce a draft for one calendar row.

    handle: e.g. "linkedin_brand", "linkedin_personal"
    format_key: the calendar's Format cell, lowercased (e.g. "text post",
                "carousel", "notes (3)")
    template: inferred template hint (e.g. "spiky_pov", "bip", "carousel")
    brief: the calendar row's Content cell verbatim
    extra_context: optional free-form context (e.g. yesterday's post link,
                   atom body, your notes) to weave in
    cite: when True (default), pull top-k crawler citations for the brief and
          inline them into the prompt as an Evidence block. Set False for
          announcement / milestone briefs that have no factual claims.
    niche_slug: override the default crawler niche (CRAWLER_DEFAULT_NICHE_SLUG).
    """
    channel_file = _handle_to_channel_file(handle)
    config_path = CONFIG_DIR / "channels" / channel_file
    if not config_path.exists():
        raise NotImplementedError(
            f"No config for handle '{handle}' at {config_path}. "
            f"Create the channel yaml before calendar-driven drafts."
        )
    channel_cfg = yaml.safe_load(config_path.read_text()) or {}

    citations: list[Citation] = []
    if cite:
        # find_citations fails soft on missing key / 4xx / network → returns [].
        # An empty list just means "no Evidence block" — identical to old behavior.
        citations = find_citations(brief, niche_slug=niche_slug, k=CITATION_K)
        if citations:
            log.info("crawler: %d citation(s) attached to draft for %s", len(citations), handle)

    prompt = _build_prompt(
        handle=handle,
        format_key=format_key,
        template=template,
        brief=brief,
        extra_context=extra_context,
        channel_cfg=channel_cfg,
        citations=citations,
    )

    log.info("drafting for %s (format=%s, template=%s)", handle, format_key, template)
    draft = _call(prompt)

    # Voice-rule pass with redraft loop — cross-channel rules + this channel's
    # forbidden CTAs (e.g. 'DM me' on LI) + this channel's brand-voice forbidden
    # phrases. The channel pass is critical: 'DM me' slipped through without it.
    initial = voice_check(draft, channel_cfg=channel_cfg)
    redrafts = 0
    last_result: CheckResult = initial
    while last_result.violations and redrafts < MAX_REDRAFTS:
        redrafts += 1
        log.info("voice violations found (attempt %d/%d), redrafting", redrafts, MAX_REDRAFTS)
        redraft_prompt = (
            prompt + "\n\n" + build_redraft_note(last_result) + "\n\nPrevious draft:\n\n" + draft
        )
        draft = _call(redraft_prompt)
        last_result = voice_check(draft, channel_cfg=channel_cfg)

    # Final hard-strip of MECHANICAL violations that survived redrafts
    # (em/en dashes, ellipses — safe to auto-replace). Channel forbidden
    # phrases like 'DM me' are NOT hard-stripped; they mean the draft is
    # low-confidence and needs human review.
    hard_strips: list[str] = []
    if last_result.violations:
        cleaned, applied = fix_fixable(draft)
        if applied:
            draft = cleaned
            hard_strips = applied
            last_result = voice_check(draft, channel_cfg=channel_cfg)  # re-scan after strip

    # Confidence:
    #  high — clean on first pass
    #  medium — cleaned via redraft or hard-strip, ends clean
    #  low — still has banned_jargon after all passes (jargon can't be auto-stripped)
    if initial.ok:
        confidence = "high"
    elif last_result.ok:
        confidence = "medium"
    else:
        confidence = "low"

    return DraftResult(
        draft=draft,
        handle=handle,
        format_key=format_key,
        template=template,
        brief=brief,
        voice_violations_initial=[v.rule for v in initial.violations],
        voice_violations_final=[v.rule for v in last_result.violations],
        hard_strips=hard_strips,
        redraft_attempts=redrafts,
        confidence=confidence,
        citation_urls=[c.url for c in citations],
    )


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------


def _build_prompt(
    *,
    handle: str,
    format_key: str,
    template: str,
    brief: str,
    extra_context: str,
    channel_cfg: dict[str, Any],
    citations: list[Citation] | None = None,
) -> str:
    voice_anchor = _locked_anchor_text(channel_cfg)
    persona = channel_cfg.get("persona", "")
    tone_lines = channel_cfg.get("tone", []) or []
    forbidden = channel_cfg.get("forbidden", []) or []
    length = channel_cfg.get("length", {}) or {}
    hook = channel_cfg.get("hook", {}) or {}
    cta_rules = channel_cfg.get("cta", {}) or {}
    non_neg = channel_cfg.get("non_negotiable_test", {}) or {}

    playbook = channel_cfg.get("playbook", {}) or {}
    atomization = playbook.get("atomization", {}) or {}
    ext_links = playbook.get("external_links", {}) or {}
    reels_cfg = channel_cfg.get("reels", {}) or {}

    # IG video formats need short captions (≤200 chars) — the spoken script
    # is what carries the content; the caption is hook+CTA+hashtags only.
    # The generic `length.max_chars` (set for carousels/text posts) would
    # otherwise produce 1000+ char captions for Reels. Detected by format
    # token rather than channel since IG hosts both long-form (carousel) and
    # short-form video under one yaml.
    is_reel_format = any(
        tok in format_key.lower() for tok in ("reel", "video")
    )

    parts: list[str] = []
    parts.append("You are drafting a post for this brand.")
    parts.append("")
    parts.append(brand.block())
    parts.append("")
    parts.append("## Brief (from the content calendar)")
    parts.append(f"- **Format**: {format_key}")
    parts.append(f"- **Template**: {template}")
    parts.append(f"- **Content**: {brief}")
    if extra_context.strip():
        parts.append("")
        parts.append("## Additional context")
        parts.append(extra_context.strip())

    # Evidence from the approved research corpus. Sits between the brief and
    # voice rules so the model sees what's *available* to cite before it picks
    # claims to make. Empty list → block is suppressed (no behavioural change).
    if citations:
        parts.append("")
        parts.append("## Evidence (cite these for factual claims)")
        parts.append(format_citations_block(citations))
        parts.append("")
        parts.append(
            "**Citation rule (zero tolerance):** for any specific factual claim "
            "— prevalence, mechanism, dosage, study finding — cite ONLY from the "
            "Evidence block above, with the URL inline in parentheses. If a claim "
            "you want to make isn't supported by the Evidence block, soften it to "
            "general language or drop it. Do NOT invent statistics, study counts, "
            "or population sizes that aren't in the Evidence block."
        )

    parts.append("")
    parts.append("## Voice")
    if persona:
        parts.append(persona.strip())
    if tone_lines:
        parts.append("")
        parts.append("Tone:")
        for line in tone_lines:
            parts.append(f"- {line}")

    if non_neg.get("question"):
        parts.append("")
        parts.append(f"**Non-negotiable test ({non_neg.get('name', 'forward test')}):**")
        parts.append(non_neg["question"].strip())

    # Register reference — pattern descriptors only, NOT the anchor's full
    # text. Sending full_text leaks the anchor's topic/content into drafts
    # with vague briefs; the model paraphrases the anchor instead of the
    # brief. Pattern lists describe rhythm/structure without content.
    if voice_anchor:
        parts.append("")
        parts.append(
            "## Register reference (match these patterns; no other text about the anchor is provided)"
        )
        parts.append(voice_anchor.strip())

    # Playbook constraints for this channel
    parts.append("")
    parts.append("## Hard rules (playbook)")
    if atomization.get("rule"):
        parts.append(f"- {atomization['rule']}")
    if atomization.get("hook_first_n_chars"):
        parts.append(
            f"- Hook must land in the first {atomization['hook_first_n_chars']} characters (before the 'see more' fold)."
        )
    if atomization.get("max_sentences_per_paragraph"):
        parts.append(f"- Max {atomization['max_sentences_per_paragraph']} sentences per paragraph.")
    if ext_links.get("penalty"):
        parts.append(
            f"- {ext_links['penalty']} Put any Substack/external URL in the FIRST COMMENT, not the body."
        )
    if is_reel_format:
        cap = reels_cfg.get("caption_max_chars", 200)
        parts.append(
            f"- Hard char cap: {cap}. THIS IS A REELS CAPTION, short. The spoken "
            f"script (in the packet's `### Script` section) carries the substance. "
            f"The caption is a hook, the call to action and up to 6 hashtags. Do NOT explain the argument in the caption, the "
            f"viewer hears that from the host."
        )
        if reels_cfg.get("caption_strategy"):
            parts.append(f"- Caption strategy: {reels_cfg['caption_strategy'].strip()}")

        # Inline the reel rules so the model produces compliant
        # output on the first call. Source: instagram.yaml `reels.locked_rules`,
        # spec at docs/superpowers/specs/2026-05-26-draft-endpoint-reel-rules-parity-design.md.
        # If the rule block is missing, fall back silently — drafts still go
        # through voice_check + cta.forbidden_always.
        locked_rules = reels_cfg.get("locked_rules") or {}
        if locked_rules:
            parts.append("")
            parts.append("## Locked reel rules (zero tolerance)")
            parts.append(
                "Every rule below MUST be followed. If you cannot satisfy a rule, "
                "do not draft, return a one-line note saying which rule blocks you."
            )
            for key, body in locked_rules.items():
                if isinstance(body, str) and body.strip():
                    parts.append(f"- **{key}**: {body.strip()}")
        refs = _fetch_visual_references(brief_topic=brief, k=3)
        if refs:
            parts.append("\n## Visual references from creators we admire")
            parts.append(
                "Use these as inspiration for *script-side* choices "
                "(hook framing, on-screen text rhythm, cut count). "
                "Do NOT mimic colour grade or face — our visuals stay on-brand.\n"
            )
            for r in refs:
                vs = r["visual_signature"] or {}
                parts.append(
                    f"- **{r['title']}** (hook style: {r.get('hook_style') or 'unknown'})\n"
                    f"  - hook frames: {vs.get('hook_frames', '—')}\n"
                    f"  - cut rhythm: {vs.get('cut_rhythm', '—')}\n"
                    f"  - on-screen text: {vs.get('on_screen_text_style', '—')}\n"
                    f"  - pacing: {vs.get('pacing', '—')}"
                )
    elif length.get("max_chars"):
        parts.append(
            f"- Hard char cap: {length['max_chars']}. Aim for {length.get('target_words', 'natural length')} words."
        )

    # Hook guidance
    if hook:
        parts.append("")
        parts.append("## Hook")
        for c in hook.get("selection_criteria") or []:
            parts.append(f"- {c}")
        for c in hook.get("forbidden_hooks") or []:
            parts.append(f"- AVOID: {c}")

    # CTA guidance
    if cta_rules.get("strategy"):
        parts.append("")
        parts.append("## CTA")
        parts.append(
            f"Strategy: {cta_rules['strategy']}. Default to a reader-action CTA unless this brief is an announcement/milestone."
        )
        for ex in (cta_rules.get("reader_action_examples") or [])[:3]:
            parts.append(f"- Approved example: {ex}")
        for ex in (cta_rules.get("signup_phrasing_examples") or [])[:2]:
            parts.append(f"- Approved sign-up example: {ex}")
        forbidden_ctas = cta_rules.get("forbidden_always") or []
        if forbidden_ctas:
            parts.append("")
            parts.append("**FORBIDDEN CTAs (zero tolerance — never use these on this channel):**")
            for bad in forbidden_ctas:
                parts.append(f"- {bad}")

    # Forbidden words/patterns
    if forbidden:
        parts.append("")
        parts.append("## Forbidden (zero tolerance)")
        for f in forbidden:
            parts.append(f"- {f}")

    # Product-state anchor (set 2026-05-01) — every channel can declare facts
    # the drafter MUST respect about the product's current state. Today the
    # WhatsApp programme is on a waitlist and not live; drafts that imply
    # otherwise (cohorts that ran, members who joined, testimonials) are
    # factual errors. Inlined here so the hard rule always reaches the model.
    product_state = channel_cfg.get("product_state", {}) or {}
    if product_state:
        parts.append("")
        parts.append("## Product state (factual; do not contradict)")
        if product_state.get("status"):
            parts.append(f"Current status: **{product_state['status']}**.")
        for fact in product_state.get("facts_we_can_say") or []:
            parts.append(f"- TRUE: {fact}")
        for fact in product_state.get("facts_we_cannot_say") or []:
            parts.append(f"- DO NOT CLAIM: {fact}")
        if product_state.get("signup_cta"):
            parts.append(f"Sign-up URL: {product_state['signup_cta']}")

    # Cross-channel voice rules (from voice_rules.yaml) inlined as hard rules
    parts.append("")
    parts.append("## Voice rules (cross-channel, zero tolerance)")
    parts.append("- NO em dashes (—). Use commas, periods, or split sentences.")
    parts.append("- NO en dashes (\u2013). Same treatment.")
    parts.append("- NO ellipses (…). Rewrite or use a period.")
    parts.append(
        "- NO internal jargon: 'atom', 'atoms', 'draft', 'drafts', 'signal', 'signals', 'brief', 'briefs'. Use plain terms."
    )

    # Output contract — reels return BOTH Script and Caption sections so the
    # caption-share-save lines and link-in-bio CTA are visible to the
    # downstream relayer (the API + reel autobuild). Non-reel formats keep
    # the original "post body only" contract.
    parts.append("")
    parts.append("## Output")
    if is_reel_format:
        parts.append(
            "Return THREE complete reel variants so the user can pick one. "
            "Each variant uses a DIFFERENT hook pattern (per the hook rule "
            "above). No preamble, no frontmatter, no sign-off, no commentary "
            "outside the variants. No `Sources:` footer. No production notes "
            "(no Hook/Body/CTA timing breakdown, no B-roll directions). The "
            "response MUST start with the literal heading `## Variant 1` and "
            "MUST contain `## Variant 2` and `## Variant 3`. Each variant MUST "
            "contain `### Script` AND `### Caption`. Do not omit any section. "
            "Do not merge variants. Each variant must use a DIFFERENT hook "
            "pattern, and the hook pattern name MUST be declared on the "
            "`## Variant N` line so the user knows which is which."
        )
        parts.append("")
        parts.append("Exact shape (three variants, three different hook patterns):")
        parts.append(
            "## Variant 1 (hook pattern: <pattern name>)\n"
            "### Script\n"
            "<spoken VO, ≤60 words MAX (≤25 seconds runtime), one "
            "proof beat, no dashes of any kind, "
            'ends with the call to action>\n\n'
            "### Caption\n"
            "<1-2 line relatable hook, no dashes>\n"
            "<call to action>\n"
            "<up to 6 relevant hashtags>\n\n"
            "## Variant 2 (hook pattern: <different pattern from variant 1>)\n"
            "### Script\n"
            "<...>\n\n"
            "### Caption\n"
            "<...>\n\n"
            "## Variant 3 (hook pattern: <different pattern from variants 1 and 2>)\n"
            "### Script\n"
            "<...>\n\n"
            "### Caption\n"
            "<...>"
        )
    else:
        parts.append(
            "Return ONLY the post body. No frontmatter, no preamble, no sign-off like 'Here is the draft'. Just the post, ready to paste."
        )

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fetch_visual_references(brief_topic: str, k: int = 3) -> list[dict[str, Any]]:
    """Top-k reference reels by topic similarity, with non-null visual_signature.

    Returns list of dicts: {id, title, hook_style, visual_signature}.
    Empty list if no atoms found, topic is blank, or DB is unreachable.
    """
    if not brief_topic.strip():
        return []
    try:
        from ..brain import db as brain_db
        from ..brain.embed import embed_texts

        vec = embed_texts([brief_topic])[0]
        with brain_db.connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, title, raw, visual_signature
                FROM content_atoms
                WHERE source = 'slack_reference_reel'
                  AND visual_signature IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vec, k),
            )
            rows = cur.fetchall()
        out = []
        for atom_id, title, raw, vs in rows:
            if isinstance(raw, str):
                raw = json.loads(raw)
            gemini = (raw or {}).get("gemini_raw") or {}
            visual_signature = vs if isinstance(vs, dict) else (
                json.loads(vs) if vs else {}
            )
            out.append({
                "id": atom_id,
                "title": title,
                "hook_style": gemini.get("hook_style") or "unknown",
                "visual_signature": visual_signature,
            })
        return out
    except Exception as exc:
        print(f"[draft_from_brief] visual references lookup failed: {exc}")
        return []


def _locked_anchor_text(channel_cfg: dict[str, Any]) -> str:
    """Return a register-patterns-only summary of the locked anchor.

    The anchor's full_text is deliberately NOT returned — including it in the
    prompt caused drafts with vague briefs to paraphrase the anchor's topic
    (e.g. Hormonal Blindspot leaked into unrelated posts). Pattern lists
    describe rhythm and structure without leaking content.
    """
    anchors = channel_cfg.get("anchors", []) or []
    for a in anchors:
        if not isinstance(a, dict) or a.get("status") != "locked":
            continue
        lines: list[str] = []
        for key in ("register_patterns", "register_patterns_added_in_edit"):
            patterns = a.get(key) or []
            if isinstance(patterns, list):
                for p in patterns:
                    if isinstance(p, str) and p.strip():
                        lines.append(f"- {p.strip()}")
        removed = a.get("register_patterns_removed_in_edit") or []
        if isinstance(removed, list) and removed:
            lines.append("")
            lines.append("AVOID these patterns (they were cut during human review):")
            for p in removed:
                if isinstance(p, str) and p.strip():
                    lines.append(f"- {p.strip()}")
        return "\n".join(lines)
    return ""


def _handle_to_channel_file(handle: str) -> str:
    if handle.startswith("linkedin_"):
        return "linkedin.yaml"
    if handle.startswith("substack"):
        return "substack.yaml"
    if handle.startswith("instagram"):
        return "instagram.yaml"
    if handle.startswith("x_") or handle.endswith("_x"):
        return "x.yaml"
    raise ValueError(f"unknown handle '{handle}'")


def _call(prompt: str) -> str:
    return call_messages(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=MAX_TOKENS,
    ).strip()


# ---------------------------------------------------------------------------
# Dry-run CLI: `python -m content_factory.drafting.draft_from_brief --handle linkedin_brand --brief "..."`
# ---------------------------------------------------------------------------


def _main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--handle", required=True)
    p.add_argument("--format", dest="format_key", default="text post")
    p.add_argument("--template", default="spiky_pov")
    p.add_argument(
        "--brief", required=True, help="The content brief (calendar row's Content cell)."
    )
    p.add_argument("--context", default="", help="Extra free-form context")
    p.add_argument(
        "--no-cite",
        action="store_true",
        help="Skip the crawler citation lookup (use for announcement/milestone briefs).",
    )
    p.add_argument(
        "--niche",
        default=None,
        help="Override crawler niche slug (default: settings.crawler_default_niche_slug).",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Print the prompt instead of calling Claude."
    )
    args = p.parse_args()

    if args.dry_run:
        config_path = CONFIG_DIR / "channels" / _handle_to_channel_file(args.handle)
        channel_cfg = yaml.safe_load(config_path.read_text()) or {}
        citations: list[Citation] = []
        if not args.no_cite:
            citations = find_citations(args.brief, niche_slug=args.niche, k=CITATION_K)
        prompt = _build_prompt(
            handle=args.handle,
            format_key=args.format_key,
            template=args.template,
            brief=args.brief,
            extra_context=args.context,
            channel_cfg=channel_cfg,
            citations=citations,
        )
        print(prompt)
        return

    result = draft_from_brief(
        handle=args.handle,
        format_key=args.format_key,
        template=args.template,
        brief=args.brief,
        extra_context=args.context,
        cite=not args.no_cite,
        niche_slug=args.niche,
    )
    print("=" * 60)
    print(f"Draft (confidence={result.confidence}, redrafts={result.redraft_attempts})")
    print("=" * 60)
    print(result.draft)
    print()
    if result.citation_urls:
        print(f"Citations attached ({len(result.citation_urls)}):")
        for url in result.citation_urls:
            print(f"  - {url}")
    if result.voice_violations_initial:
        print(f"Initial voice violations: {result.voice_violations_initial}")
    if result.hard_strips:
        print(f"Hard-stripped: {result.hard_strips}")
    if result.voice_violations_final:
        print(f"Final (unresolved): {result.voice_violations_final}")


if __name__ == "__main__":
    _main()
