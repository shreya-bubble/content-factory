"""Two-stage X drafter — Hook Lab (X) → Deliver (X).

Mirrors draft_linkedin.py but with X-specific voice anchor, length constraints
(single ≤275 chars, threads 4-9 tweets), and a personal point of view.

Returns a draft dict with either `body` (for single tweets) or
`thread_segments` (for threads) so the publisher knows what to post.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .. import brand
from ..brain import db as brain_db
from ..llm import call_messages
from .filters import (
    build_rules_block_for_prompt,
    hard_strip_regex_rule,
    load_active_rules,
    scan_draft,
)
from .retrieval import (
    build_author_credit_block,
    linkedin_tags_for_author,
    fetch_target_atom,
    format_atom_summary,
    format_evidence_pool,
    load_banned_claims_block,
    load_voice_anchor,
    retrieve_evidence_pool,
)

PROMPTS_DIR = Path(__file__).parent / "prompts"


def _call_claude(prompt: str, max_tokens: int = 3000) -> str:
    return call_messages(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
    )


def run_hook_lab_x(
    atom: dict[str, Any],
    angle: str,
    template: str,
    banned_claims_block: str,
) -> dict[str, Any]:
    prompt = brand.fill((PROMPTS_DIR / "hook_lab_x.md").read_text())
    atom_summary = format_atom_summary(atom)
    filled = (
        prompt.replace("{angle}", angle)
        .replace("{atom_summary}", atom_summary)
        .replace("{template}", template)
        .replace("{banned_claims_block}", banned_claims_block)
    )
    raw = _call_claude(filled, max_tokens=2500).strip()
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw.strip())


def run_deliver_x(
    atom: dict[str, Any],
    angle: str,
    chosen_hook: str,
    evidence_pool_text: str,
    voice_anchor: str,
    banned_claims_block: str,
    recent_posts: str,
    ai_tell_rules_block: str = "",
    redraft_note: str = "",
    author_credit_block: str = "",
) -> str:
    prompt_template = brand.fill((PROMPTS_DIR / "x.md").read_text())
    atom_summary = format_atom_summary(atom)
    filled = (
        prompt_template.replace("{angle}", angle)
        .replace("{atom_summary}", atom_summary)
        .replace("{chosen_hook}", chosen_hook)
        .replace("{evidence_pool}", evidence_pool_text)
        .replace("{voice_anchor}", voice_anchor)
        .replace("{banned_claims_block}", banned_claims_block)
        .replace("{ai_tell_rules}", ai_tell_rules_block)
        .replace("{author_credit_block}", author_credit_block)
        .replace("{recent_posts}", recent_posts or "(none yet, this is among the first posts)")
    )
    if redraft_note:
        filled += (
            f"\n\n## REDRAFT INSTRUCTION\n\n{redraft_note}\n\n"
            "Apply this fix and return the full corrected draft in the same format."
        )
    return _call_claude(filled, max_tokens=3500)


# ---- Full pipeline ----

def draft_for_atom_x(
    atom_id: str,
    angle: str,
    template: str = "observation_mechanism_implication",
    human_redraft_note: str = "",
) -> dict[str, Any]:
    """Run the two-stage X pipeline for a single atom."""

    with brain_db.connect() as conn:
        atom = fetch_target_atom(conn, atom_id)
        if not atom:
            raise ValueError(f"Atom {atom_id} not found")
        evidence_pool = retrieve_evidence_pool(conn, atom_id, limit=10)

    evidence_text = format_evidence_pool(evidence_pool)
    voice_anchor = load_voice_anchor("x_personal")
    banned_claims_block = load_banned_claims_block()
    ai_tell_rules_block = build_rules_block_for_prompt()
    author_credit_block = build_author_credit_block(atom)
    linkedin_tags = linkedin_tags_for_author(atom)

    # Stage 1: Hook Lab (X variant, 275-char hooks)
    print(f"  [x hook lab] generating 6 candidates...")
    hook_result = run_hook_lab_x(atom, angle, template, banned_claims_block)
    candidates = hook_result.get("candidates", [])
    chosen_idx = hook_result.get("chosen_index", 0)
    chosen = candidates[chosen_idx] if chosen_idx < len(candidates) else candidates[0]
    chosen_hook = chosen["hook"]

    if scan_draft(chosen_hook):
        print(f"  [x hook lab] chosen hook had AI-tell, picking clean fallback")
        for i, c in enumerate(candidates):
            if not scan_draft(c["hook"]):
                chosen = c
                chosen_idx = i
                chosen_hook = c["hook"]
                break

    print(f"  [x hook lab] chose #{chosen_idx}: {chosen_hook[:80]}")

    # Stage 2: Deliver
    print(f"  [x deliver] drafting...")
    initial_note = ""
    if human_redraft_note:
        initial_note = (
            "## HUMAN FEEDBACK FROM REVIEWER\n\n"
            f"{human_redraft_note}\n\n"
            "Apply this feedback directly. Do not mention it in the body."
        )

    draft_text = run_deliver_x(
        atom=atom,
        angle=angle,
        chosen_hook=chosen_hook,
        evidence_pool_text=evidence_text,
        voice_anchor=voice_anchor,
        banned_claims_block=banned_claims_block,
        recent_posts="",
        ai_tell_rules_block=ai_tell_rules_block,
        author_credit_block=author_credit_block,
        redraft_note=initial_note,
    )

    # AI-tell scan with one redraft allowed
    violations = scan_draft(draft_text)
    redraft_attempts = 0
    while violations and redraft_attempts < 1:
        redraft_attempts += 1
        rule_names = ", ".join(v.rule_name for v in violations)
        print(f"  [x filter] violations: {rule_names}, redrafting...")
        from .filters import build_redraft_note
        note = build_redraft_note(violations)
        draft_text = run_deliver_x(
            atom=atom,
            angle=angle,
            chosen_hook=chosen_hook,
            evidence_pool_text=evidence_text,
            voice_anchor=voice_anchor,
            banned_claims_block=banned_claims_block,
            recent_posts="",
            ai_tell_rules_block=ai_tell_rules_block,
            author_credit_block=author_credit_block,
            redraft_note=note,
        )
        violations = scan_draft(draft_text)

    # Hard-strip what we can
    persistent_violations: list[str] = []
    chars_stripped = 0
    if violations:
        active_rules_by_name = {r["name"]: r for r in load_active_rules()}
        for v in violations:
            rule = active_rules_by_name.get(v.rule_name)
            if rule and rule.get("detector", {}).get("type") == "regex":
                before_len = len(draft_text)
                draft_text = hard_strip_regex_rule(draft_text, rule)
                chars_stripped += before_len - len(draft_text)
            else:
                persistent_violations.append(v.rule_name)

    parsed = _parse_x_draft_output(draft_text)
    parsed["chosen_hook"] = chosen_hook
    parsed["hook_candidates"] = candidates
    parsed["chosen_index"] = chosen_idx
    parsed["chars_stripped"] = chars_stripped
    parsed["persistent_violations"] = persistent_violations
    parsed["atom_id"] = atom_id
    parsed["channel"] = "x_personal"
    parsed["linkedin_tags"] = linkedin_tags

    if persistent_violations:
        parsed["draft_confidence"] = "low"
        existing = parsed.get("risk_flags") or []
        parsed["risk_flags"] = existing + [
            f"AI-tell persisted after redraft: {name}" for name in persistent_violations
        ]

    return parsed


def _parse_x_draft_output(text: str) -> dict[str, Any]:
    """Parse frontmatter + body/thread output for X drafts."""
    text = text.strip()
    result: dict[str, Any] = {
        "title": "",
        "format": "single",
        "draft_confidence": "medium",
        "risk_flags": [],
        "citations": [],
        "tweet_count": 1,
        "body": text,
        "thread_segments": [],
    }

    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            frontmatter = parts[1]
            body = parts[2].strip()
            for line in frontmatter.strip().splitlines():
                if ":" not in line:
                    continue
                key, _, val = line.partition(":")
                key = key.strip().lower()
                val = val.strip()
                if key in ("title", "format", "draft_confidence"):
                    result[key] = val
                elif key == "tweet_count":
                    try:
                        result["tweet_count"] = int(val)
                    except ValueError:
                        pass
                elif key in ("risk_flags", "citations"):
                    val = val.strip("[]")
                    if val:
                        result[key] = [v.strip().strip("'\"") for v in val.split(",")]
            result["body"] = body

    # If it's a thread, split by leading "N/" markers
    if result["format"] == "thread" and result["body"]:
        segments = re.split(r"\n\s*\d+/\s*", "\n" + result["body"])
        segments = [s.strip() for s in segments if s.strip()]
        if segments:
            result["thread_segments"] = segments
            result["body"] = "\n\n".join(segments)  # keep a flat body for the Slack preview

    return result
