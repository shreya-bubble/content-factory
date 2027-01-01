"""Two-stage LinkedIn drafter — Hook Lab → Deliver.

Stage 1: generate 6 hook candidates, score each internally, pick best.
Stage 2: draft full post constrained to deliver on the chosen hook.
Post-process: strip any em dashes (zero tolerance). If any slip through,
redraft once with explicit instruction. If they slip through a second time,
mark the draft as low confidence and let human review handle it.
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
    build_redraft_note,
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


def _call_claude(prompt: str, max_tokens: int = 4000) -> str:
    return call_messages(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
    )


def run_hook_lab(
    atom: dict[str, Any],
    angle: str,
    channel: str,
    template: str,
    banned_claims_block: str,
) -> dict[str, Any]:
    """Stage 1: generate + pick the best hook."""
    prompt_template = brand.fill((PROMPTS_DIR / "hook_lab.md").read_text())

    atom_summary = format_atom_summary(atom)
    filled = (
        prompt_template.replace("{angle}", angle)
        .replace("{atom_summary}", atom_summary)
        .replace("{channel}", channel)
        .replace("{template}", template)
        .replace("{banned_claims_block}", banned_claims_block)
    )

    raw = _call_claude(filled, max_tokens=2500)
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw.strip())


def run_deliver(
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
    """Stage 2: draft the full body, constrained to deliver on the hook."""
    prompt_template = brand.fill((PROMPTS_DIR / "linkedin.md").read_text())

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

    return _call_claude(filled, max_tokens=4500)


# ---- Full pipeline ----

def draft_for_atom(
    atom_id: str,
    angle: str,
    channel: str = "linkedin_brand",
    template: str = "contrarian_reframe",
    human_redraft_note: str = "",
) -> dict[str, Any]:
    """Run the full two-stage pipeline for a single atom and return a structured draft.

    human_redraft_note: if set, passes a human's redraft feedback through to
    Stage 2 as an additional instruction. Used by the reaction poller when the
    anyone reacts 🔁 with a threaded note explaining what to change.
    """

    # 1. Fetch the target atom + semantic neighbors
    with brain_db.connect() as conn:
        atom = fetch_target_atom(conn, atom_id)
        if not atom:
            raise ValueError(f"Atom {atom_id} not found")
        evidence_pool = retrieve_evidence_pool(conn, atom_id, limit=10)

    evidence_text = format_evidence_pool(evidence_pool)
    voice_anchor = load_voice_anchor(channel)
    banned_claims_block = load_banned_claims_block()
    ai_tell_rules_block = build_rules_block_for_prompt()
    author_credit_block = build_author_credit_block(atom)
    linkedin_tags = linkedin_tags_for_author(atom)

    # 2. Stage 1: Hook Lab
    print(f"  [hook lab] generating 6 candidates...")
    hook_result = run_hook_lab(atom, angle, channel, template, banned_claims_block)
    candidates = hook_result.get("candidates", [])
    chosen_idx = hook_result.get("chosen_index", 0)
    chosen = candidates[chosen_idx] if chosen_idx < len(candidates) else candidates[0]
    chosen_hook = chosen["hook"]

    # Check chosen hook against all AI-tell rules; pick a clean fallback if needed
    if scan_draft(chosen_hook):
        print(f"  [hook lab] chosen hook triggered AI-tell rule; picking clean fallback")
        for i, c in enumerate(candidates):
            if not scan_draft(c["hook"]):
                chosen = c
                chosen_idx = i
                chosen_hook = c["hook"]
                break

    print(f"  [hook lab] chose #{chosen_idx}: {chosen_hook[:80]}")

    # 3. Stage 2: Deliver
    print(f"  [deliver] drafting full body...")
    initial_redraft_note = ""
    if human_redraft_note:
        initial_redraft_note = (
            "## HUMAN FEEDBACK FROM REVIEWER\n\n"
            "A previous version of this draft was reviewed. The reviewer left this feedback:\n\n"
            f"{human_redraft_note}\n\n"
            "Apply this feedback directly in your draft. Do not mention it in the body."
        )

    draft_text = run_deliver(
        atom=atom,
        angle=angle,
        chosen_hook=chosen_hook,
        evidence_pool_text=evidence_text,
        voice_anchor=voice_anchor,
        banned_claims_block=banned_claims_block,
        recent_posts="",
        ai_tell_rules_block=ai_tell_rules_block,
        author_credit_block=author_credit_block,
        redraft_note=initial_redraft_note,
    )

    # 3.5. Hard char-limit check — LinkedIn rejects posts over 3,000 chars.
    # Cap at 2,900 to be safe. If over, force a redraft with explicit cut
    # instruction BEFORE running AI-tell scans (no point scanning a draft
    # that's going to be rewritten for length anyway).
    LINKEDIN_HARD_CHAR_CAP = 2900
    parsed_tmp = _parse_draft_output(draft_text)
    body_chars = len(parsed_tmp.get("body", draft_text))
    length_redrafts = 0
    while body_chars > LINKEDIN_HARD_CHAR_CAP and length_redrafts < 2:
        length_redrafts += 1
        over_by = body_chars - LINKEDIN_HARD_CHAR_CAP
        target = LINKEDIN_HARD_CHAR_CAP - 200  # aim a bit below the cap
        print(f"  [length] body is {body_chars} chars, over LinkedIn cap by {over_by}. Redrafting tighter.")
        cut_note = (
            f"The previous draft was {body_chars} characters, which is over LinkedIn's 3,000 character hard cap. "
            f"Rewrite it to fit in ~{target} characters (around 350-400 words). Cut entire paragraphs rather than "
            f"trimming sentences. Keep the hook, the main point, the strongest evidence "
            f"and the call to action. Drop anything that repeats a point or explains the structure. "
            f"Tighter is better than longer."
        )
        draft_text = run_deliver(
            atom=atom,
            angle=angle,
            chosen_hook=chosen_hook,
            evidence_pool_text=evidence_text,
            voice_anchor=voice_anchor,
            banned_claims_block=banned_claims_block,
            recent_posts="",
            ai_tell_rules_block=ai_tell_rules_block,
            author_credit_block=author_credit_block,
            redraft_note=cut_note,
        )
        parsed_tmp = _parse_draft_output(draft_text)
        body_chars = len(parsed_tmp.get("body", draft_text))

    # 4. AI-tell scan with up to 3 redraft attempts.
    # Bumped from 2 to 3 (2026-04-16) because contrastive_antithesis kept
    # persisting at the second attempt. One more shot at the cost of ~$0.04
    # in tokens is worth it to avoid a low-confidence draft.
    # CRITICAL: scan only the PARSED BODY, not the raw output. Frontmatter
    # YAML lists fire false positives.
    MAX_REDRAFTS = 3
    parsed_tmp = _parse_draft_output(draft_text)
    violations = scan_draft(parsed_tmp.get("body", draft_text))
    redraft_attempts = 0
    while violations and redraft_attempts < MAX_REDRAFTS:
        redraft_attempts += 1
        rule_names = ", ".join(v.rule_name for v in violations)
        print(f"  [filter] attempt {redraft_attempts}/{MAX_REDRAFTS} AI-tell violations: {rule_names}, redrafting...")
        note = build_redraft_note(violations)
        draft_text = run_deliver(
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
        parsed_tmp = _parse_draft_output(draft_text)
        violations = scan_draft(parsed_tmp.get("body", draft_text))

    # 5. Final safety net: hard-strip what we can, mark low confidence for the rest.
    # A rule is "meaningfully hard-strippable" only if the strip function
    # actually changes the text. For structural rules (like contrastive_antithesis)
    # the strip is a no-op and we must mark persistent instead.
    persistent_violations: list[str] = []
    chars_stripped = 0
    if violations:
        active_rules_by_name = {r["name"]: r for r in load_active_rules()}
        for v in violations:
            rule = active_rules_by_name.get(v.rule_name)
            if rule and rule.get("detector", {}).get("type") == "regex":
                before_text = draft_text
                draft_text = hard_strip_regex_rule(draft_text, rule)
                removed = len(before_text) - len(draft_text)
                if removed > 0 or draft_text != before_text:
                    chars_stripped += max(removed, 1)
                    print(f"  [filter] hard-stripped {v.rule_name} ({v.count} occurrences)")
                else:
                    # Hard-strip was a no-op (rule is structural, e.g. antithesis)
                    persistent_violations.append(v.rule_name)
                    print(f"  [filter] {v.rule_name} persisted after {MAX_REDRAFTS} redrafts, marking draft low confidence")
            else:
                persistent_violations.append(v.rule_name)
                print(f"  [filter] {v.rule_name} cannot be hard-stripped, marking draft low confidence")

    # 6. Parse the frontmatter + body
    parsed = _parse_draft_output(draft_text)
    parsed["chosen_hook"] = chosen_hook
    parsed["hook_candidates"] = candidates
    parsed["chosen_index"] = chosen_idx
    parsed["chars_stripped"] = chars_stripped
    parsed["persistent_violations"] = persistent_violations
    parsed["atom_id"] = atom_id
    parsed["channel"] = channel
    parsed["linkedin_tags"] = linkedin_tags

    if persistent_violations:
        parsed["draft_confidence"] = "low"
        existing = parsed.get("risk_flags") or []
        parsed["risk_flags"] = existing + [
            f"AI-tell persisted after redraft: {name}" for name in persistent_violations
        ]

    return parsed


def _parse_draft_output(text: str) -> dict[str, Any]:
    """Parse frontmatter+body output from the deliver prompt.

    Handles both inline list (risk_flags: [a, b]) and multi-line YAML list
    (risk_flags:\n  - a\n  - b). Uses PyYAML to be tolerant of whichever
    format the model picks. Falls back gracefully if frontmatter is missing.
    """
    import yaml

    text = text.strip()
    result: dict[str, Any] = {
        "title": "",
        "hook": "",
        "draft_confidence": "medium",
        "risk_flags": [],
        "citations": [],
        "word_count": 0,
        "body": text,
    }

    if not text.startswith("---"):
        # No frontmatter — treat the whole thing as body
        result["word_count"] = len(text.split())
        return result

    parts = text.split("---", 2)
    if len(parts) < 3:
        result["word_count"] = len(text.split())
        return result

    frontmatter_raw = parts[1].strip()
    body = parts[2].strip()

    # Try PyYAML first (handles both flat and nested, inline and multi-line)
    try:
        parsed_yaml = yaml.safe_load(frontmatter_raw)
        if isinstance(parsed_yaml, dict):
            for key in ("title", "hook", "draft_confidence"):
                v = parsed_yaml.get(key)
                if v is not None:
                    result[key] = str(v)
            wc = parsed_yaml.get("word_count")
            if wc is not None:
                try:
                    result["word_count"] = int(wc)
                except (ValueError, TypeError):
                    pass
            for key in ("risk_flags", "citations"):
                v = parsed_yaml.get(key)
                if isinstance(v, list):
                    result[key] = [str(x).strip() for x in v if str(x).strip()]
                elif isinstance(v, str) and v.strip():
                    # inline comma-separated fallback
                    stripped = v.strip().strip("[]")
                    result[key] = [s.strip().strip("'\"") for s in stripped.split(",") if s.strip()]
    except yaml.YAMLError:
        # Fall back to line-by-line parsing
        current_key: str | None = None
        list_buffer: list[str] = []
        for line in frontmatter_raw.splitlines():
            if line.strip().startswith("- "):
                if current_key in ("risk_flags", "citations"):
                    list_buffer.append(line.strip()[2:].strip().strip("'\""))
                continue
            if current_key and list_buffer:
                result[current_key] = list_buffer
                list_buffer = []
                current_key = None
            if ":" not in line:
                continue
            key, _, val = line.partition(":")
            key = key.strip().lower()
            val = val.strip()
            if key in ("title", "hook", "draft_confidence"):
                result[key] = val
            elif key == "word_count":
                try:
                    result["word_count"] = int(val)
                except ValueError:
                    pass
            elif key in ("risk_flags", "citations"):
                if val.startswith("["):
                    inner = val.strip("[]")
                    if inner:
                        result[key] = [v.strip().strip("'\"") for v in inner.split(",")]
                else:
                    current_key = key
                    list_buffer = []
        if current_key and list_buffer:
            result[current_key] = list_buffer

    result["body"] = body
    if not result["word_count"] and body:
        result["word_count"] = len(body.split())
    return result
