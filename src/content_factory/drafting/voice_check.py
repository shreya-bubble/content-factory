"""Enforce cross-channel voice rules on generated content.

Loads config/voice_rules.yaml and scans a draft for forbidden characters
(em/en dashes, ellipses), banned jargon (atom/atoms/draft/etc.), and casing
problems. Returns structured violations so the drafter can redraft or strip.

This is ORTHOGONAL to drafting/filters.py (which enforces AI-tell regex
rules from config/ai_tells.yaml). Both should be called. filters.py catches
things like "we chose smarter, not faster" — structural patterns. voice_check
catches character-level and vocabulary rules that are identical across every
channel.

Usage as a library:
    from .voice_check import check, fix_fixable, load_rules

    result = check(draft_text)
    if result.violations:
        # either ask the drafter to redraft, or hard-strip via fix_fixable
        cleaned, stripped = fix_fixable(draft_text)

Usage from the CLI: see check_draft.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import yaml

from .. import brand
from ..settings import CONFIG_DIR

RULES_PATH = CONFIG_DIR / "voice_rules.yaml"


@dataclass
class Violation:
    rule: str  # e.g. "em_dash", "banned_jargon:atom"
    category: str  # "forbidden_characters" | "banned_jargon" | "casing"
    count: int
    snippets: list[str] = field(default_factory=list)  # ≤5 context snippets
    fix: str = ""


@dataclass
class CheckResult:
    violations: list[Violation]

    @property
    def ok(self) -> bool:
        return not self.violations

    def __bool__(self) -> bool:
        return self.ok


# ---------------------------------------------------------------------------
# Rule loading
# ---------------------------------------------------------------------------

_cache: dict[str, Any] = {}


def load_rules() -> dict[str, Any]:
    """Read config/voice_rules.yaml (cached)."""
    if "rules" not in _cache:
        _cache["rules"] = yaml.safe_load(RULES_PATH.read_text()) or {}
    return _cache["rules"]


def _snippet(text: str, pos: int, pad: int = 40) -> str:
    lo = max(0, pos - pad)
    hi = min(len(text), pos + pad)
    s = text[lo:hi].replace("\n", " ")
    return f"...{s}..." if lo > 0 or hi < len(text) else s


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------


def check(text: str, *, channel_cfg: dict[str, Any] | None = None) -> CheckResult:
    """Scan text against voice rules. Returns structured violations.

    Cross-channel rules (em/en dashes, ellipses, banned jargon) come from
    config/voice_rules.yaml and apply to every draft. If `channel_cfg` is
    passed, channel-specific rules from the yaml ALSO apply:
      - cta.forbidden_always (substring, case-insensitive) — critical: catches
        'DM me', 'link in bio', etc. that must never appear on this handle.
      - forbidden (substring, case-insensitive) — channel brand-voice
        forbidden phrases like 'game-changer'.
    """
    rules = load_rules()
    violations: list[Violation] = []

    # 1. Forbidden characters (em/en dashes, ellipses).
    for name, spec in (rules.get("forbidden_characters") or {}).items():
        ch = spec.get("char", "")
        if not ch:
            continue
        positions = [i for i, c in enumerate(text) if c == ch]
        if positions:
            violations.append(
                Violation(
                    rule=name,
                    category="forbidden_characters",
                    count=len(positions),
                    snippets=[_snippet(text, p) for p in positions[:5]],
                    fix=spec.get("fix", ""),
                )
            )

    # 2. Banned jargon — whole-word, case-insensitive.
    for word in rules.get("banned_jargon") or []:
        if not isinstance(word, str):
            continue
        pattern = re.compile(rf"\b{re.escape(word)}\b", re.IGNORECASE)
        matches = list(pattern.finditer(text))
        if matches:
            violations.append(
                Violation(
                    rule=f"banned_jargon:{word}",
                    category="banned_jargon",
                    count=len(matches),
                    snippets=[_snippet(text, m.start()) for m in matches[:5]],
                    fix=f"Replace '{word}' with a plain term (note, post, point, etc.).",
                )
            )

    # 3. Channel-specific phrase bans (CTA + brand-voice forbidden).
    if channel_cfg:
        lower_text = text.lower()

        cta = channel_cfg.get("cta") or {}
        for phrase in cta.get("forbidden_always") or []:
            if not isinstance(phrase, str) or not phrase.strip():
                continue
            needle = phrase.lower().strip()
            if needle in lower_text:
                # Find positions case-insensitively for snippets
                positions = [m.start() for m in re.finditer(re.escape(needle), lower_text)]
                violations.append(
                    Violation(
                        rule=f"forbidden_cta:{phrase}",
                        category="channel_cta",
                        count=len(positions),
                        snippets=[_snippet(text, p) for p in positions[:5]],
                        fix=(
                            f"'{phrase}' is banned on this channel. "
                            f"Use the approved call to action instead: {brand.call_to_action()}."
                        ),
                    )
                )

        for item in channel_cfg.get("forbidden") or []:
            if not isinstance(item, str) or not item.strip():
                continue
            # The yaml's `forbidden` list mixes free-form descriptions
            # ('generic listicles') with literal substrings ('game-changer').
            # Only scan items that look like a concrete phrase — short,
            # no spaces on both sides of a description verb, and present
            # in the text. Extract quoted phrases first; else skip multi-
            # word descriptions that are too vague to match literally.
            needles = _extract_scannable_phrases(item)
            for needle in needles:
                if needle.lower() in lower_text:
                    positions = [
                        m.start() for m in re.finditer(re.escape(needle.lower()), lower_text)
                    ]
                    violations.append(
                        Violation(
                            rule=f"channel_forbidden:{needle}",
                            category="channel_brand_voice",
                            count=len(positions),
                            snippets=[_snippet(text, p) for p in positions[:5]],
                            fix=f"'{needle}' is forbidden on this channel. Rewrite without it.",
                        )
                    )

    return CheckResult(violations=violations)


_QUOTED_PHRASE_RE = re.compile(r"'([^']{2,40})'")


def _extract_scannable_phrases(forbidden_item: str) -> list[str]:
    """Pull concrete phrases from a yaml forbidden entry.

    Items like "'game-changer', 'revolutionary', 'empowering'" yield
    ['game-changer', 'revolutionary', 'empowering']. Items like
    "generic listicles (5 tips for beginners)" yield nothing scannable
    because they describe a pattern, not a literal substring.
    """
    return [m.group(1) for m in _QUOTED_PHRASE_RE.finditer(forbidden_item)]


def build_redraft_note(result: CheckResult) -> str:
    """Produce a tight note to feed back into the drafter as a redraft instruction."""
    if result.ok:
        return ""
    lines = [
        "The previous draft violated voice rules. Fix ALL of these and return the full corrected draft:"
    ]
    for v in result.violations:
        lines.append(f"- {v.rule} ({v.count} occurrence{'s' if v.count != 1 else ''}). {v.fix}")
        for s in v.snippets[:2]:
            lines.append(f"    context: {s}")
    lines.append("")
    lines.append("Do not explain the changes. Return only the corrected draft.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Hard-strip / fix (for the subset of rules that are safely mechanical)
# ---------------------------------------------------------------------------


def fix_fixable(text: str) -> tuple[str, list[str]]:
    """Apply the mechanical fixes that don't risk mangling meaning.

    Em dash / en dash → ', ' (absorbs surrounding whitespace).
    Ellipsis → '.'
    Banned jargon is NOT auto-fixed — those rewrites need context awareness
    and should go back to the drafter.

    Returns (fixed_text, list_of_applied_fixes).
    """
    applied: list[str] = []

    # Em dash: absorb surrounding whitespace, replace with ", "
    before = text
    text = re.sub(r"\s*—\s*", ", ", text)
    if text != before:
        applied.append("em_dash → ', '")

    # En dash: same treatment. Literal en-dash is the character we're
    # detecting; using \u2013 to keep ruff RUF001 off this intentional use.
    before = text
    text = re.sub(r"\s*\u2013\s*", ", ", text)
    if text != before:
        applied.append("en_dash → ', '")

    # Ellipsis (the single-char version). ASCII "..." is left alone because
    # it's sometimes legitimate; the rule targets the single glyph.
    before = text
    text = text.replace("…", ".")
    if text != before:
        applied.append("ellipsis → '.'")

    return text, applied
