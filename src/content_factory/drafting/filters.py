"""AI-tell detection and filtering.

Rules live in config/ai_tells.yaml. This module:
  1. Loads active rules
  2. Scans a draft for violations
  3. Builds a redraft instruction if any fire
  4. Provides hard-strip fallbacks for regex rules when redraft fails

Adding a new rule type: implement a detector function below and reference it
from the YAML with type=custom + function=<name>.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

import yaml

from ..settings import CONFIG_DIR


@dataclass
class Violation:
    rule_name: str
    rule_description: str
    fix: str
    positions: list[int]
    snippets: list[str]

    @property
    def count(self) -> int:
        return len(self.positions)


def load_active_rules() -> list[dict[str, Any]]:
    with open(CONFIG_DIR / "ai_tells.yaml") as f:
        data = yaml.safe_load(f)
    return [r for r in data.get("rules", []) if r.get("active", False)]


# ---- Custom detectors ----

def count_consecutive_short_sentences(
    text: str, max_words: int = 3, threshold: int = 4
) -> list[tuple[int, str]]:
    """Find runs of <= max_words sentences that are >= threshold long.
    Returns (start_position, concatenated_snippet) for each run that fires.
    Uses the URL- and decimal-aware splitter so "1.5" doesn't count as
    two short sentences.
    """
    sentences_text = _split_into_sentences(text)
    sentences: list[tuple[int, str]] = []
    cursor = 0
    for s in sentences_text:
        idx = text.find(s, cursor)
        if idx >= 0:
            cursor = idx + len(s)
            sentences.append((idx, s))
        else:
            sentences.append((cursor, s))

    hits: list[tuple[int, str]] = []
    run_start: int | None = None
    run_sentences: list[str] = []

    for pos, s in sentences:
        words = len(s.split())
        if 0 < words <= max_words:
            if run_start is None:
                run_start = pos
            run_sentences.append(s)
        else:
            if len(run_sentences) >= threshold:
                hits.append((run_start or 0, " ".join(run_sentences)))
            run_start = None
            run_sentences = []

    # Tail
    if len(run_sentences) >= threshold:
        hits.append((run_start or 0, " ".join(run_sentences)))

    return hits


def check_short_sentence_density(
    text: str, max_words: int = 5, max_density: float = 0.30
) -> list[tuple[int, str]]:
    """Fire if more than max_density fraction of sentences are ≤ max_words.

    Short sentences usually read as AI-written. Drafts
    should default to sentences of 6+ words; short sentences are fine as
    rhetorical punctuation but must not be the baseline.

    Returns a single-hit list if density exceeds threshold, empty list otherwise.
    Small drafts (< 5 sentences) are not judged.
    Uses the URL- and decimal-aware splitter so "1.5" and "example.com" don't
    inflate the short-sentence count.
    """
    sentences = _split_into_sentences(text)
    if len(sentences) < 5:
        return []

    short = [s for s in sentences if 0 < len(s.split()) <= max_words]
    density = len(short) / len(sentences)

    if density <= max_density:
        return []

    sample = " | ".join(short[:6])
    summary = (
        f"{len(short)}/{len(sentences)} sentences ≤{max_words} words "
        f"({density:.0%}, ceiling {max_density:.0%}). Examples: {sample[:300]}"
    )
    return [(0, summary)]


_STOPWORD_ANAPHORA = {"the", "a", "an", "this", "that", "it", "and", "but", "or"}


def _split_into_sentences(text: str) -> list[str]:
    """Sentence splitter that handles decimal numbers and URLs correctly.

    A naive `[^.!?]+[.!?]+` splitter chops "1.5" into "1." and "5", and
    "example.com/" into "example." and "com/" — both then count as "short
    sentences" and trip the density rule. This splitter:
      1. Protects decimal-internal periods (1.5)
      2. Protects URL/domain periods (example.com)
      3. Splits only when a period is followed by whitespace + an uppercase
         letter (or quote/bracket), OR by a newline, OR end of text
    """
    PROTECT_DECIMAL = "\u0001"
    PROTECT_URL = "\u0002"

    # Protect decimal numbers: 1.5 → 1\u00015
    protected = re.sub(r"(\d)\.(\d)", lambda m: f"{m.group(1)}{PROTECT_DECIMAL}{m.group(2)}", text)

    # Protect URLs and domains: example.com → example\u0002com (handles word.tld[/path])
    def _protect_url(m: re.Match) -> str:
        return m.group().replace(".", PROTECT_URL)

    protected = re.sub(
        r"\b[\w-]+\.[\w-]+(?:\.[\w-]+)*(?:/[\w\-./?=&%#]*)?",
        _protect_url,
        protected,
    )

    # Now split. Sentence boundary: [.!?] followed by whitespace + uppercase OR newline OR end.
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])|(?<=[.!?])\s*\n+", protected)

    sentences: list[str] = []
    for p in parts:
        s = p.strip()
        if not s:
            continue
        # Restore protected characters
        s = s.replace(PROTECT_DECIMAL, ".").replace(PROTECT_URL, ".")
        sentences.append(s)
    return sentences


def detect_anaphora(text: str, min_prefix_words: int = 2, min_run: int = 2) -> list[tuple[int, str]]:
    """Detect consecutive sentences that start with the same opening phrase.

    Anaphora is a legitimate rhetorical device when used once in a post for
    emphasis (e.g., "Not rules. Not theory. People."). It becomes an AI tell
    when the model uses it gratuitously mid-body without a climactic purpose.

    Rule: fire when min_run+ consecutive sentences share the same
    min_prefix_words opening tokens, normalized (case-insensitive, stripped
    of leading articles).
    """
    sentences_text = _split_into_sentences(text)
    sentences: list[tuple[int, str]] = []
    cursor = 0
    for s in sentences_text:
        idx = text.find(s, cursor)
        if idx >= 0:
            cursor = idx + len(s)
            sentences.append((idx, s))
        else:
            sentences.append((cursor, s))

    def prefix_key(s: str) -> tuple[str, ...]:
        words = [w.strip(",.;:\"'()[]").lower() for w in s.split()]
        # Skip leading stopwords to match "The problem is..." with "Problem is..."
        while words and words[0] in _STOPWORD_ANAPHORA:
            words.pop(0)
        return tuple(words[:min_prefix_words])

    hits: list[tuple[int, str]] = []
    run_start: int | None = None
    run_key: tuple[str, ...] | None = None
    run_sentences: list[str] = []

    for pos, s in sentences:
        key = prefix_key(s)
        if len(key) < min_prefix_words:
            if len(run_sentences) >= min_run and run_key:
                hits.append((run_start or 0, f"anaphora run: {' | '.join(run_sentences)[:200]}"))
            run_start = None
            run_key = None
            run_sentences = []
            continue

        if key == run_key:
            run_sentences.append(s)
        else:
            if len(run_sentences) >= min_run and run_key:
                hits.append((run_start or 0, f"anaphora run: {' | '.join(run_sentences)[:200]}"))
            run_start = pos
            run_key = key
            run_sentences = [s]

    if len(run_sentences) >= min_run and run_key:
        hits.append((run_start or 0, f"anaphora run: {' | '.join(run_sentences)[:200]}"))

    return hits


CUSTOM_DETECTORS: dict[str, Callable[..., list[tuple[int, str]]]] = {
    "count_consecutive_short_sentences": count_consecutive_short_sentences,
    "check_short_sentence_density": check_short_sentence_density,
    "detect_anaphora": detect_anaphora,
}


# ---- Detection pipeline ----

def detect_rule(rule: dict[str, Any], text: str) -> list[tuple[int, str]]:
    """Run one rule against text, return (position, snippet) hits."""
    det = rule.get("detector", {})
    dtype = det.get("type")

    if dtype == "regex":
        pattern = det.get("pattern", "")
        flags_str = det.get("flags", "") or ""
        flags = 0
        if "i" in flags_str.lower():
            flags |= re.IGNORECASE
        if "m" in flags_str.lower():
            flags |= re.MULTILINE
        if "s" in flags_str.lower():
            flags |= re.DOTALL
        rx = re.compile(pattern, flags)
        hits: list[tuple[int, str]] = []
        for m in rx.finditer(text):
            pos = m.start()
            context = text[max(0, pos - 30) : pos + 50].replace("\n", " ")
            hits.append((pos, context))
        return hits

    if dtype == "custom":
        fn_name = det.get("function", "")
        fn = CUSTOM_DETECTORS.get(fn_name)
        if fn is None:
            return []
        params = det.get("params", {}) or {}
        return fn(text, **params)

    return []


def scan_draft(text: str) -> list[Violation]:
    """Run all active rules against the draft. Returns list of violations."""
    violations: list[Violation] = []
    for rule in load_active_rules():
        hits = detect_rule(rule, text)
        if hits:
            violations.append(
                Violation(
                    rule_name=rule.get("name", "unknown"),
                    rule_description=rule.get("description", ""),
                    fix=rule.get("fix", ""),
                    positions=[h[0] for h in hits],
                    snippets=[h[1] for h in hits],
                )
            )
    return violations


def build_redraft_note(violations: list[Violation]) -> str:
    """Assemble a concrete redraft instruction from a list of violations."""
    lines = ["The previous draft violated the AI-tell rules. Fix EVERY violation listed below."]
    for v in violations:
        lines.append("")
        lines.append(f"## Violation: {v.rule_name}")
        lines.append(f"Rule: {v.rule_description.strip()}")
        lines.append(f"Count: {v.count}")
        lines.append(f"First offending snippet: {v.snippets[0][:200]}")
        lines.append(f"Fix: {v.fix.strip()}")
    lines.append("")
    lines.append("Rewrite the entire draft applying ALL fixes. Return the same frontmatter+body format.")
    return "\n".join(lines)


def build_rules_block_for_prompt() -> str:
    """Render active rules as a concise block to inject into drafting prompts."""
    rules = load_active_rules()
    if not rules:
        return ""
    lines = ["## Zero-tolerance AI-tell rules (every single one is enforced post-draft)"]
    for r in rules:
        name = r.get("name", "?")
        desc = r.get("description", "").strip()
        fix = r.get("fix", "").strip()
        examples = r.get("examples") or {}
        bad = examples.get("bad", "")
        good = examples.get("good", "")
        lines.append("")
        lines.append(f"### {name}")
        lines.append(f"{desc}")
        lines.append(f"Fix: {fix}")
        if bad:
            lines.append(f"Wrong: {bad}")
        if good:
            if isinstance(good, list):
                for g in good:
                    lines.append(f"Right: {g}")
            else:
                lines.append(f"Right: {good}")
    return "\n".join(lines)


# ---- Hard-strip fallbacks for when redraft fails ----

def hard_strip_regex_rule(text: str, rule: dict[str, Any]) -> str:
    """For regex rules only — substitute matches with a safe alternative.
    Custom-detector rules cannot be hard-stripped; they must be redrafted or
    marked low confidence.
    """
    det = rule.get("detector", {})
    if det.get("type") != "regex":
        return text
    pattern = det.get("pattern", "")
    # Rule-specific hard-strips
    name = rule.get("name", "")
    if name == "em_dash":
        return re.sub(r"[—–]", ", ", text)
    if name == "not_just_but_also":
        # Leave as-is (too risky to auto-rewrite structurally); redraft or flag
        return text
    return text
