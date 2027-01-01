"""Authorship resolution for ingested atoms.

Two layers:
  1. Exact filename match against sources.yaml → priority_docs[] → primary_author
  2. Heuristic filename prefix ("Sam - X.docx" → "Sam") — fallback only

If neither matches, returns None and the atom's author field stays empty.
The drafting pipeline then falls back to routing by flag-text keywords.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from ..settings import CONFIG_DIR


def _load_priority_docs() -> dict[str, str | None]:
    with open(CONFIG_DIR / "sources.yaml") as f:
        data = yaml.safe_load(f)
    result: dict[str, str | None] = {}
    internal = data.get("internal", {})
    for section in internal.values():
        if not isinstance(section, dict):
            continue
        for doc in section.get("priority_docs", []) or []:
            name = doc.get("filename", "")
            author = doc.get("primary_author")
            if name:
                result[name] = author
    return result


_PRIORITY_CACHE: dict[str, str | None] | None = None


def _priority_authors() -> dict[str, str | None]:
    global _PRIORITY_CACHE
    if _PRIORITY_CACHE is None:
        _PRIORITY_CACHE = _load_priority_docs()
    return _PRIORITY_CACHE


def resolve_author_from_filename(path_or_name: str | Path) -> str | None:
    """Return the canonical author for a file, or None."""
    name = Path(path_or_name).name if isinstance(path_or_name, Path) else Path(path_or_name).name

    # Layer 1: exact match against priority_docs
    priority = _priority_authors()
    if name in priority:
        return priority[name]

    # Layer 2: "<Name> - title.docx", for anyone listed in config/team.yaml
    stem = Path(name).stem.lower()
    for person in _team_names():
        if stem.startswith(f"{person.lower()} - "):
            return person

    return None


def _team_names() -> list[str]:
    with open(CONFIG_DIR / "team.yaml") as f:
        data = yaml.safe_load(f) or {}
    people = data.get("team") or []
    return [p["display_name"] for p in people if p.get("display_name")]
