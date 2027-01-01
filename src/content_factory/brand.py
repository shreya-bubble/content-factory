"""Your brand details, read from config/brand.yaml.

Every prompt that needs to know who it is writing for uses this module, so the
brand is described in one place.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import yaml

from .settings import CONFIG_DIR, REPO_ROOT

log = logging.getLogger(__name__)

_COLOURS = {
    "accent": "#2F6FED",
    "text": "#1F2933",
    "card": "#FFFFFF",
    "video_background": "#14181F",
    "video_text": "#F5F5F5",
    "video_accent": "#6EA8FE",
}

_LINES = (
    ("about", "What it does"),
    ("audience", "Audience"),
    ("website", "Website"),
    ("call_to_action", "Call to action"),
    ("visual_style", "Visual style"),
    ("presenter", "Presenter in videos"),
)


def load() -> dict[str, Any]:
    path = CONFIG_DIR / "brand.yaml"
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text()) or {}


def name() -> str:
    return str(load().get("name") or "").strip() or "our brand"


def mark() -> str:
    """The name drawn on pictures. Empty until the brand has a name."""
    return str(load().get("name") or "").strip()


def colour(key: str) -> tuple[int, int, int]:
    """A colour from brand.yaml as (red, green, blue)."""
    value = str((load().get("colours") or {}).get(key) or _COLOURS[key]).strip()
    if not re.fullmatch(r"#[0-9A-Fa-f]{6}", value):
        log.warning("brand.yaml: colour %s is %r, expected e.g. #2F6FED; using the default", key, value)
        value = _COLOURS[key]
    return int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16)


def presenter_picture() -> Path:
    """Where the presenter's picture should be. The file may not exist yet."""
    value = str(load().get("presenter_picture") or "").strip() or "assets/presenter.png"
    return REPO_ROOT / value


def pronunciations() -> dict[str, str]:
    return {str(k): str(v) for k, v in (load().get("pronunciations") or {}).items()}


def spell_out() -> list[str]:
    return [str(word) for word in load().get("spell_out") or []]


def call_to_action() -> str:
    return str(load().get("call_to_action") or "").strip() or "follow us for more"


def block() -> str:
    """The brand described as plain lines, leaving out anything not filled in."""
    data = load()
    lines = [f"Brand: {name()}"]
    for key, label in _LINES:
        value = str(data.get(key) or "").strip()
        if value:
            lines.append(f"{label}: {value}")
    lines += [f"True: {fact}" for fact in data.get("true_facts") or []]
    lines += [f"Never claim: {fact}" for fact in data.get("never_claim") or []]
    return "\n".join(lines)


def look() -> str:
    """The brand for picture prompts: no website or call to action, because the
    picture model would try to write them into the image."""
    data = load()
    lines = [f"Brand: {name()}"]
    for key, label in _LINES:
        value = str(data.get(key) or "").strip()
        if value and key in ("about", "audience", "visual_style"):
            lines.append(f"{label}: {value}")
    return ". ".join(lines) + "."


def fill(template: str) -> str:
    """Put the brand into a prompt that has {brand} or {brand_name} in it."""
    return template.replace("{brand_name}", name()).replace("{brand}", block())
