"""Evergreen pillar pool. Rotates pillars across consecutive picks."""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class EvergreenItem:
    pillar: str
    headline: str
    cta_keyword: str


@dataclass
class EvergreenPool:
    items: list[EvergreenItem]

    @classmethod
    def from_yaml(cls, path: Path) -> "EvergreenPool":
        raw = yaml.safe_load(path.read_text())
        return cls(items=[EvergreenItem(**it) for it in raw["items"]])

    def pick_reel(self, *, recent_pillars: list[str]) -> EvergreenItem:
        candidates = [it for it in self.items if it.pillar not in recent_pillars]
        if not candidates:
            candidates = list(self.items)
        return random.choice(candidates)

    def pick_carousel(self, *, recent_pillars: list[str]) -> EvergreenItem:
        return self.pick_reel(recent_pillars=recent_pillars)
