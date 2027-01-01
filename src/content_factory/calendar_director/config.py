"""Loads and validates calendar_director/config.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class RedditConfig(BaseModel):
    subreddits: list[str]
    min_upvotes: int = 30
    max_age_hours: int = 72


class GoogleNewsConfig(BaseModel):
    seed_terms: list[str]
    region: str = "IN"


class DirectorConfig(BaseModel):
    reddit: RedditConfig
    google_news: GoogleNewsConfig
    hard_rejects: list[str] = Field(default_factory=list)
    score_boost_keywords: dict[str, float] = Field(default_factory=dict)


def load_config(path: Path) -> DirectorConfig:
    raw = yaml.safe_load(path.read_text())
    return DirectorConfig.model_validate(raw)
