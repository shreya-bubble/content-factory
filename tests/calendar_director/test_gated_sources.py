"""Tests for gated trend sources (X, Instagram)."""
from __future__ import annotations

import pytest

from content_factory.calendar_director.trend_sources import x_twitter, instagram


def test_x_returns_empty_when_disabled():
    out = x_twitter.fetch_x(enabled=False)
    assert out == []


def test_instagram_returns_empty_when_disabled():
    out = instagram.fetch_instagram(enabled=False)
    assert out == []


def test_x_raises_when_enabled_without_key():
    with pytest.raises(NotImplementedError):
        x_twitter.fetch_x(enabled=True)


def test_instagram_raises_when_enabled_without_key():
    with pytest.raises(NotImplementedError):
        instagram.fetch_instagram(enabled=True)
