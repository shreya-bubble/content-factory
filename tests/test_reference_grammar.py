"""Tests for reference_grammar.py -- the ffprobe/ffmpeg scene-change extractor.

The extract() path shells out to ffmpeg so we keep that out of CI;
tests cover the pure helpers + the cache round-trip.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from content_factory.reels_engine.lane_a.reference_grammar import (
    DEFAULT_GRAMMAR,
    Grammar,
    _interval_to_role,
    _intervals_from_cuts,
    extract,
)


def test_interval_to_role_buckets():
    assert _interval_to_role(0.3) == "broll"
    assert _interval_to_role(0.79) == "broll"
    assert _interval_to_role(0.80) == "typography"
    assert _interval_to_role(1.5) == "typography"
    assert _interval_to_role(2.0) == "presenter"
    assert _interval_to_role(5.0) == "presenter"


def test_intervals_from_cuts_no_cuts():
    # Zero cuts -> whole reel is one interval.
    assert _intervals_from_cuts([], 10.0) == [10.0]


def test_intervals_from_cuts_basic():
    # Cuts at 2s and 5s of a 10s reel -> three segments.
    intervals = _intervals_from_cuts([2.0, 5.0], 10.0)
    assert intervals == [2.0, 3.0, 5.0]


def test_intervals_from_cuts_dedupes_boundary():
    # Cut exactly on duration boundary shouldn't produce a zero-length tail.
    intervals = _intervals_from_cuts([10.0], 10.0)
    assert intervals == [10.0]


def test_intervals_from_cuts_sorts_unsorted_input():
    intervals = _intervals_from_cuts([5.0, 2.0], 10.0)
    assert intervals == [2.0, 3.0, 5.0]


def test_grammar_roundtrip_through_dict():
    g = Grammar(
        intervals=[1.0, 2.0, 3.0], total_s=6.0, cut_count=2,
        role_hint=["typography", "presenter", "presenter"],
    )
    assert Grammar.from_dict(g.to_dict()) == g


def test_default_grammar_is_sane():
    # Must parse as a valid Grammar and cover the whole duration.
    assert abs(sum(DEFAULT_GRAMMAR.intervals) - DEFAULT_GRAMMAR.total_s) < 0.01
    assert len(DEFAULT_GRAMMAR.role_hint) == len(DEFAULT_GRAMMAR.intervals)
    for role in DEFAULT_GRAMMAR.role_hint:
        assert role in {"presenter", "typography", "broll", "stills", "mixed"}


def test_extract_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="reference mp4 not found"):
        extract(tmp_path / "nope.mp4")


def test_extract_cache_hit_short_circuits(tmp_path: Path):
    cache = tmp_path / "grammar.json"
    payload = {
        "intervals": [1.0, 2.0], "total_s": 3.0, "cut_count": 1,
        "role_hint": ["typography", "presenter"],
    }
    cache.write_text(json.dumps(payload))
    # MP4 path can be garbage -- cache hit must not touch it.
    result = extract(tmp_path / "garbage.mp4", cache_path=cache)
    assert result == Grammar.from_dict(payload)
