"""Tests for retry_policy.plan -- Critique -> RetryJob[]."""

from __future__ import annotations

from content_factory.reels_engine.lane_a.contracts import (
    BeatGrade, Critique, RetryDirective,
)
from content_factory.reels_engine.lane_a.retry_policy import plan


def _bg(beat_id: str, grade: str, skill: str = "compositor") -> BeatGrade:
    return BeatGrade(
        beat_id=beat_id, grade=grade, reason="x", suggested_fix="y",
        attributed_skill=skill,
    )


def _critique(**overrides) -> Critique:
    defaults = dict(
        overall_grade="tune",
        per_beat={},
        deterministic_checks={"subtitle_ok": True},
        reference_gap=None,
        retry_directives=[],
    )
    defaults.update(overrides)
    return Critique(**defaults)


def test_plan_uses_explicit_directives_when_present():
    critique = _critique(
        retry_directives=[
            RetryDirective(beat_id="b02", skill="compositor", params={"k": 1}),
            RetryDirective(beat_id="b03", skill="voice_director", params={}),
        ],
    )
    jobs = plan(critique)
    assert {(j.beat_id, j.skill) for j in jobs} == {
        ("b02", "compositor"), ("b03", "voice_director"),
    }
    # Directive params flow through.
    assert next(j for j in jobs if j.beat_id == "b02").params == {"k": 1}


def test_plan_synthesizes_from_per_beat_when_directives_empty():
    critique = _critique(
        per_beat={
            "b01": _bg("b01", "ship", "compositor"),
            "b02": _bg("b02", "tune", "compositor"),
            "b03": _bg("b03", "reshoot", "voice_director"),
        },
    )
    jobs = plan(critique)
    assert {(j.beat_id, j.skill) for j in jobs} == {
        ("b02", "compositor"), ("b03", "voice_director"),
    }


def test_plan_skips_non_retriable_skills():
    # attributed_skill="critic" or "unknown" -> no productive retry.
    critique = _critique(
        per_beat={
            "b01": _bg("b01", "tune", "critic"),
            "b02": _bg("b02", "reshoot", "unknown"),
        },
    )
    assert plan(critique) == []


def test_plan_enforces_2_retry_cap():
    critique = _critique(
        retry_directives=[RetryDirective(beat_id="b02", skill="compositor")],
    )
    # Already at cap -> no job.
    assert plan(critique, attempts_so_far={"b02": 2}) == []
    # One below cap -> one job with attempts_so_far threaded in.
    jobs = plan(critique, attempts_so_far={"b02": 1})
    assert len(jobs) == 1
    assert jobs[0].attempts_so_far == 1
    assert jobs[0].attempts_remaining == 1


def test_retry_job_attempts_remaining_never_negative():
    critique = _critique(
        retry_directives=[RetryDirective(beat_id="b01", skill="compositor")],
    )
    # Over-budget histories still produce empty jobs (filtered out),
    # but the invariant should hold if a job is constructed manually.
    from content_factory.reels_engine.lane_a.retry_policy import RetryJob
    j = RetryJob(beat_id="b01", skill="compositor", attempts_so_far=5)
    assert j.attempts_remaining == 0


def test_plan_empty_when_all_ship():
    critique = _critique(
        per_beat={"b01": _bg("b01", "ship"), "b02": _bg("b02", "ship")},
    )
    assert plan(critique) == []
