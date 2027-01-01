"""Retry Policy -- Critique -> list of per-beat retry jobs.

Takes the Critic's per-beat grades + retry directives and emits a
filtered, capped work list the orchestrator can iterate on. Rules:

  * Tier-1 deterministic failure -> NO retry. Manual triage.
    (Orchestrator checks this; retry_policy.plan() only runs when
    Tier-1 passed.)
  * Any beat graded "ship" -> skipped.
  * Beats graded "tune" or "reshoot" with a known `attributed_skill`
    -> one RetryJob per beat, targeting the attributed skill.
  * Beats with attributed_skill="critic" or "unknown" -> skipped
    (no productive retry; surfaces as a Critic rule-gap ticket).
  * Each beat has a 2-retry lifetime budget across invocations of
    plan() -- caller threads in the current retry counts so we can
    refuse a 3rd attempt.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from .contracts import AttributedSkill, Critique, RetryDirective

log = logging.getLogger(__name__)

_MAX_RETRIES_PER_BEAT = 2

# Skills the orchestrator can actually dispatch. `critic` / `unknown`
# are placeholders the Critic uses when it can't attribute -- no retry
# is productive so we drop those directives.
_RETRIABLE_SKILLS: set[AttributedSkill] = {
    "beat_writer", "voice_director", "shot_planner", "compositor",
}


@dataclass(frozen=True)
class RetryJob:
    beat_id: str
    skill: AttributedSkill
    params: dict[str, Any] = field(default_factory=dict)
    attempts_so_far: int = 0

    @property
    def attempts_remaining(self) -> int:
        return max(0, _MAX_RETRIES_PER_BEAT - self.attempts_so_far)


def plan(
    critique: Critique,
    *,
    attempts_so_far: dict[str, int] | None = None,
) -> list[RetryJob]:
    """Emit retry jobs for every actionable beat in the critique.

    `attempts_so_far` maps beat_id -> how many retries this beat has
    already accumulated across prior critique passes. Beats at the cap
    are not retried again; orchestrator should DM triage with the
    Critique so a person can step in.
    """
    attempts_so_far = dict(attempts_so_far or {})
    jobs: list[RetryJob] = []
    # Prefer explicit retry_directives from the Critic; if none are
    # emitted, synthesise from per_beat grades.
    directives = critique.retry_directives or _synthesize_directives(critique)

    for directive in directives:
        if directive.skill not in _RETRIABLE_SKILLS:
            log.info(
                "[retry_policy] skipping beat=%s skill=%s (not retriable)",
                directive.beat_id, directive.skill,
            )
            continue

        attempts = attempts_so_far.get(directive.beat_id, 0)
        if attempts >= _MAX_RETRIES_PER_BEAT:
            log.info(
                "[retry_policy] beat=%s over budget (%d/%d); skipping",
                directive.beat_id, attempts, _MAX_RETRIES_PER_BEAT,
            )
            continue

        jobs.append(RetryJob(
            beat_id=directive.beat_id,
            skill=directive.skill,
            params=dict(directive.params or {}),
            attempts_so_far=attempts,
        ))

    return jobs


def _synthesize_directives(critique: Critique) -> list[RetryDirective]:
    """Fallback when the Critic didn't emit explicit directives -- take
    per-beat grades and produce directives for every non-ship beat
    whose attributed_skill is retriable."""
    out: list[RetryDirective] = []
    for beat_id, grade in critique.per_beat.items():
        if grade.grade == "ship":
            continue
        skill = grade.attributed_skill
        if skill not in _RETRIABLE_SKILLS:
            continue
        out.append(RetryDirective(beat_id=beat_id, skill=skill, params={}))
    return out
