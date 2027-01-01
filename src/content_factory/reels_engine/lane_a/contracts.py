"""Typed contracts for the v2 reels engine.

Shared dataclasses that every v2 skill emits or consumes. These are the
ONLY things the orchestrator and retry policy need to understand — see
docs/superpowers/specs/2026-05-10-reels-factory-v2-design.md §3.

All dataclasses are frozen so the orchestrator can pass them across
threads / cached method boundaries safely. Every dataclass carries a
symmetric `to_dict` / `from_dict` pair so artifacts persist as plain
JSON under `state/reels_lane_a/<date>/<reel_id>/`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Role = Literal["presenter", "typography", "broll", "stills", "mixed"]
Emphasis = Literal["low", "mid", "high"]
OverallGrade = Literal["ship", "tune", "reshoot"]
BeatGradeValue = Literal["ship", "tune", "reshoot"]
AttributedSkill = Literal[
    "beat_writer", "voice_director", "shot_planner", "compositor", "critic", "unknown"
]

_VALID_ROLES = {"presenter", "typography", "broll", "stills", "mixed"}
_VALID_EMPHASIS = {"low", "mid", "high"}
_VALID_GRADES = {"ship", "tune", "reshoot"}
_VALID_SKILLS = {
    "beat_writer", "voice_director", "shot_planner",
    "compositor", "critic", "unknown",
}


@dataclass(frozen=True)
class Beat:
    id: str
    text: str
    role: Role
    emphasis: Emphasis
    shot_intent: str
    target_seconds: float

    def __post_init__(self) -> None:
        if self.role not in _VALID_ROLES:
            raise ValueError(f"Beat.role={self.role!r} not in {sorted(_VALID_ROLES)}")
        if self.emphasis not in _VALID_EMPHASIS:
            raise ValueError(f"Beat.emphasis={self.emphasis!r} not in {sorted(_VALID_EMPHASIS)}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Beat":
        return cls(
            id=d["id"], text=d["text"], role=d["role"], emphasis=d["emphasis"],
            shot_intent=d["shot_intent"], target_seconds=float(d["target_seconds"]),
        )


@dataclass(frozen=True)
class TranscribedWordRef:
    """Slim form of reels_engine.lane_a.transcribe.TranscribedWord for persistence."""
    text: str
    start_s: float
    end_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TranscribedWordRef":
        return cls(text=d["text"], start_s=float(d["start_s"]), end_s=float(d["end_s"]))


@dataclass(frozen=True)
class TimedAudio:
    wav_path: Path
    total_duration_s: float
    beat_windows: dict[str, tuple[float, float]]
    word_timestamps: list[TranscribedWordRef] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "wav_path": str(self.wav_path),
            "total_duration_s": self.total_duration_s,
            "beat_windows": {k: [v[0], v[1]] for k, v in self.beat_windows.items()},
            "word_timestamps": [w.to_dict() for w in self.word_timestamps],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TimedAudio":
        return cls(
            wav_path=Path(d["wav_path"]),
            total_duration_s=float(d["total_duration_s"]),
            beat_windows={k: (float(v[0]), float(v[1])) for k, v in d["beat_windows"].items()},
            word_timestamps=[TranscribedWordRef.from_dict(w) for w in d.get("word_timestamps", [])],
        )


@dataclass(frozen=True)
class Shot:
    beat_id: str
    kind: Role
    start_s: float
    end_s: float
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in _VALID_ROLES:
            raise ValueError(f"Shot.kind={self.kind!r} not in {sorted(_VALID_ROLES)}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Shot":
        return cls(
            beat_id=d["beat_id"], kind=d["kind"],
            start_s=float(d["start_s"]), end_s=float(d["end_s"]),
            params=dict(d.get("params") or {}),
        )


@dataclass(frozen=True)
class BeatGrade:
    beat_id: str
    grade: BeatGradeValue
    reason: str
    suggested_fix: str
    attributed_skill: AttributedSkill

    def __post_init__(self) -> None:
        if self.grade not in _VALID_GRADES:
            raise ValueError(f"BeatGrade.grade={self.grade!r} not in {sorted(_VALID_GRADES)}")
        if self.attributed_skill not in _VALID_SKILLS:
            raise ValueError(
                f"BeatGrade.attributed_skill={self.attributed_skill!r} not in {sorted(_VALID_SKILLS)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BeatGrade":
        return cls(
            beat_id=d["beat_id"], grade=d["grade"], reason=d["reason"],
            suggested_fix=d["suggested_fix"], attributed_skill=d["attributed_skill"],
        )


@dataclass(frozen=True)
class ReferenceGap:
    score: float
    top_gaps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ReferenceGap":
        return cls(score=float(d["score"]), top_gaps=list(d.get("top_gaps") or []))


@dataclass(frozen=True)
class RetryDirective:
    beat_id: str
    skill: AttributedSkill
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.skill not in _VALID_SKILLS:
            raise ValueError(f"RetryDirective.skill={self.skill!r} not in {sorted(_VALID_SKILLS)}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RetryDirective":
        return cls(beat_id=d["beat_id"], skill=d["skill"], params=dict(d.get("params") or {}))


@dataclass(frozen=True)
class Critique:
    overall_grade: OverallGrade
    per_beat: dict[str, BeatGrade]
    deterministic_checks: dict[str, bool]
    reference_gap: ReferenceGap | None = None
    retry_directives: list[RetryDirective] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.overall_grade not in _VALID_GRADES:
            raise ValueError(
                f"Critique.overall_grade={self.overall_grade!r} not in {sorted(_VALID_GRADES)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_grade": self.overall_grade,
            "per_beat": {k: v.to_dict() for k, v in self.per_beat.items()},
            "deterministic_checks": dict(self.deterministic_checks),
            "reference_gap": self.reference_gap.to_dict() if self.reference_gap else None,
            "retry_directives": [r.to_dict() for r in self.retry_directives],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Critique":
        return cls(
            overall_grade=d["overall_grade"],
            per_beat={k: BeatGrade.from_dict(v) for k, v in (d.get("per_beat") or {}).items()},
            deterministic_checks=dict(d.get("deterministic_checks") or {}),
            reference_gap=ReferenceGap.from_dict(d["reference_gap"]) if d.get("reference_gap") else None,
            retry_directives=[RetryDirective.from_dict(r) for r in (d.get("retry_directives") or [])],
        )
