"""Extract cut cadence from a reference reel via ffprobe scene-change detection.

The v2 Shot Planner mirrors the reference reel's pacing -- how many cuts
in the first 5s of a 25s reel, whether the midsection holds on one shot
or flickers, whether the payoff beat lands on a hard cut. Today's
pipeline hardcodes `BROLL_SPAN_S=3.0 / PUNCH_SPAN_S=0.6`; this module
replaces those constants with a cadence drawn from a real reference.

`Grammar` is a small value object:
  intervals : [0.30, 1.10, 0.45, ...] seconds between consecutive cuts
  total_s   : reel duration
  cut_count : # of detected cuts
  role_hint : heuristic Role sequence based on interval lengths:
              - interval < 0.8s  -> "broll"   (fast B-roll flicker)
              - 0.8s <= i < 2.0s -> "typography" (rhythmic kinetic type)
              - i >= 2.0s        -> "presenter"    (long holds on a face)

`DEFAULT_GRAMMAR` gives a canonical explainer cadence (Vox-style) for
reels where no near-topic reference exists in content_atoms. The gate
is the Beat Writer's similarity query; if that returns nothing, we fall
back here so rendering is never blocked on corpus gaps.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

# Scene-change sensitivity. 0.30 catches hard cuts reliably and skips
# soft in-shot movement; 0.15 would over-count on hand-held b-roll.
_SCENE_THRESHOLD = 0.30


@dataclass(frozen=True)
class Grammar:
    intervals: list[float]
    total_s: float
    cut_count: int
    role_hint: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Grammar":
        return cls(
            intervals=[float(x) for x in d.get("intervals") or []],
            total_s=float(d["total_s"]),
            cut_count=int(d["cut_count"]),
            role_hint=list(d.get("role_hint") or []),
        )


# A defensible default when no near-topic reference is available. Five
# beats over 25s with hook/reveal/stat/beat/cta cadence -- approximates
# the shape of a clean IG explainer reel.
DEFAULT_GRAMMAR = Grammar(
    intervals=[3.0, 3.5, 5.0, 4.0, 4.5, 5.0],
    total_s=25.0,
    cut_count=6,
    role_hint=["presenter", "typography", "broll", "typography", "stills", "presenter"],
)


def extract(mp4_path: Path, cache_path: Path | None = None) -> Grammar:
    """Extract a `Grammar` from the MP4. Cached by caller-supplied path.

    Uses ffmpeg's `select='gt(scene\\,THR)'` filter + showinfo to dump
    the timestamps of every cut, then walks the timeline to compute
    intervals and role hints.
    """
    if cache_path and cache_path.exists() and cache_path.stat().st_size > 0:
        try:
            return Grammar.from_dict(json.loads(cache_path.read_text()))
        except Exception:
            log.warning("[reference_grammar] cache unreadable, re-extracting: %s", cache_path)

    if not mp4_path.exists():
        raise FileNotFoundError(f"reference mp4 not found: {mp4_path}")

    total_s = _probe_duration(mp4_path)
    cut_times = _scene_change_timestamps(mp4_path, threshold=_SCENE_THRESHOLD)

    intervals = _intervals_from_cuts(cut_times, total_s)
    role_hint = [_interval_to_role(i) for i in intervals]

    grammar = Grammar(
        intervals=intervals,
        total_s=total_s,
        cut_count=len(cut_times),
        role_hint=role_hint,
    )
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(grammar.to_dict(), indent=2))
    return grammar


def _probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def _scene_change_timestamps(mp4_path: Path, *, threshold: float) -> list[float]:
    """Return PTS (seconds) of every scene change above `threshold`.

    ffmpeg writes one `pts_time` per detected frame to stderr via the
    showinfo filter; we parse those out.
    """
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", str(mp4_path),
        "-vf", f"select='gt(scene\\,{threshold})',showinfo",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    # showinfo writes to stderr regardless of exit status.
    stderr = res.stderr or ""
    out: list[float] = []
    for match in re.finditer(r"pts_time:(\d+\.\d+)", stderr):
        out.append(float(match.group(1)))
    return sorted(out)


def _intervals_from_cuts(cut_times: list[float], total_s: float) -> list[float]:
    """Consecutive deltas between [0, cuts..., total_s]. All positive, in order."""
    boundaries = [0.0] + [t for t in cut_times if 0.0 < t < total_s] + [total_s]
    boundaries = sorted(set(round(b, 3) for b in boundaries))
    return [round(boundaries[i + 1] - boundaries[i], 3) for i in range(len(boundaries) - 1)]


def _interval_to_role(interval_s: float) -> str:
    if interval_s < 0.8:
        return "broll"
    if interval_s < 2.0:
        return "typography"
    return "presenter"
