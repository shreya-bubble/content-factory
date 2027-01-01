"""ReelBrief — the input contract every lane consumes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .script_cues import Cue


@dataclass(frozen=True)
class Keyframe:
    """One beat of the Reel: a Banana prompt + the seconds it spans."""
    prompt: str
    duration_s: float = 6.0  # Kling's sweet spot is 5-10s/clip


@dataclass(frozen=True)
class ReelBrief:
    """Everything a lane needs to render one Reel.

    Loaded from a markdown brief or the daily calendar; same shape feeds
    Lane A, Lane B, Lane C so we can score them on identical input.

    Multi-reference: `character_anchor_images` carries 1+ stills. Single
    reference suffices for "easy mode" (same outfit/lighting); multiple
    references dramatically tighten facial-feature lock under wardrobe
    or lighting changes.
    """
    day_number: int
    date: str                            # YYYY-MM-DD
    character_anchor_images: list[Path]  # 1+ pictures of the presenter
    setup_description: str               # short scene description
    keyframes: list[Keyframe]            # ordered beats; total duration ~= script length
    script_text: str                     # ElevenLabs spoken copy (cues already stripped)
    voice_direction: str = ""            # optional EL voice settings hint
    output_dir: Path = field(default_factory=lambda: Path("state/reels_lane_a"))
    # Inline shot-grammar cues parsed from the raw packet script. Each Cue's
    # `clean_offset` is an index into `script_text`; `time_s` is filled in
    # by the pipeline once the EL audio's duration is known. Empty list =
    # no B-roll, no punches; compose falls back to the legacy talking-head.
    cues: list[Cue] = field(default_factory=list)

    @property
    def character_anchor_image(self) -> Path:
        """Back-compat: the first reference. Kept for code that only
        needs one (e.g., HeyGen's Photo Avatar trainer)."""
        return self.character_anchor_images[0]

    @property
    def total_seconds(self) -> float:
        return sum(k.duration_s for k in self.keyframes)

    @property
    def reel_id(self) -> str:
        """Stable per-reel identifier used as the artifact-tree leaf.

        v2 persists contracts under <output_dir>/<date>/<reel_id>/; the
        slug is zero-padded to 3 digits so lexical sort matches numerical
        sort across 100+ reels.
        """
        return f"day{self.day_number:03d}"

    @property
    def artifact_dir(self) -> Path:
        """Resolved artifact directory. Creation is the caller's responsibility."""
        return self.output_dir / self.date / self.reel_id
