"""Lane A orchestrator + CLI.

Pipeline (post-cues, May 2026):

    1. Parallel kickoff:
        - ElevenLabs voice synth (~30s)
        - Nova Reel B-roll renders, one per [B-ROLL] cue (~2-5 min each, in
          a background thread pool — slowest step we don't want to serialize
          behind voice synth or Hedra)
    2. ElevenLabs WAV lands -> probe duration -> resolve cue timestamps.
    3. Hedra Avatar -> talking-head MP4 with lip-sync to the EL audio.
    4. Wait for the Nova batch.
    5. ffmpeg compose: segment Hedra along cue boundaries, swap B-roll
       segments, apply PUNCH zooms, mux original Hedra audio, burn the
       Day-N overlay if applicable.

Cue-less reels skip steps 1b/4 and the segment logic in compose, so the
behavior of day-counter reels without markers is bit-for-bit
unchanged from the old pipeline.

Usage:
    .venv/bin/python -m content_factory.reels_engine.lane_a.pipeline \\
        --day 1 [--reply-count N]
"""

from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from ... import brand
from ...settings import settings
from .brief import Keyframe, ReelBrief
from .broll import BrollClip, render_brolls_concurrent
from .compose import compose_final
from .hedra import render_talking_head
from .qa import run_qa
from .script_cues import Cue, place_cues_on_audio
from .subtitles import SubtitleCue, chunk_to_cues
from .transcribe import Transcript, transcribe_audio
from .voice import synthesize

log = logging.getLogger(__name__)


def run_lane_a(brief: ReelBrief, reply_count: int | None = None) -> Path:
    """Run all steps; return the final overlay-burned MP4 path."""
    log.info(
        "[lane_a.pipeline] day=%d script=%d chars cues=%d",
        brief.day_number, len(brief.script_text), len(brief.cues),
    )

    broll_prompts = [c.prompt for c in brief.cues if c.kind == "broll" and c.prompt]
    broll_future: Future[dict[str, BrollClip | None]] | None = None
    pool: ThreadPoolExecutor | None = None
    if broll_prompts:
        log.info("[lane_a.pipeline] kicking off %d Nova B-roll renders", len(broll_prompts))
        pool = ThreadPoolExecutor(max_workers=1)
        broll_future = pool.submit(render_brolls_concurrent, broll_prompts)

    audio = synthesize(brief)                       # 1a / 2

    from .compose import _probe_duration  # local import: avoids cycle on doc renders
    try:
        audio_dur = _probe_duration(audio)
    except Exception:
        audio_dur = brief.total_seconds

    # Kick off Transcribe in parallel with Hedra so we don't pay the
    # 30-90s job overhead serially. The pool we spun up for Nova above
    # is already at max_workers=1, so use a fresh one for the ASR job
    # rather than queueing behind the B-roll batch.
    transcribe_pool = ThreadPoolExecutor(max_workers=1)
    transcribe_future: Future[Transcript] = transcribe_pool.submit(
        transcribe_audio, audio,
    )

    # Resolve cue timestamps now that we know the real audio length.
    placed_cues: list[Cue] = []
    if brief.cues:
        placed_cues = place_cues_on_audio(brief.cues, brief.script_text, audio_dur)
        log.info(
            "[lane_a.pipeline] cues placed: %s",
            [(c.kind, round(c.time_s or 0.0, 2)) for c in placed_cues],
        )

    anchor = brief.character_anchor_images[0]
    hedra_mp4 = render_talking_head(brief, keyframe_image=anchor, audio=audio)  # 3

    broll_clips: dict[str, BrollClip] = {}
    if broll_future is not None:
        log.info("[lane_a.pipeline] waiting on Nova batch ...")
        result = broll_future.result()
        broll_clips = {p: c for p, c in result.items() if c is not None}
        log.info(
            "[lane_a.pipeline] Nova batch done: %d/%d clips",
            len(broll_clips), len(broll_prompts),
        )
    if pool is not None:
        pool.shutdown(wait=True)

    # Block on the ASR job — we need the word-timed transcript for the
    # subtitle layer below. A Transcribe failure isn't worth blocking the
    # render: log + ship without subtitles. (The QA pass will still note
    # the absence and grade accordingly.)
    transcript: Transcript | None = None
    subtitle_cues: list[SubtitleCue] = []
    try:
        transcript = transcribe_future.result()
        # Pass the script so cue display text comes from what the presenter was
        # supposed to say (timing still derived from transcript word
        # boundaries). Protects against ASR drift on special terms.
        subtitle_cues = chunk_to_cues(
            transcript, audio_dur, script_text=brief.script_text,
        )
        log.info(
            "[lane_a.pipeline] subtitles: %d cues over %.2fs",
            len(subtitle_cues), audio_dur,
        )
    except Exception as exc:
        log.exception("[lane_a.pipeline] transcribe/subtitle build failed: %s", exc)
    finally:
        transcribe_pool.shutdown(wait=True)

    final = compose_final(                          # 5
        brief, hedra_mp4, reply_count,
        cues=placed_cues, broll_clips=broll_clips,
        subtitles=subtitle_cues,
    )

    # 6. QA — Gemini critic + transcript-based pronunciation diff;
    # failures are swallowed inside run_qa so a flaky critic never
    # blocks the render from being delivered.
    run_qa(final, brief, placed_cues, transcript=transcript)

    # v2 Critic — runs alongside run_qa for Stage-1 calibration. Writes
    # the contract artifact tree (beats.json, timed_audio.json,
    # shots.json, critique.json) under brief.artifact_dir so downstream
    # tooling can diff v2 verdicts against the legacy qa.py card.
    if settings.critic_v2_enabled:
        try:
            _run_critic_v2(brief, final, placed_cues, transcript, subtitle_cues, audio)
        except Exception as exc:
            log.exception("[lane_a.pipeline] critic v2 failed (non-fatal): %s", exc)

    log.info("[lane_a.pipeline] done: %s", final)
    return final


def _run_critic_v2(
    brief: ReelBrief,
    final_mp4: Path,
    placed_cues: list[Cue],
    transcript: Transcript | None,
    subtitle_cues: list[SubtitleCue],
    audio_wav: Path,
) -> None:
    """Build v2 contracts from the Cue-pipeline state, run the 3-tier
    critic, persist the artifact tree, message the owner.

    Everything here is Stage-1 scaffolding; Stage 2 replaces the adapter
    calls with native contract emission from the five skills.
    """
    import json as _json

    from . import contracts_adapter
    from .critic import run_critic
    from .critic_dm import dm_critique
    from .contracts import TimedAudio

    artifact_dir = brief.artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)

    beats = contracts_adapter.brief_to_beats(brief)
    (artifact_dir / "beats.json").write_text(
        _json.dumps([b.to_dict() for b in beats], indent=2)
    )

    from .compose import _probe_duration
    total_duration_s = _probe_duration(audio_wav)

    timed_audio: TimedAudio = contracts_adapter.transcript_to_timed_audio(
        wav_path=audio_wav,
        total_duration_s=total_duration_s,
        transcript=transcript,
        beats=beats,
    )
    (artifact_dir / "timed_audio.json").write_text(
        _json.dumps(timed_audio.to_dict(), indent=2)
    )

    shots = contracts_adapter.cues_to_shots(
        beats=beats, timed_audio=timed_audio, cues=placed_cues,
    )
    (artifact_dir / "shots.json").write_text(
        _json.dumps([s.to_dict() for s in shots], indent=2)
    )

    # Tier-3 reference is deferred to Stage 2 (needs content_atoms
    # similarity query). Pass None for now; Tier 3 will skip cleanly.
    critique = run_critic(
        final_mp4=final_mp4,
        beats=beats,
        timed_audio=timed_audio,
        shots=shots,
        subtitle_cues=subtitle_cues,
        transcript_text=transcript.text if transcript else None,
        reference_mp4=None,
        reference_label="",
    )

    critique_path = artifact_dir / "critique.json"
    critique_path.write_text(_json.dumps(critique.to_dict(), indent=2))
    log.info(
        "[lane_a.pipeline] critic v2: grade=%s persisted=%s",
        critique.overall_grade, critique_path,
    )

    dm_critique(
        final_mp4=final_mp4, critique=critique,
        artifact_path=critique_path, day_number=brief.day_number,
        user_id=settings.critic_v2_dm_user_id,
    )


def _default_day1_brief() -> ReelBrief:
    """Day-1 brief; single face-on neutral keyframe."""
    repo_root = Path(__file__).resolve().parents[4]
    return ReelBrief(
        day_number=1,
        date="2026-04-28",
        character_anchor_images=[brand.presenter_picture()],
        setup_description=(
            "A tidy, lived-in room as a soft, out-of-focus background. Soft "
            "daylight through a window. Quiet, grounded, real. The frame is a "
            "face-on talking-head shot: the presenter is the subject, not the room."
        ),
        keyframes=[
            Keyframe(
                prompt=(
                    "Face-on medium close-up, eye-line directly to camera. "
                    "Hands relaxed, no props. "
                    "Mouth softly closed in a neutral, ready-to-speak pose. "
                    "Warm, calm expression starting in the eyes. Background "
                    "visible but soft-focus."
                ),
                duration_s=20.0,
            ),
        ],
        script_text=(
            f"Hello from {brand.name()}. This is a test video. "
            "If you can see and hear this clearly, video making works."
        ),
        voice_direction=(
            "Warm, conversational, mid-paced. Not announcer-y. Slight smile "
            "at 'hello.'"
        ),
        output_dir=repo_root / "state" / "reels_lane_a",
    )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    ap = argparse.ArgumentParser(description="Lane A daily Reel runner")
    ap.add_argument("--day", type=int, default=1, help="Brief preset to load (default: 1)")
    ap.add_argument(
        "--reply-count", type=int, default=None,
        help="Number of replies to show at the bottom; omit for none",
    )
    args = ap.parse_args()

    if args.day != 1:
        sys.exit(f"only day=1 brief is bundled today; got {args.day}")
    brief = _default_day1_brief()

    final = run_lane_a(brief, reply_count=args.reply_count)
    print(f"\nFINAL: {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
