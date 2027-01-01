"""v2 Orchestrator -- wires the 5 skills into one end-to-end render.

Flow:
  1. Beat Writer    -- brief                          -> beats
  2. Voice Director -- beats                          -> timed_audio
  3. (if presenter)      -- beats + audio + keyframe       -> hedra_mp4
  4. Shot Planner   -- beats + timed_audio            -> shots
  5. Compositor     -- shots + timed_audio + subtitles -> final.mp4
  6. Critic         -- final + artifacts              -> critique
  7. Retry Policy   -- critique                        -> RetryJob[]
        re-runs the attributed skills per beat, ship after <= 2 retries

Every intermediate lands on disk under `brief.artifact_dir` so a person's
feedback can attribute an issue to a skill without re-rendering (see
spec §6).

Feature-flag gate: `settings.reels_orchestrator_v2_enabled`. When False
the old `pipeline.run_lane_a` stays authoritative; when True
`render_for_packet` calls `run_v2` below. Cutover planned post-
calibration gate.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from ... import brand
from ...settings import settings
from . import beat_writer, contracts_adapter, reference_grammar, shot_planner, voice_director
from .brief import ReelBrief
from .broll import render_brolls_concurrent
from .compositor import compose_shots
from .contracts import Beat, Critique, Shot, TimedAudio
from .critic import run_critic
from .critic_dm import dm_critique
from .hedra import render_talking_head
from .retry_policy import RetryJob, plan as retry_plan
from .subtitles import SubtitleCue, chunk_to_cues
from .transcribe import Transcript, TranscribedWord

log = logging.getLogger(__name__)

_MAX_ORCHESTRATOR_RETRIES = 2


def run_v2(
    brief: ReelBrief,
    *,
    reply_count: int | None = None,
    allowed_roles: list[str] | None = None,
) -> Path:
    """Render one reel end-to-end via the v2 skill chain.

    Returns the path to the final MP4 (always -- even after 2 retries
    don't lift the critique to 'ship', we ship and DM triage).

    `allowed_roles` forwards to Beat Writer; use it to guarantee a
    no-Hedra render by passing e.g. ["typography", "stills", "broll"].
    """
    log.info("[orchestrator.v2] start day=%d reel_id=%s", brief.day_number, brief.reel_id)
    t0 = time.monotonic()

    artifact_dir = brief.artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)

    beats = _run_beat_writer(brief, artifact_dir, allowed_roles=allowed_roles)
    timed_audio = _run_voice_director(beats, artifact_dir)

    hedra_mp4 = _maybe_render_hedra(beats, brief, timed_audio)
    shots = _run_shot_planner(beats, timed_audio, hedra_mp4, artifact_dir)
    shots = _materialize_nova_brolls(shots, artifact_dir)
    shots = _materialize_banana_stills(shots, artifact_dir)

    subtitle_cues = _build_subtitle_cues(brief, timed_audio)

    final_mp4, critique = _render_and_critique(
        brief=brief, beats=beats, timed_audio=timed_audio, shots=shots,
        subtitle_cues=subtitle_cues, artifact_dir=artifact_dir,
        reply_count=reply_count,
    )

    # Retry loop. Only runs when Tier-1 passed; Tier-1 failures are
    # non-retriable (DM triage). The retry_policy caps at 2 per beat.
    attempts: dict[str, int] = {}
    for retry_round in range(_MAX_ORCHESTRATOR_RETRIES):
        if critique.overall_grade == "ship" or not _tier1_passed(critique):
            break
        jobs = retry_plan(critique, attempts_so_far=attempts)
        if not jobs:
            log.info("[orchestrator.v2] no retriable jobs; stopping retries")
            break
        log.info(
            "[orchestrator.v2] retry round %d: %d jobs (%s)",
            retry_round + 1, len(jobs), [(j.beat_id, j.skill) for j in jobs],
        )
        beats, timed_audio, shots = _apply_retry_jobs(
            jobs=jobs, beats=beats, timed_audio=timed_audio, shots=shots,
            brief=brief, artifact_dir=artifact_dir, hedra_mp4=hedra_mp4,
            allowed_roles=allowed_roles,
        )
        shots = _materialize_nova_brolls(shots, artifact_dir)
        shots = _materialize_banana_stills(shots, artifact_dir)
        for job in jobs:
            attempts[job.beat_id] = attempts.get(job.beat_id, 0) + 1
        subtitle_cues = _build_subtitle_cues(brief, timed_audio)
        final_mp4, critique = _render_and_critique(
            brief=brief, beats=beats, timed_audio=timed_audio, shots=shots,
            subtitle_cues=subtitle_cues, artifact_dir=artifact_dir,
            reply_count=reply_count,
        )

    _persist_retries(artifact_dir, attempts)

    # Message the owner regardless of grade -- critique card doubles as the
    # status heartbeat so a tune/reshoot never ships silently.
    try:
        dm_critique(
            final_mp4=final_mp4, critique=critique,
            artifact_path=artifact_dir / "critique.json",
            day_number=brief.day_number,
            user_id=settings.critic_v2_dm_user_id,
        )
    except Exception as exc:
        log.warning("[orchestrator.v2] DM send failed (non-fatal): %s", exc)

    log.info(
        "[orchestrator.v2] done in %.1fs grade=%s final=%s",
        time.monotonic() - t0, critique.overall_grade, final_mp4,
    )
    return final_mp4


# --- pipeline stages ------------------------------------------------------


def _run_beat_writer(
    brief: ReelBrief, artifact_dir: Path,
    *, allowed_roles: list[str] | None = None,
) -> list[Beat]:
    beats = beat_writer.write(brief, allowed_roles=allowed_roles)
    (artifact_dir / "beats.json").write_text(
        json.dumps([b.to_dict() for b in beats], indent=2)
    )
    return beats


def _run_voice_director(beats: list[Beat], artifact_dir: Path) -> TimedAudio:
    timed_audio = voice_director.direct(beats, artifact_dir)
    (artifact_dir / "timed_audio.json").write_text(
        json.dumps(timed_audio.to_dict(), indent=2)
    )
    return timed_audio


def _maybe_render_hedra(
    beats: list[Beat], brief: ReelBrief, timed_audio: TimedAudio,
) -> Path | None:
    """Render Hedra iff any beat has role=presenter."""
    if not any(b.role == "presenter" for b in beats):
        return None
    if not brief.character_anchor_images:
        log.warning(
            "[orchestrator.v2] beat wants presenter but brief has no anchor; "
            "Shot Planner will raise when it tries to emit hedra_mp4"
        )
        return None
    anchor = brief.character_anchor_images[0]
    return render_talking_head(brief, keyframe_image=anchor, audio=timed_audio.wav_path)


def _run_shot_planner(
    beats: list[Beat], timed_audio: TimedAudio,
    hedra_mp4: Path | None, artifact_dir: Path,
) -> list[Shot]:
    inputs = shot_planner.ShotPlannerInputs(hedra_mp4=hedra_mp4)
    shots = shot_planner.plan(beats, timed_audio, inputs=inputs)
    (artifact_dir / "shots.json").write_text(
        json.dumps([s.to_dict() for s in shots], indent=2)
    )
    return shots


def _materialize_nova_brolls(
    shots: list[Shot], artifact_dir: Path,
) -> list[Shot]:
    """Resolve `kind="broll"` shots by rendering their Nova clips and
    injecting `nova_mp4` into `Shot.params`.

    Shot Planner emits `params["nova_prompt"]`; the Compositor's broll
    submodule consumes `params["nova_mp4"]`. This step bridges the two
    by calling `broll.render_brolls_concurrent` on the unique set of
    prompts and splicing the result back in. On a Nova failure for a
    given prompt we downgrade that Shot to typography so the reel still
    renders (matches the legacy pipeline's fallback).
    """
    broll_shots = [(i, s) for i, s in enumerate(shots) if s.kind == "broll"]
    if not broll_shots:
        return shots

    prompts = [s.params.get("nova_prompt", "") for _, s in broll_shots]
    prompts = [p for p in prompts if p]
    if not prompts:
        return shots

    log.info("[orchestrator.v2] rendering %d Nova B-roll prompts", len(set(prompts)))
    clips = render_brolls_concurrent(prompts)

    out: list[Shot] = list(shots)
    for idx, shot in broll_shots:
        prompt = shot.params.get("nova_prompt")
        clip = clips.get(prompt) if prompt else None
        if clip is None:
            log.warning(
                "[orchestrator.v2] Nova render failed for beat=%s prompt=%r; "
                "downgrading to typography",
                shot.beat_id, (prompt or "")[:60],
            )
            # Cheap typography fallback: a single bold line taken from the
            # prompt's leading phrase so the screen isn't empty.
            fallback_text = (prompt or "").split(".")[0].strip().upper()[:40] or brand.name().upper()
            out[idx] = Shot(
                beat_id=shot.beat_id, kind="typography",
                start_s=shot.start_s, end_s=shot.end_s,
                params={"lines": [{"text": fallback_text, "size": 100}],
                        "accent_rule": True},
            )
            continue
        params = dict(shot.params)
        params["nova_mp4"] = str(clip.local_path)
        out[idx] = Shot(
            beat_id=shot.beat_id, kind=shot.kind,
            start_s=shot.start_s, end_s=shot.end_s,
            params=params,
        )
    return out


def _materialize_banana_stills(
    shots: list[Shot], artifact_dir: Path,
) -> list[Shot]:
    """Pre-generate the still PNG for every `kind="stills"` shot so a
    Banana failure can downgrade to typography rather than crash the
    compositor mid-render.

    Compositor.stills.render_stills_shot already caches by
    sha256(prompt); we call through the same cache path here but handle
    exceptions by rewriting the Shot to a typography fallback.
    """
    from .compositor.stills import _ensure_still

    out: list[Shot] = list(shots)
    for i, shot in enumerate(shots):
        if shot.kind != "stills":
            continue
        try:
            still_path = _ensure_still(shot.params)
        except Exception as exc:
            prompt = shot.params.get("banana_prompt", "")
            log.warning(
                "[orchestrator.v2] Banana still failed for beat=%s (%.120s): %s; "
                "downgrading to typography",
                shot.beat_id, prompt, exc,
            )
            fallback_text = prompt.split(".")[0].strip().upper()[:40] or brand.name().upper()
            out[i] = Shot(
                beat_id=shot.beat_id, kind="typography",
                start_s=shot.start_s, end_s=shot.end_s,
                params={"lines": [{"text": fallback_text, "size": 100}],
                        "accent_rule": True},
            )
            continue
        # Cache the still path inside params so render_stills_shot skips
        # the regeneration call entirely.
        params = dict(shot.params)
        params["still_png"] = str(still_path)
        out[i] = Shot(
            beat_id=shot.beat_id, kind=shot.kind,
            start_s=shot.start_s, end_s=shot.end_s,
            params=params,
        )
    return out


def _build_subtitle_cues(
    brief: ReelBrief, timed_audio: TimedAudio,
) -> list[SubtitleCue]:
    """Turn TimedAudio.word_timestamps into caption cues. Falls back to
    empty when transcription was skipped."""
    if not timed_audio.word_timestamps:
        return []
    transcript = Transcript(
        text=" ".join(w.text for w in timed_audio.word_timestamps),
        words=[
            TranscribedWord(text=w.text, start_s=w.start_s, end_s=w.end_s)
            for w in timed_audio.word_timestamps
        ],
    )
    script = brief.script_text or ""
    try:
        return chunk_to_cues(transcript, timed_audio.total_duration_s,
                             script_text=script)
    except Exception as exc:
        log.warning("[orchestrator.v2] subtitle build failed: %s", exc)
        return []


def _render_and_critique(
    *,
    brief: ReelBrief, beats: list[Beat], timed_audio: TimedAudio,
    shots: list[Shot], subtitle_cues: list[SubtitleCue],
    artifact_dir: Path, reply_count: int | None,
) -> tuple[Path, Critique]:
    renders_dir = artifact_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    final_dir = artifact_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = final_dir / (
        f"day{brief.day_number:03d}.mp4" if brief.day_number > 0 else "final.mp4"
    )

    compose_shots(
        shots, timed_audio, final_mp4,
        work_dir=renders_dir,
        subtitle_cues=subtitle_cues,
        day_number=brief.day_number,
        reply_count=reply_count,
    )

    critique = run_critic(
        final_mp4=final_mp4, beats=beats, timed_audio=timed_audio,
        shots=shots, subtitle_cues=subtitle_cues,
        transcript_text=" ".join(w.text for w in timed_audio.word_timestamps) or None,
        reference_mp4=None, reference_label="",
    )
    (artifact_dir / "critique.json").write_text(
        json.dumps(critique.to_dict(), indent=2)
    )
    return final_mp4, critique


def _tier1_passed(critique: Critique) -> bool:
    return all(v for v in critique.deterministic_checks.values())


# --- retry dispatch -------------------------------------------------------


def _apply_retry_jobs(
    *,
    jobs: list[RetryJob],
    beats: list[Beat], timed_audio: TimedAudio, shots: list[Shot],
    brief: ReelBrief, artifact_dir: Path, hedra_mp4: Path | None,
    allowed_roles: list[str] | None = None,
) -> tuple[list[Beat], TimedAudio, list[Shot]]:
    """Re-run the attributed skill for each RetryJob.

    Retry semantics:
      * beat_writer   -> full re-draft (blanket; we can't "partial" a
                         writer call). All downstream skills re-run too.
      * voice_director-> delete the affected beat's WAV to force resynth
                         on next direct() pass; then re-join.
      * shot_planner  -> re-run plan() (deterministic; cheap).
      * compositor    -> no state to mutate; next render cycle re-runs.
    """
    skills_touched = {j.skill for j in jobs}

    if "beat_writer" in skills_touched:
        log.info("[orchestrator.v2] retry: re-running Beat Writer")
        beats = _run_beat_writer(brief, artifact_dir, allowed_roles=allowed_roles)
        # Everything downstream is now stale.
        timed_audio = _run_voice_director(beats, artifact_dir)
        shots = _run_shot_planner(beats, timed_audio, hedra_mp4, artifact_dir)
        return beats, timed_audio, shots

    if "voice_director" in skills_touched:
        affected = {j.beat_id for j in jobs if j.skill == "voice_director"}
        log.info("[orchestrator.v2] retry: resynth beats %s", sorted(affected))
        voice_dir_path = artifact_dir / "voice"
        for beat_id in affected:
            wav = voice_dir_path / f"{beat_id}.wav"
            if wav.exists():
                wav.unlink()
        timed_audio = _run_voice_director(beats, artifact_dir)

    if any(s in skills_touched for s in ("shot_planner", "compositor")):
        log.info("[orchestrator.v2] retry: re-planning shots")
        shots = _run_shot_planner(beats, timed_audio, hedra_mp4, artifact_dir)

    return beats, timed_audio, shots


def _persist_retries(artifact_dir: Path, attempts: dict[str, int]) -> None:
    (artifact_dir / "retries.json").write_text(
        json.dumps({"attempts_per_beat": attempts}, indent=2)
    )
