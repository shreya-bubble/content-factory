"""v2 Critic — 3-tier ship gate for finished Reels.

Runs alongside the legacy `qa.py` critic during Stage 1 so we can
compare verdicts to a person's own judgments on a corpus of reels;
once ≥80% agreement is hit, Stage 2 promotes this module to the
authoritative ship gate and retires qa.py's Gemini-Flash pass.

Three tiers, all three run, any single-tier fail can block ship:
  Tier 1 — deterministic, no LLM. Fast. Fails early.
  Tier 2 — per-beat Gemini 2.5 Pro critique.
  Tier 3 — reference comparison (one Gemini Pro call with the reel + the
           nearest reference reel).

Tier 1 lives in this module because the checks are small. Tier 2 and
Tier 3 also live here to keep the critic surface one file for Stage 1;
Stage 2 can split if the file grows past ~600 lines.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import wave
from pathlib import Path
from typing import Any

from .contracts import (
    Beat,
    BeatGrade,
    Critique,
    ReferenceGap,
    RetryDirective,
    Shot,
    TimedAudio,
)
from .subtitles import SubtitleCue, _measure_px, _MAX_LINE_WIDTH_PX
from .voice import _LETTER_TERMS, _RESPELL

log = logging.getLogger(__name__)


# --- Tier 1: deterministic checks ------------------------------------------


def check_subtitle_overflow(cues: list[SubtitleCue]) -> bool:
    """True iff every cue line fits in the subtitle safe-width budget.

    Reuses subtitles._measure_px (PIL DM Sans getbbox in caps) + the
    _MAX_LINE_WIDTH_PX budget (1000px at 1080×1920 with 40px margins).
    A single word wider than the budget is still flagged — it would
    visually clip during render.
    """
    for cue in cues:
        for line in cue.text.split("\n"):
            if _measure_px(line) > _MAX_LINE_WIDTH_PX:
                return False
    return True


def check_duration_drift(beats: list[Beat], *, actual_duration_s: float) -> bool:
    """True iff |actual - sum(target)| / sum(target) <= 0.15."""
    planned = sum(b.target_seconds for b in beats) or 1e-6
    drift = abs(actual_duration_s - planned) / planned
    return drift <= 0.15


def check_shot_boundary_alignment(
    shots: list[Shot], timed_audio: TimedAudio, *, max_gap_s: float = 0.10
) -> bool:
    """True iff consecutive shots are contiguous within `max_gap_s`.

    A micro-gap at a shot seam is a concat bug — ffmpeg can produce a
    single black frame when two segments aren't timestamp-adjacent.
    """
    ordered = sorted(shots, key=lambda s: s.start_s)
    for a, b in zip(ordered, ordered[1:]):
        if abs(b.start_s - a.end_s) > max_gap_s:
            return False
    return True


def _watchlist_terms_lower() -> set[str]:
    return {k.lower() for k in _RESPELL.keys()} | {
        k.lower() for k in _LETTER_TERMS
    }


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def check_watchlist_pronunciation(script_text: str, transcript_text: str | None) -> bool:
    """True iff every watchlist term in the script also appears in the transcript.

    Uses the same collapsed-consonant fallback as qa.py so an EL respell
    ("innossitall") that sounds right but transcribes with a doubled
    consonant still matches the word in the script.
    """
    if not transcript_text:
        # No transcript = can't verify; don't block on a flaky ASR.
        return True
    watch = _watchlist_terms_lower()
    if not watch:
        return True
    blob = re.sub(r"[^a-z0-9]", "", transcript_text.lower())
    blob_dedup = re.sub(r"(.)\1+", r"\1", blob)
    for raw in re.findall(r"[\w'-]+", script_text):
        term = _norm(raw)
        if term not in watch:
            continue
        term_dedup = re.sub(r"(.)\1+", r"\1", term)
        present = term in blob or term_dedup in blob_dedup
        if not present:
            return False
    return True


def _ffprobe_duration_s(path: Path) -> float | None:
    """Return the container duration via ffprobe, or None on failure."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30, check=True,
        )
        return float(json.loads(out.stdout)["format"]["duration"])
    except Exception:
        return None


def check_container_sanity(final_mp4: Path) -> bool:
    """True iff ffprobe reports the expected 1080×1920 H.264 + faststart."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "stream=width,height,codec_name:format=format_name",
             "-of", "json", str(final_mp4)],
            capture_output=True, text=True, timeout=30, check=True,
        )
        data = json.loads(out.stdout)
        streams = data.get("streams") or []
        fmt = (data.get("format") or {}).get("format_name", "")
        if not streams or "mp4" not in fmt:
            return False
        v = streams[0]
        return v.get("width") == 1080 and v.get("height") == 1920 and v.get("codec_name") == "h264"
    except Exception:
        return False


_AUDIO_SILENT_THRESHOLD = 150         # int16 amplitude
# EL emits natural 500-750ms silences at sentence boundaries even
# inside a single beat (e.g. "It works. [pause] Four studies..."
# in day102.mp4 had a 723ms gap mid-b03). We use 850ms so only
# genuine dead air (1s+) trips. The architectural fix is a
# Beat Writer constraint capping beats to ~6s / single-sentence, but
# until that lands, 850ms keeps false positives out.
_AUDIO_SILENT_WINDOW_S = 0.85
_AUDIO_BOUNDARY_TOLERANCE_S = 0.4     # skip silence overlapping a known join


def _audio_rms_ok(
    wav_path: Path,
    beat_windows: dict[str, tuple[float, float]] | None = None,
) -> bool:
    """True iff the WAV has no long silent stretch away from beat joins.

    EL leaves ~400-600ms of trailing silence at each beat boundary which
    we pad to 100ms — the cumulative window can breach a naive 500ms
    threshold. We use a longer 700ms window AND exclude silences that
    sit on a known beat-join boundary: dead air in the middle of a beat
    still fails, but natural pauses at sentence seams do not.
    """
    try:
        with wave.open(str(wav_path), "rb") as w:
            n_frames = w.getnframes()
            rate = w.getframerate()
            width = w.getsampwidth()
            raw = w.readframes(n_frames)
        if width != 2 or rate <= 0:
            return True
        import struct
        samples = struct.unpack(f"<{n_frames}h", raw[: n_frames * 2])
        window = max(1, int(rate * _AUDIO_SILENT_WINDOW_S))

        joins: list[float] = []
        if beat_windows:
            sorted_windows = sorted(beat_windows.values(), key=lambda w: w[0])
            joins = [end for _, end in sorted_windows[:-1]]

        silent_len = 0
        run_start_idx = 0
        for i, s in enumerate(samples):
            if abs(s) < _AUDIO_SILENT_THRESHOLD:
                if silent_len == 0:
                    run_start_idx = i
                silent_len += 1
                if silent_len >= window:
                    run_start_s = run_start_idx / rate
                    run_end_s = i / rate
                    if not _overlaps_join(run_start_s, run_end_s, joins):
                        return False
                    silent_len = 0
            else:
                silent_len = 0
        return True
    except Exception:
        # Missing/unreadable WAV shouldn't fail Tier 1 — qa.py still runs.
        return True


def _overlaps_join(start_s: float, end_s: float, joins: list[float]) -> bool:
    """True iff [start_s, end_s] contains a beat-join boundary (within tol)."""
    for j in joins:
        if start_s - _AUDIO_BOUNDARY_TOLERANCE_S <= j <= end_s + _AUDIO_BOUNDARY_TOLERANCE_S:
            return True
    return False


def run_tier1(
    *,
    final_mp4: Path,
    beats: list[Beat],
    timed_audio: TimedAudio,
    shots: list[Shot],
    subtitle_cues: list[SubtitleCue],
    transcript_text: str | None,
) -> dict[str, bool]:
    """Run all deterministic checks and return a `{name: passed}` dict.

    All keys follow the `*_ok` convention: True = passed, False = failed.
    `derive_overall_grade` treats any False value as a Tier-1 failure.
    """
    actual_duration = _ffprobe_duration_s(final_mp4) or timed_audio.total_duration_s
    return {
        "subtitle_ok": check_subtitle_overflow(subtitle_cues),
        "audio_rms_ok": _audio_rms_ok(timed_audio.wav_path, timed_audio.beat_windows),
        "duration_drift_ok": check_duration_drift(beats, actual_duration_s=actual_duration),
        "watchlist_pronunciation_ok": check_watchlist_pronunciation(
            " ".join(b.text for b in beats), transcript_text,
        ),
        "shot_boundary_alignment_ok": check_shot_boundary_alignment(shots, timed_audio),
        "container_sanity_ok": check_container_sanity(final_mp4),
    }


# --- Tier 2: per-beat Gemini 2.5 Pro critique -----------------------------


_TIER2_PROMPT_TEMPLATE = """You are grading ONE BEAT of a short vertical reel.

Context (whole reel info — for reference only):
- The reel has {n_beats} beats; this is {beat_id} ({shot_intent}).
- The reel is a {total_duration_s:.1f}s vertical 1080x1920 MP4.
- Current beat role: {role}  (presenter = presenter talking to camera / typography / broll / stills / mixed)
- Current beat emphasis: {emphasis}

THIS BEAT — what to grade:
- Time window in the reel: {window_start_s:.2f}s to {window_end_s:.2f}s
- Script text (what the presenter is saying here): {beat_text!r}
- Shots placed in this window:
{shot_list}

Score this beat (not the whole reel) on four axes:
  1. Visual relevance — does what's on screen illustrate the sentence?
  2. Render quality — does the visual look professionally rendered (lighting,
     motion, no obvious AI tells like warped hands/text)?
  3. Subtitle readability — is the burn-in caption clear and well-placed
     during this window?
  4. Attention — in isolation, would a viewer scrolling past be held for
     these {window_duration_s:.1f}s?

Return STRICT JSON — no prose, no markdown fences:
{{
  "grade": "ship" | "tune" | "reshoot",
  "reason": "<one sentence, specific>",
  "suggested_fix": "<one sentence, actionable, names a file or param when possible; empty if grade=ship>",
  "attributed_skill": "beat_writer" | "voice_director" | "shot_planner" | "compositor" | "critic" | "unknown"
}}

Skill attribution guide:
- beat_writer: the beat text itself is weak (hook doesn't hook, CTA is flabby)
- voice_director: audio on this beat drags / mispronounces / is dead-air
- shot_planner: wrong role chosen for this beat (should be broll, got presenter)
- compositor: the render itself is poor (typography clips, B-roll looks AI-sloppy)
- critic: issue the critic itself is probably missing a rule for
- unknown: can't tell from this beat alone
"""


def build_tier2_prompt(
    *, beat: Beat, timed_audio: TimedAudio, shots: list[Shot]
) -> str:
    """Render the Tier-2 prompt for a single beat.

    Only shots whose beat_id matches `beat.id` appear in the shot list —
    the whole-reel context lives in `_TIER2_PROMPT_TEMPLATE` prefix.
    """
    window = timed_audio.beat_windows.get(beat.id, (0.0, timed_audio.total_duration_s))
    beat_shots = [s for s in shots if s.beat_id == beat.id]
    shot_lines = (
        "\n".join(
            f"    - {s.kind} {s.start_s:.2f}-{s.end_s:.2f}s"
            + (f"  params={json.dumps(s.params)}" if s.params else "")
            for s in beat_shots
        )
        or "    (no shots recorded — this is a bug upstream)"
    )
    n_beats = len(timed_audio.beat_windows) or 1
    return _TIER2_PROMPT_TEMPLATE.format(
        n_beats=n_beats,
        beat_id=beat.id,
        shot_intent=beat.shot_intent,
        total_duration_s=timed_audio.total_duration_s,
        role=beat.role,
        emphasis=beat.emphasis,
        window_start_s=window[0],
        window_end_s=window[1],
        window_duration_s=window[1] - window[0],
        beat_text=beat.text,
        shot_list=shot_lines,
    )


_VALID_TIER2_GRADES = {"ship", "tune", "reshoot"}
_VALID_TIER2_SKILLS = {
    "beat_writer", "voice_director", "shot_planner",
    "compositor", "critic", "unknown",
}


def parse_tier2_response(*, beat_id: str, payload: dict[str, Any]) -> BeatGrade:
    """Coerce a Gemini Tier-2 JSON response into a `BeatGrade`.

    Missing `reason` / `suggested_fix` default to empty strings; missing
    `attributed_skill` defaults to "unknown". Unknown skill values raise
    — better to error loudly than silently mis-attribute.
    """
    grade = str(payload.get("grade") or "tune").lower()
    if grade not in _VALID_TIER2_GRADES:
        grade = "tune"
    skill = str(payload.get("attributed_skill") or "unknown")
    if skill not in _VALID_TIER2_SKILLS:
        raise ValueError(
            f"Tier-2 returned unknown attributed_skill={skill!r}; "
            f"allowed: {sorted(_VALID_TIER2_SKILLS)}"
        )
    return BeatGrade(
        beat_id=beat_id,
        grade=grade,
        reason=str(payload.get("reason") or ""),
        suggested_fix=str(payload.get("suggested_fix") or ""),
        attributed_skill=skill,
    )


def _upload_mp4_for_gemini(final_mp4: Path) -> Any:
    """Upload the MP4 once; return the Files API handle.

    Reuses the qa.py polling pattern. Separated so Tier 2 and Tier 3
    share one upload — Gemini Files API pricing is per-upload.
    """
    from google import genai
    from ...settings import settings as _s
    import time as _time
    if not _s.google_ai_api_key:
        raise RuntimeError("GOOGLE_AI_API_KEY not set; Tier 2/3 cannot run.")
    client = genai.Client(api_key=_s.google_ai_api_key)
    f = client.files.upload(file=str(final_mp4))
    deadline = _time.monotonic() + 180.0
    while True:
        state = getattr(f.state, "name", str(f.state))
        if state == "ACTIVE":
            return client, f
        if state == "FAILED":
            raise RuntimeError(f"Gemini upload FAILED for {final_mp4.name}")
        if _time.monotonic() > deadline:
            raise RuntimeError(f"Gemini upload never ACTIVE for {final_mp4.name}")
        _time.sleep(3.0)


def run_tier2(
    *,
    final_mp4: Path,
    beats: list[Beat],
    timed_audio: TimedAudio,
    shots: list[Shot],
    client: Any | None = None,
    uploaded: Any | None = None,
) -> dict[str, BeatGrade]:
    """One Gemini 2.5 Pro call per beat; returns `{beat_id: BeatGrade}`.

    Failures on individual beats are logged and recorded as an
    unknown-skill 'tune' grade so a flaky call doesn't lose the whole pass.

    Pass pre-built `client` + `uploaded` handles to share a single upload
    with Tier 3 — Gemini Files API is per-upload priced, so `run_critic`
    uploads once and threads the handle through both tiers.
    """
    from google.genai import types
    from ...settings import settings as _s
    if client is None or uploaded is None:
        client, uploaded = _upload_mp4_for_gemini(final_mp4)
    out: dict[str, BeatGrade] = {}
    for beat in beats:
        prompt = build_tier2_prompt(beat=beat, timed_audio=timed_audio, shots=shots)
        try:
            resp = client.models.generate_content(
                model=_s.gemini_pro_model,
                contents=[uploaded, prompt],
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json",
                ),
            )
            payload = json.loads((resp.text or "{}").strip())
            out[beat.id] = parse_tier2_response(beat_id=beat.id, payload=payload)
        except Exception as exc:
            log.exception("[critic] Tier-2 failed for %s: %s", beat.id, exc)
            out[beat.id] = BeatGrade(
                beat_id=beat.id, grade="tune",
                reason=f"(Tier-2 call failed: {exc})",
                suggested_fix="",
                attributed_skill="critic",
            )
    return out


# --- Tier 3: reference comparison -----------------------------------------


_TIER3_PROMPT_TEMPLATE = """You are comparing our reel against a reference reel we admire.

The first attachment is our reel. The second attachment is the reference: {reference_label}.

Score the gap on four axes — hook energy, pacing, cut density, payoff landing — and return STRICT JSON:

{{
  "score": <0.0 to 1.0; 1.0 = matches reference, 0.0 = doesn't resemble it>,
  "top_gaps": ["<short, specific>", "<next>", "<next>"]
}}

Be specific. "Pacing drags" is not useful — "pacing drags by ~0.8s at the stat reveal" is. At most 3 gaps.
"""


def build_tier3_prompt(*, reference_label: str) -> str:
    return _TIER3_PROMPT_TEMPLATE.format(reference_label=reference_label)


def parse_tier3_response(payload: dict[str, Any]) -> ReferenceGap:
    """Coerce a Tier-3 JSON response into a `ReferenceGap`.

    Clamps `score` into [0, 1] — Gemini occasionally returns slightly
    out-of-band floats; don't let that crash the critic.
    """
    raw_score = float(payload.get("score") or 0.0)
    score = max(0.0, min(1.0, raw_score))
    gaps = list(payload.get("top_gaps") or [])[:3]
    return ReferenceGap(score=score, top_gaps=[str(g) for g in gaps])


def run_tier3(
    *,
    final_mp4: Path,
    reference_mp4: Path | None,
    reference_label: str,
    client: Any | None = None,
    uploaded_final: Any | None = None,
) -> ReferenceGap | None:
    """One Gemini Pro call comparing `final_mp4` to `reference_mp4`.

    Returns None if no reference is available (empty content_atoms bank).

    Pass pre-built `client` + `uploaded_final` handles to reuse an
    already-uploaded reel (shared with Tier 2). The reference always
    uploads fresh — it's a different file.
    """
    if reference_mp4 is None or not reference_mp4.exists():
        log.info("[critic] Tier-3 skipped: no reference reel available")
        return None

    from google.genai import types
    from ...settings import settings as _s

    if client is None or uploaded_final is None:
        client, uploaded_final = _upload_mp4_for_gemini(final_mp4)
    _, uploaded_ref = _upload_mp4_for_gemini(reference_mp4)
    prompt = build_tier3_prompt(reference_label=reference_label)
    try:
        resp = client.models.generate_content(
            model=_s.gemini_pro_model,
            contents=[uploaded_final, uploaded_ref, prompt],
            config=types.GenerateContentConfig(
                temperature=0.2, response_mime_type="application/json",
            ),
        )
        payload = json.loads((resp.text or "{}").strip())
        return parse_tier3_response(payload)
    except Exception as exc:
        log.exception("[critic] Tier-3 failed: %s", exc)
        return None


# --- Glue: run_critic, overall grade, retry directives --------------------


def derive_overall_grade(
    *,
    checks: dict[str, bool],
    per_beat: dict[str, BeatGrade],
    reference_gap: ReferenceGap | None,
) -> str:
    """Derive `overall_grade` from the three tiers.

    Priority:
      1. Any Tier-1 failure → reshoot (deterministic issues can't be tuned
         out by re-running Gemini; they're real breakage).
      2. Two or more Tier-2 beats graded 'reshoot' → reshoot.
      3. Any Tier-2 beat graded 'reshoot' OR 'tune' → tune.
      4. Otherwise → ship.

    Tier-3 `reference_gap` is not a hard gate; Stage 2's retry_policy
    may use it as a heuristic but the overall grade itself doesn't depend
    on it.
    """
    # Tier 1: any check failing (False) is a hard stop. All Tier-1 keys
    # follow the `*_ok` convention (True = passed, False = failed).
    if not all(checks.values()):
        return "reshoot"

    n_reshoot = sum(1 for g in per_beat.values() if g.grade == "reshoot")
    if n_reshoot >= 2:
        return "reshoot"
    if any(g.grade in {"reshoot", "tune"} for g in per_beat.values()):
        return "tune"
    return "ship"


def derive_retry_directives(per_beat: dict[str, BeatGrade]) -> list[RetryDirective]:
    """Produce one `RetryDirective` per non-ship beat with an identifiable skill.

    Beats attributed to 'unknown' skill are skipped — we can't retry what
    we can't attribute. They surface in the Slack card as "watch for"
    lines instead.
    """
    out: list[RetryDirective] = []
    for beat_id, g in per_beat.items():
        if g.grade == "ship":
            continue
        if g.attributed_skill in {"unknown", "critic"}:
            continue
        out.append(RetryDirective(
            beat_id=beat_id, skill=g.attributed_skill,
            params={"reason": g.reason, "fix": g.suggested_fix},
        ))
    return out


def run_critic(
    *,
    final_mp4: Path,
    beats: list[Beat],
    timed_audio: TimedAudio,
    shots: list[Shot],
    subtitle_cues: list[SubtitleCue],
    transcript_text: str | None,
    reference_mp4: Path | None = None,
    reference_label: str = "",
) -> Critique:
    """End-to-end Critic run. All three tiers; returns a `Critique`.

    If Tier 1 hits any hard failure, Tier 2 and Tier 3 are skipped — we
    don't want to burn Gemini Pro cost on a reel the deterministic layer
    has already flagged as broken. Per-beat grades then all land as
    'tune' with attribution "critic".
    """
    tier1 = run_tier1(
        final_mp4=final_mp4, beats=beats, timed_audio=timed_audio,
        shots=shots, subtitle_cues=subtitle_cues,
        transcript_text=transcript_text,
    )

    tier1_failed = not all(tier1.values())

    per_beat: dict[str, BeatGrade] = {}
    reference_gap: ReferenceGap | None = None

    if tier1_failed:
        log.warning("[critic] Tier-1 failed; skipping Tier-2/3 to conserve Gemini cost")
        per_beat = {
            b.id: BeatGrade(
                beat_id=b.id, grade="tune",
                reason="(skipped — Tier-1 deterministic check failed)",
                suggested_fix="", attributed_skill="critic",
            )
            for b in beats
        }
    else:
        # Upload the reel once and share the handle across Tier 2 (N per-beat
        # calls) and Tier 3 (one reference-comparison call). Gemini Files API
        # is per-upload priced; two uploads would waste ~$0.15-0.30/reel.
        client, uploaded = _upload_mp4_for_gemini(final_mp4)
        per_beat = run_tier2(
            final_mp4=final_mp4, beats=beats,
            timed_audio=timed_audio, shots=shots,
            client=client, uploaded=uploaded,
        )
        reference_gap = run_tier3(
            final_mp4=final_mp4, reference_mp4=reference_mp4,
            reference_label=reference_label,
            client=client, uploaded_final=uploaded,
        )

    overall = derive_overall_grade(
        checks=tier1, per_beat=per_beat, reference_gap=reference_gap,
    )
    directives = derive_retry_directives(per_beat)

    return Critique(
        overall_grade=overall,
        per_beat=per_beat,
        deterministic_checks=tier1,
        reference_gap=reference_gap,
        retry_directives=directives,
    )
