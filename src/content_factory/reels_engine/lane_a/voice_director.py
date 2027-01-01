"""Voice Director -- Beat[] -> TimedAudio.

Per-beat ElevenLabs synthesis. Each beat gets its own voice_settings
derived from `beat.emphasis`, its own WAV on disk under
`<artifact_dir>/voice/bNN.wav`, then we join them with a short silence
pad and record each beat's (start, end) in the joined stream.

Deterministic hook: the underlying `voice.synthesize_text` reuses EL's
pronunciation dictionary (pron for special terms, letter-spell for
acronyms), so the per-beat split doesn't regress pronunciation hygiene.

Output:
  TimedAudio(wav_path=<joined.wav>, beat_windows={bNN: (start, end)},
             total_duration_s=..., word_timestamps=[...])

`word_timestamps` is filled by AWS Transcribe on the joined WAV --
the Compositor's subtitle burn-in needs per-word cues, and the
Critic's watchlist check wants the full transcript. Transcribe failures
are swallowed (return empty list) since they shouldn't block render.
"""

from __future__ import annotations

import logging
import struct
import time
import wave
from pathlib import Path
from typing import Any

import requests

from ...settings import settings
from .contracts import Beat, TimedAudio, TranscribedWordRef
from .voice import _ensure_pron_dict, _headers, _write_pcm_as_wav

log = logging.getLogger(__name__)

API_BASE = "https://api.elevenlabs.io/v1"

# Per-emphasis EL voice_settings. Values chosen 2026-05-04 and held
# stable across Stage-0 renders; documented in spec §5.2.
_EMPHASIS_SETTINGS = {
    "high": {"stability": 0.35, "style": 0.45},
    "mid":  {"stability": 0.55, "style": 0.25},
    "low":  {"stability": 0.75, "style": 0.05},
}

# 100ms silence pad between beats. Matches the existing pipeline and
# keeps the presenter's VO from sounding sliced.
_INTER_BEAT_PAD_S = 0.10


def direct(
    beats: list[Beat],
    artifact_dir: Path,
    *,
    skip_transcribe: bool = False,
) -> TimedAudio:
    """Synthesise one WAV per beat, join them, return a TimedAudio.

    `artifact_dir` is the per-reel directory; we write to
    `<artifact_dir>/voice/bNN.wav` + `<artifact_dir>/voice/joined.wav`.
    """
    if not beats:
        raise ValueError("voice_director.direct: no beats")

    voice_id = _resolve_voice_id()
    voice_dir = artifact_dir / "voice"
    voice_dir.mkdir(parents=True, exist_ok=True)

    per_beat: list[tuple[Beat, Path, float]] = []
    for beat in beats:
        wav_path = voice_dir / f"{beat.id}.wav"
        if not (wav_path.exists() and wav_path.stat().st_size > 0):
            _synthesize_beat(beat, voice_id, wav_path)
        duration = _wav_duration(wav_path)
        per_beat.append((beat, wav_path, duration))

    joined = voice_dir / "joined.wav"
    total_s = _concat_wavs(
        [p for _, p, _ in per_beat], joined, pad_s=_INTER_BEAT_PAD_S,
    )

    # Beat windows: cumulative [cursor, cursor + beat_duration + pad),
    # clamped to total_s on the last beat (no trailing pad counted).
    windows: dict[str, tuple[float, float]] = {}
    cursor = 0.0
    for i, (beat, _wav, dur) in enumerate(per_beat):
        start = cursor
        end = cursor + dur
        if i < len(per_beat) - 1:
            end += _INTER_BEAT_PAD_S
        windows[beat.id] = (round(start, 3), round(min(end, total_s), 3))
        cursor = end

    word_timestamps: list[TranscribedWordRef] = []
    if not skip_transcribe:
        word_timestamps = _transcribe_joined(joined)

    return TimedAudio(
        wav_path=joined,
        total_duration_s=total_s,
        beat_windows=windows,
        word_timestamps=word_timestamps,
    )


# --- helpers ---------------------------------------------------------------


def _resolve_voice_id() -> str:
    voice_id = settings.elevenlabs_voice_id
    if not voice_id:
        raise RuntimeError("No voice chosen. Set ELEVENLABS_VOICE_ID in .env.")
    return voice_id


def _synthesize_beat(beat: Beat, voice_id: str, out_wav: Path) -> None:
    """Call EL once for this beat; write the result as a PCM WAV.

    Uses the emphasis-derived stability/style values; everything else
    (similarity_boost, speaker_boost, pron dict, PCM@22050) mirrors
    `voice.synthesize`.
    """
    tuning = _EMPHASIS_SETTINGS.get(beat.emphasis, _EMPHASIS_SETTINGS["mid"])
    payload: dict[str, Any] = {
        "text": beat.text,
        "model_id": settings.elevenlabs_model,
        "voice_settings": {
            **tuning,
            "similarity_boost": 0.85,
            "use_speaker_boost": True,
        },
    }
    try:
        pron_dict = _ensure_pron_dict()
        if pron_dict:
            payload["pronunciation_dictionary_locators"] = [
                {"pronunciation_dictionary_id": pron_dict[0], "version_id": pron_dict[1]}
            ]
    except Exception as exc:
        log.warning("[voice_director] pron-dict bootstrap failed: %s", exc)

    sample_rate = 22050
    params = {"output_format": f"pcm_{sample_rate}"}
    headers = {**_headers(), "Content-Type": "application/json"}
    log.info(
        "[voice_director] %s tts: emphasis=%s text=%r (%d chars)",
        beat.id, beat.emphasis, beat.text[:80], len(beat.text),
    )
    t0 = time.monotonic()
    resp = requests.post(
        f"{API_BASE}/text-to-speech/{voice_id}",
        headers=headers, params=params, json=payload, timeout=120,
    )
    resp.raise_for_status()
    _write_pcm_as_wav(resp.content, out_wav, sample_rate=sample_rate)
    log.info("[voice_director] %s wrote %s in %.1fs", beat.id, out_wav.name,
             time.monotonic() - t0)


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        frames = w.getnframes()
        rate = w.getframerate()
    return frames / rate if rate else 0.0


def _concat_wavs(inputs: list[Path], out: Path, *, pad_s: float) -> float:
    """Join PCM-encoded mono 16-bit WAVs with silence pads between them.

    All inputs must share sample rate + channels + sample width. Returns
    the joined duration in seconds.
    """
    if not inputs:
        raise ValueError("_concat_wavs: no inputs")

    # Establish canonical format from the first file.
    with wave.open(str(inputs[0]), "rb") as w:
        n_channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        framerate = w.getframerate()

    pad_frames = int(round(pad_s * framerate))
    pad_bytes = b"\x00" * (pad_frames * n_channels * sampwidth)

    joined_frames = 0
    with wave.open(str(out), "wb") as w_out:
        w_out.setnchannels(n_channels)
        w_out.setsampwidth(sampwidth)
        w_out.setframerate(framerate)
        for i, src in enumerate(inputs):
            with wave.open(str(src), "rb") as w_in:
                if (w_in.getnchannels() != n_channels
                        or w_in.getsampwidth() != sampwidth
                        or w_in.getframerate() != framerate):
                    raise ValueError(
                        f"wav format mismatch at {src}: "
                        f"{w_in.getnchannels()}ch {w_in.getsampwidth()}B "
                        f"{w_in.getframerate()}Hz"
                    )
                frames = w_in.getnframes()
                w_out.writeframes(w_in.readframes(frames))
                joined_frames += frames
            if i < len(inputs) - 1 and pad_frames:
                w_out.writeframes(pad_bytes)
                joined_frames += pad_frames
    return joined_frames / framerate


def _transcribe_joined(wav: Path) -> list[TranscribedWordRef]:
    """Word-timed transcript of the joined WAV. Failures return []."""
    try:
        from .transcribe import transcribe_audio
        t = transcribe_audio(wav)
        return [
            TranscribedWordRef(text=w.text, start_s=w.start_s, end_s=w.end_s)
            for w in t.words
        ]
    except Exception as exc:
        log.warning("[voice_director] transcribe failed (non-fatal): %s", exc)
        return []
