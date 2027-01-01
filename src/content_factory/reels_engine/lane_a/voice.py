"""ElevenLabs voice clone + TTS.

Two flows:

  clone_voice() — one-shot setup. Trains an Instant Voice Clone on your own
    recordings and returns the voice_id to put in ELEVENLABS_VOICE_ID. Only
    clone the voice of someone who has agreed to it.

  synthesize(brief) — daily flow. Calls TTS against the cloned voice_id
    with `brief.script_text`, returns a path to the resulting WAV.

We deliberately don't auto-create a fresh clone every render — voice_id
stability matters for character consistency across days, same way the
Banana reference image matters for face consistency.

Pronunciation control runs through an ElevenLabs *pronunciation
dictionary* (server-side resource), not inline SSML phoneme tags. The
inline path was tried first (2026-05-04 morning) and failed silently:
`eleven_multilingual_v2` strips `<phoneme>` tags AND their inner content,
so tagged words went un-spoken. Pronunciation dictionaries work across
all models, preserve our locked multilingual_v2 voice tuning, and only
upload once — see `_ensure_pron_dict()` for the bootstrap.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import requests

from ... import brand
from ...settings import settings
from .brief import ReelBrief

log = logging.getLogger(__name__)

API_BASE = "https://api.elevenlabs.io/v1"

# Words the voice gets wrong live in config/brand.yaml:
#   pronunciations — word -> the way it sounds, as one joined word
#   spell_out      — said letter by letter
# ElevenLabs reads plain-English respellings more reliably than IPA.
_RESPELL: dict[str, str] = brand.pronunciations()
_LETTER_TERMS: list[str] = brand.spell_out()

_PRON_DICT_NAME = "content_factory_terms"
_PRON_DICT_CACHE = (
    Path(__file__).resolve().parents[4] / "state" / "elevenlabs_pron_dict.json"
)


def _build_dict_rules() -> list[dict[str, str]]:
    """Materialise `_RESPELL` + `_LETTER_TERMS` as ElevenLabs
    pronunciation-dictionary rules.

    All rules are `alias` (text -> text). EL handles English-respell
    aliases consistently across models; the IPA `phoneme` path was
    tried 2026-05-04 morning and failed silently on multilingual_v2.

    Two flavours:
      - Word-form terms (`_RESPELL`) -> spaced
        English respelling that the EL voice's English pipeline reads
        correctly.
      - Letter-spell acronyms (`_LETTER_TERMS`) -> single-letter
        alias separated by spaces: `"FAQ" -> "F A Q"`.
    """
    rules: list[dict[str, str]] = []
    for term, alias in _RESPELL.items():
        rules.append({
            "type": "alias",
            "string_to_replace": term,
            "alias": alias,
        })
    for term in _LETTER_TERMS:
        rules.append({
            "type": "alias",
            "string_to_replace": term,
            "alias": " ".join(term),
        })
    return rules


def _ensure_pron_dict() -> tuple[str, str] | None:
    """None if brand.yaml lists no words. Otherwise return `(dict_id, version_id)`, creating the EL dictionary if needed.

    Idempotent across runs via a small JSON cache at
    `state/elevenlabs_pron_dict.json`. Re-uploads when the rule set
    changes (we hash the current rules and compare). On first run, posts
    the dictionary to EL and persists the returned id + version id.
    """
    import hashlib
    import json as _json

    rules = _build_dict_rules()
    if not rules:
        return None
    rules_hash = hashlib.sha256(
        _json.dumps(rules, sort_keys=True).encode()
    ).hexdigest()[:16]

    if _PRON_DICT_CACHE.exists():
        try:
            cached = _json.loads(_PRON_DICT_CACHE.read_text())
            if (
                cached.get("rules_hash") == rules_hash
                and cached.get("dict_id")
                and cached.get("version_id")
            ):
                return cached["dict_id"], cached["version_id"]
            log.info(
                "[lane_a.voice] pron-dict cache stale (rules changed); re-uploading"
            )
        except Exception:
            log.warning("[lane_a.voice] pron-dict cache unreadable; re-uploading")

    log.info("[lane_a.voice] uploading pronunciation dictionary (%d rules)", len(rules))
    headers = {**_headers(), "Content-Type": "application/json"}
    resp = requests.post(
        f"{API_BASE}/pronunciation-dictionaries/add-from-rules",
        headers=headers,
        json={
            "name": _PRON_DICT_NAME,
            "description": (
                "Brand pronunciation overrides "
                "(IPA phonemes + letter-spell aliases). Auto-managed by "
                "reels_engine.lane_a.voice."
            ),
            "rules": rules,
        },
        timeout=60,
    )
    resp.raise_for_status()
    body = resp.json()
    dict_id = body.get("id") or body.get("pronunciation_dictionary_id")
    version_id = body.get("version_id")
    if not dict_id or not version_id:
        raise RuntimeError(
            f"EL pronunciation-dict upload returned no id/version: {body}"
        )

    _PRON_DICT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    _PRON_DICT_CACHE.write_text(
        _json.dumps(
            {"dict_id": dict_id, "version_id": version_id, "rules_hash": rules_hash},
            indent=2,
        )
    )
    log.info(
        "[lane_a.voice] uploaded pron-dict id=%s version=%s",
        dict_id, version_id,
    )
    return dict_id, version_id


def _apply_phonetic_respell(text: str) -> str:
    """No-op preserved for back-compat with smoke harnesses that still
    call this directly. Pronunciation control now lives server-side via
    the pronunciation dictionary attached on the TTS request."""
    return text


def _headers() -> dict[str, str]:
    if not settings.elevenlabs_api_key:
        raise RuntimeError("ELEVENLABS_API_KEY not set; voice synthesis impossible.")
    return {"xi-api-key": settings.elevenlabs_api_key}


def clone_voice(
    samples: list[Path],
    *,
    name: str = "Presenter",
    description: str = "On-camera presenter.",
) -> str:
    """Submit Instant Voice Clone training; return the new voice_id.

    Put the returned id into .env as ELEVENLABS_VOICE_ID so it is used for
    every video.
    """
    files = []
    for p in samples:
        if not p.exists():
            raise FileNotFoundError(f"voice sample missing: {p}")
        files.append(("files", (p.name, p.read_bytes(), "audio/wav")))

    data = {"name": name, "description": description}
    log.info("[lane_a.voice] cloning from %d sample(s)", len(samples))
    t0 = time.monotonic()
    resp = requests.post(
        f"{API_BASE}/voices/add",
        headers=_headers(),
        data=data,
        files=files,
        timeout=120,
    )
    resp.raise_for_status()
    voice_id = resp.json().get("voice_id")
    if not voice_id:
        raise RuntimeError(f"EL clone returned no voice_id: {resp.text[:300]}")
    log.info("[lane_a.voice] cloned in %.1fs: voice_id=%s", time.monotonic() - t0, voice_id)
    return voice_id


def synthesize(brief: ReelBrief) -> Path:
    """Generate the spoken WAV for `brief.script_text`."""
    voice_id = settings.elevenlabs_voice_id
    if not voice_id:
        raise RuntimeError("No voice chosen. Set ELEVENLABS_VOICE_ID in .env.")

    out_dir = brief.output_dir / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"day{brief.day_number:03d}.wav"
    if target.exists() and target.stat().st_size > 0:
        log.info("[lane_a.voice] skip (exists): %s", target.name)
        return target

    spoken_text = brief.script_text
    payload: dict[str, Any] = {
        "text": spoken_text,
        "model_id": settings.elevenlabs_model,
        # Calm, with a little expression. Higher stability sounds flat, higher
        # style sounds over-acted.
        "voice_settings": {
            "stability": 0.70,
            "similarity_boost": 0.85,
            "style": 0.05,
            "use_speaker_boost": True,
        },
    }
    # Attach the pronunciation dictionary, if there is one. A failure here is
    # not fatal: the voice falls back to its own pronunciation.
    try:
        pron_dict = _ensure_pron_dict()
        if pron_dict:
            payload["pronunciation_dictionary_locators"] = [
                {"pronunciation_dictionary_id": pron_dict[0], "version_id": pron_dict[1]}
            ]
            log.info("[lane_a.voice] attached pron-dict %s/%s", *pron_dict)
    except Exception as exc:
        log.warning("[lane_a.voice] pron-dict bootstrap failed; synthesising without: %s", exc)
    # `output_format` is a QUERY param on this endpoint; passing it in the
    # JSON body is silently ignored, and ElevenLabs falls back to MP3 —
    # which we'd then wrap in a WAV header below, producing an 8-second
    # garbage file. PCM 22.05kHz keeps the response decoded as raw int16
    # samples so our wrapper produces a real WAV.
    sample_rate = 22050
    params = {"output_format": f"pcm_{sample_rate}"}
    headers = {**_headers(), "Content-Type": "application/json"}
    log.info(
        "[lane_a.voice] tts: voice=%s text=%r (%d chars)",
        voice_id, spoken_text[:80], len(spoken_text),
    )
    t0 = time.monotonic()
    resp = requests.post(
        f"{API_BASE}/text-to-speech/{voice_id}",
        headers=headers,
        params=params,
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()

    # Raw PCM 22.05kHz, 16-bit, mono — wrap in a WAV header so downstream
    # tools (Python `wave`, Wav2Lip, ffmpeg) can read it without knowing
    # the sample rate out-of-band.
    _write_pcm_as_wav(resp.content, target, sample_rate=sample_rate)
    log.info("[lane_a.voice] wrote %s in %.1fs", target.name, time.monotonic() - t0)
    return target


def _write_pcm_as_wav(pcm: bytes, target: Path, *, sample_rate: int) -> None:
    """Wrap raw 16-bit mono PCM in a minimal WAV header."""
    import struct

    n_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * n_channels * bits_per_sample // 8
    block_align = n_channels * bits_per_sample // 8
    data_size = len(pcm)
    header = b"RIFF" + struct.pack("<I", 36 + data_size) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 1, n_channels, sample_rate,
                                     byte_rate, block_align, bits_per_sample)
    header += b"data" + struct.pack("<I", data_size)
    target.write_bytes(header + pcm)
