"""AWS Transcribe wrapper — blind ASR over a local WAV.

Used as the source of truth for two things:

  1. Full-coverage subtitles. Word-level timestamps drive the drawtext
     subtitle layer in `compose.py`, so every word the presenter speaks gets burned
     into the screen at the right beat.

  2. Pronunciation check. Multimodal LLMs (Gemini, Claude) auto-correct
     mangled phonetics back to the expected English word during their
     internal ASR step, so they can't reliably flag mispronounced special
     terms — they "hear" what the script says, not what the audio
     actually says. AWS Transcribe is a pure ASR model with no script
     prior, so when the voice synth says "in-uh-SIGH-tol" the transcript
     reflects that, and a downstream string diff against the expected
     script flags the divergence.

We deliberately picked AWS Transcribe (not Whisper API) because:
  - We have AWS credits (project_aws_credits.md), no new key to provision.
  - The S3 bucket and explicit boto3 cred-passing pattern are already
    proven in `broll.py`, so this slots in cleanly.

Trade-off: Transcribe is async (submit -> poll -> read). Wall-clock
overhead is typically 30-90s for a 30s clip; the pipeline kicks the job
off in parallel with the Hedra render so it almost always lands first.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3
import requests

from ...settings import settings

log = logging.getLogger(__name__)

# Transcribe is region-pinned. ap-south-1 (Mumbai) supports Standard
# transcription; we match the bucket region so the job's S3 reads stay
# in-region.
TRANSCRIBE_REGION = "ap-south-1"

# Polling. Most ~30s WAVs finish in 30-60s; we cap at 5 minutes to fail
# the render rather than hang the pipeline if Transcribe is degraded.
_POLL_INTERVAL_S = 5.0
_TIMEOUT_S = 300.0

_INPUT_PREFIX = "transcribe/input/"
_OUTPUT_PREFIX = "transcribe/output/"


@dataclass(frozen=True)
class TranscribedWord:
    """One word from Transcribe, with its time anchor in the audio."""
    text: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class Transcript:
    """Full transcript: the joined text plus word-level timing."""
    text: str
    words: list[TranscribedWord]


def _boto_kwargs() -> dict[str, str]:
    """Match `broll.py` — pydantic-loaded creds don't make it to the boto
    default chain, so pass them in explicitly."""
    if settings.aws_access_key_id and settings.aws_secret_access_key:
        return {
            "aws_access_key_id": settings.aws_access_key_id,
            "aws_secret_access_key": settings.aws_secret_access_key,
        }
    return {}


def _upload_audio(audio: Path) -> str:
    """Upload the WAV to S3, return the s3:// URI for the Transcribe job."""
    s3 = boto3.client("s3", region_name=TRANSCRIBE_REGION, **_boto_kwargs())
    key = f"{_INPUT_PREFIX}{uuid.uuid4().hex}{audio.suffix}"
    s3.upload_file(str(audio), settings.reels_s3_bucket, key)
    return f"s3://{settings.reels_s3_bucket}/{key}"


def _start_job(s3_uri: str, job_name: str, language_code: str) -> dict[str, Any]:
    transcribe = boto3.client(
        "transcribe", region_name=TRANSCRIBE_REGION, **_boto_kwargs(),
    )
    return transcribe.start_transcription_job(
        TranscriptionJobName=job_name,
        Media={"MediaFileUri": s3_uri},
        MediaFormat="wav",
        LanguageCode=language_code,
        OutputBucketName=settings.reels_s3_bucket,
        OutputKey=f"{_OUTPUT_PREFIX}{job_name}.json",
        Settings={
            # Word-level timestamps are the default, but we ask for them
            # explicitly so anyone reading this knows we depend on them.
            "ShowSpeakerLabels": False,
        },
    )


def _wait(job_name: str) -> str:
    """Poll until the job completes; return the transcript-JSON S3 URI.

    Raises if the job fails or doesn't complete in `_TIMEOUT_S`.
    """
    transcribe = boto3.client(
        "transcribe", region_name=TRANSCRIBE_REGION, **_boto_kwargs(),
    )
    deadline = time.monotonic() + _TIMEOUT_S
    while True:
        resp = transcribe.get_transcription_job(TranscriptionJobName=job_name)
        job = resp["TranscriptionJob"]
        status = job["TranscriptionJobStatus"]
        if status == "COMPLETED":
            return job["Transcript"]["TranscriptFileUri"]
        if status == "FAILED":
            reason = job.get("FailureReason", "(no reason)")
            raise RuntimeError(f"Transcribe job {job_name} FAILED: {reason}")
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"Transcribe job {job_name} did not complete in {_TIMEOUT_S}s "
                f"(last status={status})"
            )
        time.sleep(_POLL_INTERVAL_S)


def _download_transcript(uri: str) -> dict[str, Any]:
    """Transcribe returns the transcript URI in three possible shapes:

      - `s3://bucket/key`                       (some AWS responses)
      - `https://s3.<region>.amazonaws.com/bucket/key`   (path-style)
      - `https://bucket.s3.<region>.amazonaws.com/key`   (vhost-style)
      - a true presigned URL with signature query params (no auth needed)

    The path-style and vhost-style URLs that AWS returns when we
    specify `OutputBucketName` are NOT presigned — bare GETs against
    them 403 because the bucket is private. We detect those and route
    through boto3 so SigV4 auth is applied.
    """
    if uri.startswith("s3://"):
        bucket, _, key = uri[len("s3://"):].partition("/")
        return _s3_get_json(bucket, key)

    # Presigned URLs include query-string credentials/signature.
    if "?" in uri and "X-Amz-Signature" in uri:
        r = requests.get(uri, timeout=30)
        r.raise_for_status()
        return r.json()

    # Plain S3 HTTPS URL — needs auth. Extract bucket + key for boto3.
    bucket, key = _split_s3_https(uri)
    return _s3_get_json(bucket, key)


def _s3_get_json(bucket: str, key: str) -> dict[str, Any]:
    s3 = boto3.client("s3", region_name=TRANSCRIBE_REGION, **_boto_kwargs())
    obj = s3.get_object(Bucket=bucket, Key=key)
    return json.loads(obj["Body"].read())


def _split_s3_https(uri: str) -> tuple[str, str]:
    """Parse `https://...s3...amazonaws.com/...` into (bucket, key).

    Path-style:  `https://s3.<region>.amazonaws.com/<bucket>/<key>`
    Vhost-style: `https://<bucket>.s3.<region>.amazonaws.com/<key>`
    """
    from urllib.parse import urlparse

    p = urlparse(uri)
    host = p.netloc
    path = p.path.lstrip("/")
    if host.startswith("s3.") or host.startswith("s3-"):
        bucket, _, key = path.partition("/")
        return bucket, key
    bucket = host.split(".s3", 1)[0]
    return bucket, path


def _parse(payload: dict[str, Any]) -> Transcript:
    """Convert Transcribe's JSON shape into a flat word-timed transcript.

    Items come back as either `pronunciation` (a word) or `punctuation`.
    We keep only pronunciations for the timing array, but reconstruct the
    full text using punctuation too so the joined string reads naturally
    for diffs / display.
    """
    results = payload.get("results", {})
    transcripts = results.get("transcripts") or [{}]
    text = transcripts[0].get("transcript", "").strip()

    words: list[TranscribedWord] = []
    for item in results.get("items", []):
        if item.get("type") != "pronunciation":
            continue
        alts = item.get("alternatives") or []
        if not alts:
            continue
        try:
            words.append(TranscribedWord(
                text=alts[0].get("content", ""),
                start_s=float(item.get("start_time", "0")),
                end_s=float(item.get("end_time", "0")),
            ))
        except (TypeError, ValueError):
            continue
    return Transcript(text=text, words=words)


def transcribe_audio(audio: Path, *, language_code: str = "en-IN") -> Transcript:
    """Run a Transcribe job over `audio`, return the parsed transcript.

    Job name is timestamp + uuid suffix so concurrent renders don't
    collide. We do NOT clean up the input or output S3 objects — the
    bucket already has a lifecycle policy on the rest of the prefix and
    the transcripts are small.
    """
    if not audio.exists():
        raise FileNotFoundError(f"audio not found: {audio}")

    job_name = f"content-factory-tts-{int(time.time())}-{uuid.uuid4().hex[:8]}"
    log.info("[lane_a.transcribe] uploading %s", audio.name)
    s3_uri = _upload_audio(audio)

    log.info("[lane_a.transcribe] start job=%s", job_name)
    _start_job(s3_uri, job_name, language_code)

    log.info("[lane_a.transcribe] polling for completion (timeout=%ds)", int(_TIMEOUT_S))
    out_uri = _wait(job_name)

    log.info("[lane_a.transcribe] downloading transcript")
    payload = _download_transcript(out_uri)
    parsed = _parse(payload)
    log.info(
        "[lane_a.transcribe] done: %d words, %d chars",
        len(parsed.words), len(parsed.text),
    )
    return parsed


# Alias used by ingestion.media.transcribe — same function, shorter name.
transcribe = transcribe_audio
