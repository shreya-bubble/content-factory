"""Nova Reel B-roll generator.

Wraps Amazon Nova Reel (Bedrock async invoke) so the lane-A pipeline can
turn a `[B-ROLL: prompt]` cue into a 6-second 1280x720 MP4. We cache by
sha256(prompt) on disk so re-renders of the same packet — or accidental
duplicates across days — don't burn credits twice.

Nova Reel v1 quirks worth keeping in mind:
- Region: NOT in ap-south-1; we always talk to us-east-1 regardless of
  the rest of the stack's `BEDROCK_REGION`.
- Duration: 6s single-shot; we crop down to ~3s in compose.
- Submit-then-poll: jobs return after 2-5 min; orchestrator runs them
  concurrently with EL synth (audio is the gating dependency for cue
  timing, not for kicking off renders).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import boto3

from ...settings import settings

log = logging.getLogger(__name__)

NOVA_REEL_MODEL = "amazon.nova-reel-v1:1"
NOVA_REGION = "us-east-1"          # see module docstring
NOVA_DURATION_S = 6                # the only value Nova Reel v1 accepts
NOVA_DIMENSION = "1280x720"
NOVA_FPS = 24
POLL_INTERVAL_S = 15
POLL_TIMEOUT_S = 600               # 10 min ceiling per clip


@dataclass(frozen=True)
class BrollClip:
    """A rendered Nova Reel clip on local disk, plus its cache key."""
    prompt: str
    local_path: Path
    cache_key: str


def _cache_key(prompt: str) -> str:
    """sha256 of the normalized prompt — stable across whitespace tweaks
    so a one-character edit to a prompt doesn't invalidate the cache."""
    norm = " ".join(prompt.split()).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _cache_dir() -> Path:
    repo_root = Path(__file__).resolve().parents[4]
    d = repo_root / "state" / "reels_lane_a" / "broll_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def render_broll(prompt: str) -> BrollClip:
    """Submit a Nova Reel job and download the result.

    Idempotent on cache hit. Raises on Bedrock failure or poll timeout —
    callers swallow and skip the cue rather than failing the whole reel.
    """
    key = _cache_key(prompt)
    cached = _cache_dir() / f"{key}.mp4"
    if cached.exists() and cached.stat().st_size > 0:
        log.info("[lane_a.broll] cache hit %s -> %s", key, cached.name)
        return BrollClip(prompt=prompt, local_path=cached, cache_key=key)

    bucket = settings.reels_s3_bucket
    if not bucket:
        raise RuntimeError("REELS_S3_BUCKET not set; Nova Reel needs an S3 sink")

    s3_prefix = "broll/"
    output_s3 = f"s3://{bucket}/{s3_prefix.rstrip('/')}/"
    # Settings loads AWS creds from .env via pydantic but doesn't export
    # them to os.environ, so boto3's default credential chain misses them.
    # Pass explicitly when present; otherwise fall back to the chain (EC2
    # instance role on prod, ~/.aws/credentials locally).
    boto_kwargs = {}
    if settings.aws_access_key_id and settings.aws_secret_access_key:
        boto_kwargs = {
            "aws_access_key_id": settings.aws_access_key_id,
            "aws_secret_access_key": settings.aws_secret_access_key,
        }
    br = boto3.client("bedrock-runtime", region_name=NOVA_REGION, **boto_kwargs)
    s3 = boto3.client("s3", region_name=settings.reels_s3_region, **boto_kwargs)

    model_input = {
        "taskType": "TEXT_VIDEO",
        "textToVideoParams": {"text": prompt[:512]},
        "videoGenerationConfig": {
            "durationSeconds": NOVA_DURATION_S,
            "fps": NOVA_FPS,
            "dimension": NOVA_DIMENSION,
            # Deterministic seed -> same prompt yields the same clip
            # across re-renders. Combined with the on-disk cache this is
            # belt-and-braces: cache catches re-runs in the same env,
            # seed catches re-renders across hosts.
            "seed": int(int(key, 16) % 2_147_483_647),
        },
    }
    log.info("[lane_a.broll] submit Nova Reel: %r", prompt[:80])
    resp = br.start_async_invoke(
        modelId=NOVA_REEL_MODEL,
        modelInput=model_input,
        outputDataConfig={"s3OutputDataConfig": {"s3Uri": output_s3}},
    )
    arn = resp["invocationArn"]
    log.info("[lane_a.broll] arn=%s", arn)

    deadline = time.monotonic() + POLL_TIMEOUT_S
    while True:
        status = br.get_async_invoke(invocationArn=arn)
        st = status.get("status")
        if st == "Completed":
            break
        if st in ("Failed", "Stopped"):
            raise RuntimeError(
                f"Nova Reel job failed: {json.dumps(status, default=str)[:400]}"
            )
        if time.monotonic() > deadline:
            raise TimeoutError(f"Nova Reel job timed out: {arn}")
        time.sleep(POLL_INTERVAL_S)

    invocation_id = arn.split("/")[-1]
    s3_key = f"{s3_prefix.rstrip('/')}/{invocation_id}/output.mp4"
    log.info("[lane_a.broll] download s3://%s/%s -> %s", bucket, s3_key, cached.name)
    s3.download_file(bucket, s3_key, str(cached))
    return BrollClip(prompt=prompt, local_path=cached, cache_key=key)


def render_brolls_concurrent(prompts: list[str]) -> dict[str, BrollClip | None]:
    """Render many B-roll clips in parallel; map prompt -> clip-or-None.

    Failures are caught per-prompt so a single Bedrock hiccup doesn't
    void the rest of the reel — callers treat None as "skip this cue,
    keep the presenter on screen."
    """
    if not prompts:
        return {}
    from concurrent.futures import ThreadPoolExecutor

    out: dict[str, BrollClip | None] = {}
    # Dedup so two cues with identical prompts share one Nova call.
    unique = list(dict.fromkeys(prompts))
    with ThreadPoolExecutor(max_workers=min(4, len(unique))) as ex:
        futures = {ex.submit(render_broll, p): p for p in unique}
        for fut in futures:
            p = futures[fut]
            try:
                out[p] = fut.result()
            except Exception as exc:
                log.warning("[lane_a.broll] %r failed: %s", p[:60], exc)
                out[p] = None
    return out
