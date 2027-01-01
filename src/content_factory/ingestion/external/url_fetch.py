"""Public-URL fetch for Instagram and YouTube reels.

Used by the reference-reels poller when a Slack message carries a
supported URL instead of a file attachment. Wraps `yt-dlp`'s Python
API. Raises `URLFetchError(reason, detail)` on any failure with a
small fixed reason vocabulary so the Slack card can show a clean,
human-readable explanation.

v1 supports Instagram and YouTube only. Adding TikTok/X is a one-line
config change to SUPPORTED_HOST_SUFFIXES.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Hostnames we accept. Match by suffix so subdomains (m., www.) and
# the youtu.be shortener all work.
SUPPORTED_HOST_SUFFIXES: tuple[str, ...] = (
    "instagram.com",
    "youtube.com",
    "youtu.be",
)

# Reason vocabulary — keep small. Anything not classifiable becomes "unknown"
# with the raw exception text exposed for transparency.
REASON_CODES: tuple[str, ...] = (
    "private_or_login_required",
    "unavailable",
    "rate_limited",
    "unsupported_url",
    "network_error",
    "unknown",
)

# Slack-card text per reason. Each ends with a clear next-step for the user.
_REASON_MESSAGES: dict[str, str] = {
    "private_or_login_required": (
        "This post requires login (private account or age-restricted). "
        "Download the video and share the file directly in this thread instead."
    ),
    "unavailable": (
        "Video is unavailable (deleted, private, or region-blocked). "
        "Download the video and share the file directly in this thread instead."
    ),
    "rate_limited": (
        "Instagram/YouTube rate-limited the fetch. "
        "Try again in a few minutes, or download the video and share the file directly."
    ),
    "unsupported_url": (
        "URL not supported. v1 accepts Instagram and YouTube only. "
        "Download the video and share the file directly in this thread instead."
    ),
    "network_error": (
        "Network error reaching the host. Try again in a few minutes."
    ),
    # `unknown` formatted at runtime to include the raw detail.
}

# Reasons that are NOT worth retrying — re-paste a different URL or share
# the file directly. The poller uses this to pick between the SKIPPED
# (terminal) and ERRORED (retryable) card states.
TERMINAL_REASONS: frozenset[str] = frozenset({
    "private_or_login_required",
    "unavailable",
    "unsupported_url",
})


@dataclass(frozen=True)
class URLFetchError(Exception):
    """Structured fetch failure. `reason` is one of REASON_CODES;
    `detail` is the raw underlying message, truncated for display."""
    reason: str
    detail: str

    def __str__(self) -> str:
        return f"{self.reason}: {self.detail}"


_URL_PATTERN = re.compile(
    r"(?:<)?(https?://(?:[a-zA-Z0-9-]+\.)*"
    r"(?:instagram\.com|youtube\.com|youtu\.be)"
    r"/[^\s>|]+)",
    re.IGNORECASE,
)


def find_supported_url(text: str) -> str | None:
    """Scan free text for the first supported URL. None if none.

    Slack often wraps URLs in <…> or <…|display>. We strip both forms.
    """
    if not text:
        return None
    m = _URL_PATTERN.search(text)
    if not m:
        return None
    return m.group(1)


def classify_yt_dlp_error(message: str) -> str:
    """Map a yt-dlp exception message string to a reason code.

    Heuristic — yt-dlp's error messages aren't structured. When in doubt,
    return 'unknown' (the caller will surface the raw text).
    """
    msg = message.lower()

    # Login walls (Instagram private accounts, age-gates on YouTube)
    if (
        "login required" in msg
        or "sign in to confirm" in msg
        or "private video" in msg
        or "private account" in msg
    ):
        return "private_or_login_required"

    # Genuine unavailability
    if (
        "video unavailable" in msg
        or "post may have been deleted" in msg
        or "this video is no longer available" in msg
        or "removed" in msg
        or "not available in your country" in msg
    ):
        return "unavailable"

    # Rate limits. Different platforms phrase it differently.
    if "429" in msg or "rate limit" in msg or "too many requests" in msg:
        return "rate_limited"

    # Network-side failures
    if (
        "name or service not known" in msg
        or "connection reset" in msg
        or "timed out" in msg
        or "network is unreachable" in msg
    ):
        return "network_error"

    return "unknown"


def format_card_text(error: URLFetchError) -> str:
    """Render the bot-card body for a URLFetchError."""
    base = _REASON_MESSAGES.get(error.reason)
    if base:
        return base
    # `unknown` — surface the raw detail so the user knows what happened.
    truncated = (error.detail or "(no detail)")[:300]
    return (
        f"Couldn't fetch this URL. Underlying error:\n"
        f"```\n{truncated}\n```\n"
        f"Download the video and share the file directly in this thread instead."
    )


def is_supported_url(url: str) -> bool:
    """True if the URL's host ends with one of SUPPORTED_HOST_SUFFIXES."""
    if not url:
        return False
    # crude — extract host without parsing query/fragment
    host_match = re.search(r"^https?://([^/?#]+)", url, re.IGNORECASE)
    if not host_match:
        return False
    host = host_match.group(1).lower()
    return any(host.endswith(suffix) for suffix in SUPPORTED_HOST_SUFFIXES)


def fetch_to_local(url: str, dest_dir: Path) -> Path:
    """Download `url` to a local mp4 in `dest_dir`. Single attempt.

    Raises URLFetchError on any failure.
    """
    if not is_supported_url(url):
        raise URLFetchError(reason="unsupported_url", detail=url)

    # Lazy import: yt-dlp is heavy and we don't want to pay the import
    # cost on poller cycles that don't see a URL drop.
    import yt_dlp  # type: ignore[import-untyped]

    out_template = str(dest_dir / "%(id)s.%(ext)s")
    options: dict[str, Any] = {
        "outtmpl": out_template,
        "format": "mp4/bestvideo*+bestaudio/best",
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        # Don't write info JSON / metadata files alongside the mp4 —
        # we only want the video.
        "writeinfojson": False,
        "writethumbnail": False,
        # Slightly-friendlier UA. yt-dlp's default works most of the time
        # but Instagram in particular sometimes targets it.
        "http_headers": {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/126.0 Safari/537.36"
            ),
        },
        # Don't follow embedded ads / playlist expansions.
        "noplaylist": True,
    }

    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as exc:  # type: ignore[attr-defined]
        raise URLFetchError(
            reason=classify_yt_dlp_error(str(exc)),
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise URLFetchError(reason="unknown", detail=str(exc)) from exc

    # Resolve the file yt-dlp actually wrote.
    if info is None:
        raise URLFetchError(
            reason="unknown",
            detail="yt-dlp returned no info dict (download likely failed silently)",
        )

    # `extract_info` with `download=True` returns the metadata dict whose
    # `requested_downloads[0].filepath` is the absolute path. Fall back to
    # filename templating if the field isn't present (older yt-dlp).
    requested = info.get("requested_downloads") or []
    if requested and requested[0].get("filepath"):
        return Path(requested[0]["filepath"])
    if info.get("filepath"):
        return Path(info["filepath"])
    # Last-resort: scan the dest dir for any new mp4.
    files = sorted(dest_dir.glob("*.mp4"))
    if files:
        return files[-1]
    raise URLFetchError(
        reason="unknown",
        detail="yt-dlp completed but no output file was found",
    )


def origin_platform_for(url: str) -> str:
    """Return 'instagram' | 'youtube' for a supported URL. Raises if neither."""
    host_match = re.search(r"^https?://([^/?#]+)", url, re.IGNORECASE)
    if not host_match:
        raise ValueError(f"unrecognised URL host: {url}")
    host = host_match.group(1).lower()
    if host.endswith("instagram.com"):
        return "instagram"
    if host.endswith("youtube.com") or host.endswith("youtu.be"):
        return "youtube"
    raise ValueError(f"unrecognised URL host: {host}")
