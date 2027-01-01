"""Tests for the pure-function pieces of url_fetch.

Does NOT invoke yt-dlp or the network.
"""

from __future__ import annotations

from content_factory.ingestion.external.url_fetch import (
    URLFetchError,
    classify_yt_dlp_error,
    find_supported_url,
    format_card_text,
    is_supported_url,
    origin_platform_for,
)


def test_finds_instagram_reel_url_in_message_text():
    text = "loved this hook → https://www.instagram.com/reel/Cabc123XYZ/"
    assert find_supported_url(text) == "https://www.instagram.com/reel/Cabc123XYZ/"


def test_finds_youtube_shorts_url():
    text = "share this https://youtube.com/shorts/abcDEF12345"
    assert find_supported_url(text) == "https://youtube.com/shorts/abcDEF12345"


def test_finds_youtu_be_short_form():
    text = "https://youtu.be/dQw4w9WgXcQ amazing pacing"
    assert find_supported_url(text) == "https://youtu.be/dQw4w9WgXcQ"


def test_strips_slack_url_wrappers():
    # Slack often emits <https://...|display text>. Capture only the URL.
    text = "<https://www.instagram.com/reel/Cabc/|see this>"
    found = find_supported_url(text)
    assert found is not None
    assert found.startswith("https://www.instagram.com/reel/")
    assert "|" not in found


def test_returns_none_for_unsupported_url():
    assert find_supported_url("https://www.tiktok.com/@user/video/123") is None
    assert find_supported_url("loved this video, no link") is None
    assert find_supported_url("") is None


def test_is_supported_url_rejects_non_supported_hosts():
    assert is_supported_url("https://www.instagram.com/reel/X/")
    assert is_supported_url("https://m.youtube.com/watch?v=foo")
    assert is_supported_url("https://youtu.be/foo")
    assert not is_supported_url("https://www.tiktok.com/abc")
    assert not is_supported_url("not a url")
    assert not is_supported_url("")


def test_origin_platform_for_recognises_each_supported_host():
    assert origin_platform_for("https://www.instagram.com/reel/X/") == "instagram"
    assert origin_platform_for("https://youtube.com/shorts/X") == "youtube"
    assert origin_platform_for("https://youtu.be/X") == "youtube"


def test_classify_login_required():
    assert classify_yt_dlp_error(
        "ERROR: [Instagram] Cabc: Login required to access this content."
    ) == "private_or_login_required"


def test_classify_age_gated_youtube():
    assert classify_yt_dlp_error(
        "ERROR: [youtube] foo: Sign in to confirm your age."
    ) == "private_or_login_required"


def test_classify_video_unavailable():
    assert classify_yt_dlp_error(
        "ERROR: [Instagram] post may have been deleted"
    ) == "unavailable"


def test_classify_region_blocked():
    assert classify_yt_dlp_error(
        "ERROR: This video is not available in your country"
    ) == "unavailable"


def test_classify_rate_limited():
    assert classify_yt_dlp_error(
        "ERROR: [Instagram] HTTP Error 429: Too Many Requests"
    ) == "rate_limited"


def test_classify_network_timeout():
    assert classify_yt_dlp_error(
        "ERROR: unable to download video data: The read operation timed out"
    ) == "network_error"


def test_classify_unknown_falls_through():
    assert classify_yt_dlp_error(
        "ERROR: bizarre new failure mode we have never seen"
    ) == "unknown"


def test_format_card_text_known_reason():
    err = URLFetchError(reason="private_or_login_required", detail="raw")
    text = format_card_text(err)
    assert "login" in text.lower()
    assert "share the file directly" in text.lower()


def test_format_card_text_unknown_reason_surfaces_detail():
    err = URLFetchError(reason="unknown", detail="weird thing happened")
    text = format_card_text(err)
    assert "weird thing happened" in text
    assert "share the file directly" in text.lower()


def test_format_card_text_unknown_reason_truncates_long_detail():
    long_detail = "x" * 1000
    err = URLFetchError(reason="unknown", detail=long_detail)
    text = format_card_text(err)
    assert "x" * 300 in text
    assert "x" * 1000 not in text


def test_url_fetch_error_is_an_exception_we_can_raise_and_catch():
    try:
        raise URLFetchError(reason="unavailable", detail="test")
    except URLFetchError as exc:
        assert exc.reason == "unavailable"
        assert exc.detail == "test"


def test_classify_does_not_misclassify_private_network():
    # The earlier broad `"private" in msg` would have caught this and
    # called it private_or_login_required. Confirm the narrow version
    # routes it to network_error or unknown.
    result = classify_yt_dlp_error(
        "ERROR: unable to download: private network is unreachable"
    )
    assert result != "private_or_login_required"
