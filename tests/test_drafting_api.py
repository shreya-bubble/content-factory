"""Tests for the FastAPI drafting bridge.

We mock `draft_from_brief` so these don't hit Bedrock or the crawler.
The point is to lock down auth, schema, and error handling.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from content_factory.api.drafting_api import app
from content_factory.drafting.draft_from_brief import DraftResult


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(
        "content_factory.api.drafting_api.settings.drafting_api_shared_secret",
        "test-secret",
    )
    return TestClient(app)


@pytest.fixture
def fake_result() -> DraftResult:
    return DraftResult(
        draft="A draft body.",
        handle="linkedin_brand",
        format_key="text post",
        template="contrarian_reframe",
        brief="Talk about sourdough.",
        voice_violations_initial=[],
        voice_violations_final=[],
        hard_strips=[],
        redraft_attempts=0,
        confidence="high",
        citation_urls=["https://pubmed.ncbi.nlm.nih.gov/abc"],
    )


def test_healthz(client: TestClient) -> None:
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_draft_requires_auth(client: TestClient) -> None:
    r = client.post(
        "/draft",
        json={
            "handle": "linkedin_brand",
            "format_key": "text post",
            "template": "contrarian_reframe",
            "brief": "Talk about sourdough.",
        },
    )
    assert r.status_code == 401


def test_draft_rejects_bad_token(client: TestClient) -> None:
    r = client.post(
        "/draft",
        headers={"Authorization": "Bearer wrong"},
        json={
            "handle": "linkedin_brand",
            "format_key": "text post",
            "template": "contrarian_reframe",
            "brief": "Talk about sourdough.",
        },
    )
    assert r.status_code == 401


def test_draft_happy_path(client: TestClient, fake_result: DraftResult) -> None:
    with patch(
        "content_factory.api.drafting_api.draft_from_brief",
        return_value=fake_result,
    ) as mock:
        r = client.post(
            "/draft",
            headers={"Authorization": "Bearer test-secret"},
            json={
                "handle": "linkedin_brand",
                "format_key": "text post",
                "template": "contrarian_reframe",
                "brief": "Talk about sourdough.",
                "extra_context": "We launched yesterday.",
                "cite": True,
            },
        )

    assert r.status_code == 200
    body = r.json()
    assert body["draft"] == "A draft body."
    assert body["confidence"] == "high"
    assert body["handle"] == "linkedin_brand"
    assert body["citation_urls"] == ["https://pubmed.ncbi.nlm.nih.gov/abc"]
    assert body["redraft_attempts"] == 0

    mock.assert_called_once()
    kwargs = mock.call_args.kwargs
    assert kwargs["handle"] == "linkedin_brand"
    assert kwargs["brief"] == "Talk about sourdough."
    assert kwargs["extra_context"] == "We launched yesterday."
    assert kwargs["cite"] is True


def test_draft_returns_400_for_unknown_handle(client: TestClient) -> None:
    with patch(
        "content_factory.api.drafting_api.draft_from_brief",
        side_effect=NotImplementedError("No config for handle 'nope_handle'"),
    ):
        r = client.post(
            "/draft",
            headers={"Authorization": "Bearer test-secret"},
            json={
                "handle": "nope_handle",
                "format_key": "text post",
                "template": "contrarian_reframe",
                "brief": "Anything.",
            },
        )
    assert r.status_code == 400
    assert "nope_handle" in r.json()["detail"]


def test_draft_validates_required_fields(client: TestClient) -> None:
    r = client.post(
        "/draft",
        headers={"Authorization": "Bearer test-secret"},
        json={"handle": "linkedin_brand"},
    )
    assert r.status_code == 422


def test_503_when_secret_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "content_factory.api.drafting_api.settings.drafting_api_shared_secret",
        "",
    )
    client = TestClient(app)
    r = client.post(
        "/draft",
        headers={"Authorization": "Bearer anything"},
        json={
            "handle": "linkedin_brand",
            "format_key": "text post",
            "template": "contrarian_reframe",
            "brief": "Anything.",
        },
    )
    assert r.status_code == 503
