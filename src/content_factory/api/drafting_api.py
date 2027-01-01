"""FastAPI surface that wraps `drafting.draft_from_brief` for cross-service callers.

Single endpoint: `POST /draft`. Auth: `Authorization: Bearer <DRAFTING_API_SHARED_SECRET>`.
Reachable on the prod compose network only.

Run:
    uvicorn content_factory.api.drafting_api:app --host 0.0.0.0 --port 3200
"""

from __future__ import annotations

import hmac
import logging
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from ..drafting.draft_from_brief import DraftResult, draft_from_brief
from ..settings import settings

log = logging.getLogger(__name__)

app = FastAPI(title="content-factory drafting API", version="0.1.0")


class DraftRequest(BaseModel):
    handle: str = Field(..., description="e.g. linkedin_brand, x_personal, instagram_brand")
    format_key: str = Field(..., description='Calendar Format cell, e.g. "text post", "carousel"')
    template: str = Field(..., description='Structure template, e.g. "contrarian_reframe"')
    brief: str = Field(..., min_length=1, description="The user's request as a brief.")
    extra_context: str = ""
    cite: bool = True
    niche_slug: str | None = None


class DraftResponse(BaseModel):
    draft: str
    confidence: str
    handle: str
    format_key: str
    template: str
    brief: str
    voice_violations_initial: list[str]
    voice_violations_final: list[str]
    hard_strips: list[str]
    redraft_attempts: int
    citation_urls: list[str]

    @classmethod
    def from_result(cls, r: DraftResult) -> "DraftResponse":
        return cls(
            draft=r.draft,
            confidence=r.confidence,
            handle=r.handle,
            format_key=r.format_key,
            template=r.template,
            brief=r.brief,
            voice_violations_initial=r.voice_violations_initial,
            voice_violations_final=r.voice_violations_final,
            hard_strips=r.hard_strips,
            redraft_attempts=r.redraft_attempts,
            citation_urls=r.citation_urls,
        )


def require_secret(authorization: Annotated[str | None, Header()] = None) -> None:
    expected = settings.drafting_api_shared_secret
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="DRAFTING_API_SHARED_SECRET not configured on the server",
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    presented = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(presented, expected):
        raise HTTPException(status_code=401, detail="invalid bearer token")


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/draft", response_model=DraftResponse)
def draft(
    req: DraftRequest,
    _auth: Annotated[None, Depends(require_secret)] = None,
) -> DraftResponse:
    try:
        result = draft_from_brief(
            handle=req.handle,
            format_key=req.format_key,
            template=req.template,
            brief=req.brief,
            extra_context=req.extra_context,
            cite=req.cite,
            niche_slug=req.niche_slug,
        )
    except NotImplementedError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    log.info(
        "draft completed handle=%s confidence=%s redrafts=%d violations=%d citations=%d",
        result.handle,
        result.confidence,
        result.redraft_attempts,
        len(result.voice_violations_final),
        len(result.citation_urls),
    )
    return DraftResponse.from_result(result)
