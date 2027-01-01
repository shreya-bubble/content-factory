"""HTTP client for an optional research-paper crawler.

Read-only consumer of the API at CRAWLER_BASE_URL.
Two consumer modes:

  1. Batch (daily): pull approved + extracted papers as ContentAtom rows of
     `source_tier='external_research'`; pull the latest knowledge doc as a
     macro-brief atom keyed by `knowledge_id`.
  2. Draft-time: drafting modules call `search()` for each factual claim
     and take the top 3-5 hits for inline citations.

Auth: `X-API-Key: $CRAWLER_API_KEY`. Niche slugs are arbitrary,
do NOT hardcode — call `list_niches()` at startup or per-batch.

Retry policy:
  - 401 / 404 / 422  → no retry, bubble up as `CrawlerClientError`.
  - 429 / 502 / 503  → retry with exponential backoff up to 4 attempts.
  - Network / timeout → retry up to 4 attempts.

Schemas mirror the FastAPI Pydantic models. We keep them dataclass-typed
locally so type-checking flags drift if the server contract changes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal

import httpx

from ...settings import settings

DEFAULT_TIMEOUT = 30.0
RETRY_STATUSES = {429, 502, 503}
NO_RETRY_STATUSES = {401, 404, 422}
MAX_RETRIES = 4
INITIAL_BACKOFF_S = 0.5

SearchMode = Literal["semantic", "keyword", "hybrid"]
ExtractionState = Literal["metadata_only", "queued", "extracted", "failed"]


class CrawlerClientError(RuntimeError):
    """Raised on 4xx (other than retryable) or after exhausted retries."""

    def __init__(self, status: int | None, body: str, *, url: str = "") -> None:
        super().__init__(f"crawler {status} on {url}: {body[:200]}")
        self.status = status
        self.body = body
        self.url = url


# ──────────────────────────────────────────────────────────────────────
# DTOs (kept thin, mirror crawler/src/api/routers/*.py response models)
# ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Niche:
    id: int
    slug: str
    name: str
    description: str
    schema_version: int
    embedding_model: str
    extraction_schema: dict[str, Any]
    openalex_topic_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Paper:
    id: int
    niche_id: int
    title: str
    abstract: str | None
    doi: str | None
    pubmed_id: str | None
    url: str
    pdf_url: str | None
    relevance_score: float | None
    extraction_state: ExtractionState
    extraction_error: str | None
    mesh_terms: list[str]
    published_at: str | None
    excluded: bool
    summary: str
    summarized_at: str | None
    extracted_at: str | None
    summary_status: Literal["none", "brief", "junk"]
    extraction_field_count: int
    extraction_field_total: int
    extraction_preview: str
    institution_id: int | None = None


@dataclass(frozen=True)
class PaperPage:
    data: list[Paper]
    total: int
    limit: int
    offset: int


@dataclass(frozen=True)
class Extraction:
    id: int
    paper_id: int
    schema_version: int
    extracted_json: dict[str, Any]
    input_tokens: int
    cache_read_tokens: int
    output_tokens: int
    created_at: str
    approved: bool = False  # gate on approved==True


@dataclass(frozen=True)
class SearchHit:
    paper_id: int
    title: str
    abstract: str | None
    url: str
    score: float
    relevance_score: float | None
    institution_name: str | None


@dataclass(frozen=True)
class NicheKnowledge:
    id: int
    niche_id: int
    version: int
    knowledge_json: dict[str, Any]
    knowledge_markdown: str
    source_paper_ids: list[int]
    model_id: str
    created_at: str
    input_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0


# ──────────────────────────────────────────────────────────────────────
# Client
# ──────────────────────────────────────────────────────────────────────

class CrawlerClient:
    """Thin sync HTTP wrapper. Intended for batch jobs + drafting workers.

    For long-running async pipelines we'd switch to `httpx.AsyncClient`,
    but every existing caller in the factory is sync (cron-driven), so
    sync stays simpler.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self._base_url = (base_url or settings.crawler_base_url).rstrip("/")
        self._api_key = api_key or settings.crawler_api_key
        if not self._api_key:
            raise RuntimeError(
                "CRAWLER_API_KEY is not set. See `reference_crawler_api` "
                "memory for how to obtain + rotate."
            )
        self._client = httpx.Client(
            timeout=timeout,
            headers={"X-API-Key": self._api_key, "Accept": "application/json"},
        )

    # ─── Lifecycle ────────────────────────────────────────────────

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "CrawlerClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ─── Public API ──────────────────────────────────────────────

    def healthz(self) -> bool:
        """Unauthenticated TCP probe. True iff the surface is up."""
        # We send no api-key header for healthz — it doesn't require one.
        r = httpx.get(f"{self._base_url}/healthz", timeout=5.0)
        return r.status_code == 200

    def list_niches(self) -> list[Niche]:
        rows = self._get_json("/niches")
        return [_niche_from_row(r) for r in rows]

    def get_niche(self, slug: str) -> Niche:
        return _niche_from_row(self._get_json(f"/niches/{slug}"))

    def list_papers(
        self,
        slug: str,
        *,
        excluded: bool | None = False,
        extraction_state: ExtractionState | None = "extracted",
        approved: bool | None = True,
        limit: int = 50,
        offset: int = 0,
    ) -> PaperPage:
        """Paginated. Default filters reflect the standard ingestion path:
        only included, fully-extracted, approved papers.

        Pass `approved=None` to skip the approved-only filter (rarely useful;
        only when auditing or building a reviewer dashboard).
        """
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if excluded is not None:
            params["excluded"] = "true" if excluded else "false"
        if extraction_state is not None:
            params["extraction_state"] = extraction_state
        if approved is not None:
            params["approved"] = "true" if approved else "false"
        body = self._get_json(f"/niches/{slug}/papers", params=params)
        return PaperPage(
            data=[_paper_from_row(r) for r in body.get("data", [])],
            total=body.get("total", 0),
            limit=body.get("limit", limit),
            offset=body.get("offset", offset),
        )

    def iter_papers(
        self,
        slug: str,
        *,
        page_size: int = 50,
        **filters: Any,
    ) -> Iterable[Paper]:
        """Walk every page for a niche under `filters`. Generator."""
        offset = 0
        while True:
            page = self.list_papers(slug, limit=page_size, offset=offset, **filters)
            for p in page.data:
                yield p
            if offset + len(page.data) >= page.total or not page.data:
                return
            offset += len(page.data)

    def get_paper(self, paper_id: int) -> Paper:
        return _paper_from_row(self._get_json(f"/papers/{paper_id}"))

    def get_paper_extractions(self, paper_id: int) -> list[Extraction]:
        rows = self._get_json(f"/papers/{paper_id}/extraction")
        return [_extraction_from_row(r) for r in rows]

    def latest_approved_extraction(self, paper_id: int) -> Extraction | None:
        for ext in self.get_paper_extractions(paper_id):
            if ext.approved:
                return ext
        return None

    def search(
        self,
        slug: str,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        k: int = 5,
    ) -> list[SearchHit]:
        """Draft-time citation retrieval. Do NOT call at end-user request
        time; ms-scale per call but expensive in aggregate."""
        body = self._post_json(
            f"/niches/{slug}/search",
            json={"query": query, "mode": mode, "k": k},
        )
        return [_searchhit_from_row(r) for r in body]

    def get_latest_knowledge(self, slug: str) -> NicheKnowledge | None:
        """Latest niche-level Claude synthesis. None if no version exists yet."""
        try:
            row = self._get_json(f"/niches/{slug}/knowledge")
        except CrawlerClientError as exc:
            if exc.status == 404:
                return None
            raise
        return _knowledge_from_row(row)

    def list_knowledge_versions(self, slug: str) -> list[dict[str, Any]]:
        return self._get_json(f"/niches/{slug}/knowledge/versions")

    def get_knowledge(self, knowledge_id: int) -> NicheKnowledge:
        return _knowledge_from_row(self._get_json(f"/knowledge/{knowledge_id}"))

    # ─── Internals ───────────────────────────────────────────────

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any = None,
    ) -> httpx.Response:
        url = f"{self._base_url}{path}"
        backoff = INITIAL_BACKOFF_S
        last_exc: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                r = self._client.request(method, url, params=params, json=json)
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_exc = exc
                if attempt == MAX_RETRIES:
                    raise CrawlerClientError(
                        None, f"network exhausted: {exc}", url=url
                    ) from exc
                time.sleep(backoff)
                backoff *= 2
                continue
            if r.status_code in NO_RETRY_STATUSES:
                raise CrawlerClientError(r.status_code, r.text, url=url)
            if r.status_code in RETRY_STATUSES and attempt < MAX_RETRIES:
                time.sleep(backoff)
                backoff *= 2
                continue
            if not r.is_success:
                raise CrawlerClientError(r.status_code, r.text, url=url)
            return r
        # unreachable: loop either returns or raises
        raise CrawlerClientError(None, f"unreachable; last_exc={last_exc}", url=url)

    def _get_json(self, path: str, *, params: dict[str, Any] | None = None) -> Any:
        return self._request("GET", path, params=params).json()

    def _post_json(self, path: str, *, json: Any) -> Any:
        return self._request("POST", path, json=json).json()


# ──────────────────────────────────────────────────────────────────────
# Row → DTO converters (defensive; ignore unexpected fields)
# ──────────────────────────────────────────────────────────────────────

def _niche_from_row(r: dict[str, Any]) -> Niche:
    return Niche(
        id=r["id"],
        slug=r["slug"],
        name=r["name"],
        description=r.get("description", ""),
        schema_version=r.get("schema_version", 1),
        embedding_model=r.get("embedding_model", ""),
        extraction_schema=r.get("extraction_schema", {}),
        openalex_topic_ids=list(r.get("openalex_topic_ids", []) or []),
    )


def _paper_from_row(r: dict[str, Any]) -> Paper:
    return Paper(
        id=r["id"],
        niche_id=r["niche_id"],
        institution_id=r.get("institution_id"),
        title=r["title"],
        abstract=r.get("abstract"),
        doi=r.get("doi"),
        pubmed_id=r.get("pubmed_id"),
        url=r["url"],
        pdf_url=r.get("pdf_url"),
        relevance_score=r.get("relevance_score"),
        extraction_state=r.get("extraction_state", "metadata_only"),
        extraction_error=r.get("extraction_error"),
        mesh_terms=list(r.get("mesh_terms", []) or []),
        published_at=r.get("published_at"),
        excluded=bool(r.get("excluded", False)),
        summary=r.get("summary", ""),
        summarized_at=r.get("summarized_at"),
        extracted_at=r.get("extracted_at"),
        summary_status=r.get("summary_status", "none"),
        extraction_field_count=int(r.get("extraction_field_count", 0)),
        extraction_field_total=int(r.get("extraction_field_total", 0)),
        extraction_preview=r.get("extraction_preview", ""),
    )


def _extraction_from_row(r: dict[str, Any]) -> Extraction:
    return Extraction(
        id=r["id"],
        paper_id=r["paper_id"],
        schema_version=r.get("schema_version", 1),
        extracted_json=r.get("extracted_json", {}) or {},
        input_tokens=int(r.get("input_tokens", 0)),
        cache_read_tokens=int(r.get("cache_read_tokens", 0)),
        output_tokens=int(r.get("output_tokens", 0)),
        created_at=r["created_at"],
        approved=bool(r.get("approved", False)),
    )


def _searchhit_from_row(r: dict[str, Any]) -> SearchHit:
    return SearchHit(
        paper_id=r["paper_id"],
        title=r["title"],
        abstract=r.get("abstract"),
        url=r["url"],
        score=float(r["score"]),
        relevance_score=r.get("relevance_score"),
        institution_name=r.get("institution_name"),
    )


def _knowledge_from_row(r: dict[str, Any]) -> NicheKnowledge:
    return NicheKnowledge(
        id=r["id"],
        niche_id=r["niche_id"],
        version=r["version"],
        knowledge_json=r.get("knowledge_json", {}) or {},
        knowledge_markdown=r.get("knowledge_markdown", ""),
        source_paper_ids=list(r.get("source_paper_ids", []) or []),
        model_id=r.get("model_id", ""),
        created_at=r["created_at"],
        input_tokens=int(r.get("input_tokens", 0)),
        cache_read_tokens=int(r.get("cache_read_tokens", 0)),
        output_tokens=int(r.get("output_tokens", 0)),
    )
