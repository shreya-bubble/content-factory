"""Daily batch ingest: crawler approved papers + niche knowledge → ContentAtoms.

For every niche the crawler exposes, walk approved + extracted papers, fetch
the latest approved extraction per paper, and emit one
`ContentAtom(source_tier="external_research")` per paper. Plus one macro-brief
atom per niche, sourced from the latest synthesized knowledge document.

Atoms are upserted via `brain.db.upsert_atom`, so re-running the job after
re-extractions or knowledge regenerations refreshes bodies in place. Atom ids
are deterministic: `ContentAtom.make_id` keys on (source, url, published_at,
body_head). Per-paper urls are stable (DOI / OpenAlex landing); per-knowledge
ids include the version + created_at so each generation produces a fresh atom.

Empty corpora are a no-op — we log "no approved papers yet" and exit clean.
This is the expected state until the include/exclude pass
lands (~2026-04-30 per the calendar).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from ...brain import db as brain_db
from ...brain.embed import embed_texts
from ...settings import settings
from ..atom import ContentAtom
from .crawler_client import (
    CrawlerClient,
    CrawlerClientError,
    Extraction,
    Niche,
    NicheKnowledge,
    Paper,
)

log = logging.getLogger(__name__)

# Map crawler study_type → evidence_tier label used by the scoring layer.
# Higher tiers (tier_1 = strongest) get higher weight in retrieval/citation.
_STUDY_TYPE_TO_TIER = {
    "meta_analysis": "tier_1",
    "systematic_review": "tier_1",
    "randomized_controlled_trial": "tier_2",
    "non_randomized_controlled_trial": "tier_2",
    "prospective_cohort": "tier_3",
    "retrospective_cohort": "tier_3",
    "case_control": "tier_3",
    "cross_sectional": "tier_4",
    "case_series": "tier_4",
    "case_report": "tier_4",
    "pilot_study": "tier_4",
}


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _evidence_tier(extracted_json: dict[str, Any]) -> str | None:
    study_type = (extracted_json.get("study_type") or "").lower().strip()
    return _STUDY_TYPE_TO_TIER.get(study_type)


def _format_extracted_fields(extracted_json: dict[str, Any]) -> str:
    """Render extracted JSON as a stable markdown bullet list.

    Sorted keys so atom bodies don't churn when the schema reshuffles, and so
    the upsert hash on `body_head` stays stable across runs.
    """
    if not extracted_json:
        return "_(no fields extracted)_"
    lines: list[str] = []
    for key in sorted(extracted_json):
        val = extracted_json[key]
        if isinstance(val, list):
            rendered = ", ".join(str(v) for v in val)
        elif isinstance(val, dict):
            rendered = json.dumps(val, sort_keys=True)
        else:
            rendered = str(val) if val is not None else "_(unknown)_"
        lines.append(f"- **{key}**: {rendered}")
    return "\n".join(lines)


def _paper_atom(
    niche: Niche,
    paper: Paper,
    extraction: Extraction,
) -> ContentAtom:
    """Compose one external_research atom for a paper + its latest approved extraction."""
    fields_md = _format_extracted_fields(extraction.extracted_json)
    body = f"""# {paper.title}

{paper.abstract or "_(no abstract)_"}

## Reviewer brief
{paper.summary or "_(no summary yet)_"}

## Extracted findings (niche `{niche.slug}`, schema v{extraction.schema_version})
{fields_md}

## Provenance
- niche: {niche.slug} ({niche.name})
- doi: {paper.doi or "—"}
- pubmed_id: {paper.pubmed_id or "—"}
- url: {paper.url}
- relevance_score: {paper.relevance_score if paper.relevance_score is not None else "—"}
- mesh_terms: {", ".join(paper.mesh_terms) if paper.mesh_terms else "—"}
"""
    published = _parse_iso(paper.published_at)
    extracted_at = _parse_iso(paper.extracted_at)

    atom_id = ContentAtom.make_id(
        source="crawler_paper",
        url=paper.url,
        published_at=published,
        body=body,
    )

    return ContentAtom(
        id=atom_id,
        source="crawler_paper",
        source_tier="external_research",
        title=paper.title,
        body=body,
        url=paper.url,
        author=None,
        published_at=published,
        topics=[niche.slug, *paper.mesh_terms[:5]],
        evidence_tier=_evidence_tier(extraction.extracted_json),
        approval_status="approved",
        raw={
            "crawler_paper_id": paper.id,
            "crawler_niche_slug": niche.slug,
            "crawler_extraction_id": extraction.id,
            "doi": paper.doi,
            "pubmed_id": paper.pubmed_id,
            "relevance_score": paper.relevance_score,
            "extracted_at": extracted_at.isoformat() if extracted_at else None,
        },
    )


def _knowledge_atom(niche: Niche, knowledge: NicheKnowledge) -> ContentAtom:
    """One niche-level knowledge synthesis as a macro-brief atom.

    Atom id keys on the knowledge endpoint URL + version-suffixed published_at,
    so each synthesis version produces a distinct atom (we keep history rather
    than overwriting prior versions).
    """
    body = f"""# {niche.name} — synthesized knowledge (v{knowledge.version})

{knowledge.knowledge_markdown}

## Provenance
- niche: {niche.slug}
- knowledge_id: {knowledge.id}
- version: {knowledge.version}
- source_paper_ids: {", ".join(str(i) for i in knowledge.source_paper_ids) or "—"}
- model: {knowledge.model_id}
"""
    created = _parse_iso(knowledge.created_at)
    pseudo_url = f"{settings.crawler_base_url}/knowledge/{knowledge.id}"

    atom_id = ContentAtom.make_id(
        source="crawler_knowledge",
        url=pseudo_url,
        published_at=created,
        body=body,
    )

    return ContentAtom(
        id=atom_id,
        source="crawler_knowledge",
        source_tier="external_research",
        title=f"{niche.name} — knowledge v{knowledge.version}",
        body=body,
        url=pseudo_url,
        author=None,
        published_at=created,
        topics=[niche.slug, "synthesis"],
        evidence_tier="tier_1",
        approval_status="approved",
        raw={
            "crawler_niche_slug": niche.slug,
            "crawler_knowledge_id": knowledge.id,
            "version": knowledge.version,
            "source_paper_ids": list(knowledge.source_paper_ids),
        },
    )


def _ingest_niche(
    client: CrawlerClient,
    niche: Niche,
) -> list[ContentAtom]:
    """Build atoms for one niche. Skips papers without an approved extraction."""
    atoms: list[ContentAtom] = []

    # Gate is latest_extraction.approved == True (NOT paper.approved). Per
    # The extraction-approved flag is the actual ready-for-
    # consumption signal. Paper-level approved is a separate reviewer state we
    # ignore here. So we don't pass `approved=` to list_papers — the gate is
    # applied per-paper via latest_approved_extraction() below.
    paper_count = 0
    skipped_no_extraction = 0
    for paper in client.iter_papers(
        niche.slug,
        excluded=False,
        extraction_state="extracted",
        approved=None,
        page_size=50,
    ):
        paper_count += 1
        try:
            extraction = client.latest_approved_extraction(paper.id)
        except CrawlerClientError as exc:
            log.warning("crawler: extraction fetch failed paper=%s: %s", paper.id, exc)
            continue
        if extraction is None:
            skipped_no_extraction += 1
            continue
        atoms.append(_paper_atom(niche, paper, extraction))

    log.info(
        "crawler niche=%s: %d approved papers, %d atoms (%d skipped: no approved extraction)",
        niche.slug,
        paper_count,
        len(atoms),
        skipped_no_extraction,
    )

    try:
        knowledge = client.get_latest_knowledge(niche.slug)
    except CrawlerClientError as exc:
        log.warning("crawler: knowledge fetch failed niche=%s: %s", niche.slug, exc)
        knowledge = None
    if knowledge is not None:
        atoms.append(_knowledge_atom(niche, knowledge))
        log.info("crawler niche=%s: knowledge v%d added", niche.slug, knowledge.version)

    return atoms


def run_once() -> dict[str, int]:
    """Pull every niche's approved corpus + latest knowledge → upsert atoms.

    Returns a small summary dict. Safe to call when the corpus is empty —
    the crawler is healthy but nobody has approved anything
    yet, so we log + exit.
    """
    if not settings.crawler_api_key:
        log.warning("crawler: CRAWLER_API_KEY unset; skipping ingest")
        return {"niches": 0, "atoms": 0, "skipped": 1}

    started = datetime.now(timezone.utc)
    summary = {"niches": 0, "atoms": 0, "papers_seen": 0}

    with CrawlerClient() as client:
        try:
            niches = client.list_niches()
        except CrawlerClientError as exc:
            log.error("crawler: list_niches failed: %s", exc)
            return {"niches": 0, "atoms": 0, "error": 1}

        if not niches:
            log.info("crawler: no niches yet")
            return summary

        all_atoms: list[ContentAtom] = []
        for niche in niches:
            niche_atoms = _ingest_niche(client, niche)
            summary["niches"] += 1
            all_atoms.extend(niche_atoms)

        if not all_atoms:
            log.info(
                "crawler: 0 atoms produced across %d niche(s) — there are no "
                "approved papers yet, this is expected pre-Apr 30",
                summary["niches"],
            )
            return summary

        log.info("crawler: embedding %d atoms via Voyage...", len(all_atoms))
        texts = [f"{a.title}\n\n{a.body}" for a in all_atoms]
        vectors = embed_texts(texts)
        for atom, vec in zip(all_atoms, vectors, strict=True):
            atom.embedding = vec

        log.info("crawler: upserting %d atoms into pgvector...", len(all_atoms))
        with brain_db.connect() as conn:
            for atom in all_atoms:
                brain_db.upsert_atom(conn, atom)

        summary["atoms"] = len(all_atoms)

    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    log.info("crawler: ingest done in %.1fs — %s", elapsed, summary)
    return summary


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    print(run_once())
