"""Claude Haiku relevance scorer for trend candidates."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable

from content_factory import brand
from content_factory.calendar_director.types import ScoredTrend, TrendCandidate

log = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).with_name("scorer_prompt.md")
BATCH_SIZE = 20


def _default_llm_call(payload: list[dict]):
    from anthropic import Anthropic
    client = Anthropic()
    prompt = brand.fill(PROMPT_PATH.read_text())
    return client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=2000,
        system=prompt,
        messages=[{"role": "user", "content": json.dumps(payload)}],
    )


def _payload(c: TrendCandidate) -> dict:
    return {
        "title": c.title,
        "body": c.body[:500],
        "source": c.source,
        "url": c.url,
    }


def score_batch(
    candidates: list[TrendCandidate],
    *,
    hard_rejects: list[str],
    llm_call: Callable = _default_llm_call,
) -> list[ScoredTrend]:
    out: list[ScoredTrend] = []
    for start in range(0, len(candidates), BATCH_SIZE):
        chunk = candidates[start : start + BATCH_SIZE]
        payload = [_payload(c) for c in chunk]
        try:
            resp = llm_call(payload)
            text = resp.content[0].text
            parsed = json.loads(text)
        except Exception as exc:
            log.warning("scorer batch failed: %s", exc)
            continue
        for entry in parsed:
            i = entry["index"]
            if i >= len(chunk):
                continue
            cand = chunk[i]
            reject = entry.get("reject_reason")
            if reject in hard_rejects:
                continue
            out.append(
                ScoredTrend(
                    candidate=cand,
                    score=float(entry["score"]),
                    matched_topics=entry.get("matched_topics", []),
                    angle=entry.get("angle", ""),
                    reject_reason=reject,
                )
            )
    return out
