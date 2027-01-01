"""Run one scoring pass end-to-end.

1. Fetch atoms ingested in the last week (first run = everything)
2. Score each via Sonnet + score.md prompt
3. Store scores in atom_scores
4. Pick top N above threshold
5. Post topic cards to Slack #content

Usage: python -m content_factory.scoring.run_once [--top 3]
"""

from __future__ import annotations

import argparse
import time

import yaml

from ..approval.topic_card import build_topic_card, post_card, post_digest_header
from ..brain import db as brain_db
from ..ops.notifier import notify_scoring_empty, nudge_idea_drought
from ..settings import CONFIG_DIR, settings
from .score import score_atom


def run(top_n: int = 3, *, job_name: str = "scoring") -> None:
    with open(CONFIG_DIR / "scoring_weights.yaml") as f:
        weights_cfg = yaml.safe_load(f)
    threshold = weights_cfg.get("threshold_for_slack", 65)

    print(f"[scoring] fetching recent atoms (threshold {threshold})...")
    with brain_db.connect() as conn:
        atoms = brain_db.fetch_recent_atoms(conn, hours=168)

    if not atoms:
        print("  no atoms to score. Ingest first.")
        notify_scoring_empty(
            job_name=job_name, ran=0, passing=0, threshold=threshold, top_score=None
        )
        nudge_idea_drought(
            reason="The scoring pool is empty — no briefs or Drive docs surfaced this week."
        )
        return

    print(f"[scoring] scoring {len(atoms)} atoms via Sonnet...")
    scored: list[tuple[dict, dict]] = []
    for i, atom in enumerate(atoms, 1):
        title = (atom.get("title") or "")[:60]
        print(f"  [{i}/{len(atoms)}] {title}")
        try:
            result = score_atom(atom)
        except Exception as exc:
            print(f"    [warn] scoring failed: {exc}")
            continue

        with brain_db.connect() as conn:
            result["_score_row_id"] = brain_db.insert_score(conn, atom["id"], result)

        composite = result["_composite"]
        print(
            f"    → composite={composite:.1f}  angle={result.get('suggested_angle','')[:70]}"
        )
        scored.append((atom, result))
        time.sleep(0.3)

    # Rank + filter
    scored.sort(key=lambda x: x[1]["_composite"], reverse=True)
    passing = [s for s in scored if s[1]["_composite"] >= threshold]
    to_post = passing[:top_n]

    print(f"\n[scoring] {len(passing)}/{len(scored)} atoms above threshold {threshold}")
    print(f"[scoring] posting top {len(to_post)} to Slack #content")

    if not to_post:
        print("  nothing above threshold. skipping Slack post.")
        top_score = scored[0][1]["_composite"] if scored else None
        notify_scoring_empty(
            job_name=job_name,
            ran=len(scored),
            passing=len(passing),
            threshold=threshold,
            top_score=top_score,
        )
        # Scoring ran on real atoms but nothing cleared the bar — the pool is
        # dominated by low-relevance material. Ask the team for ideas.
        nudge_idea_drought(
            reason=(
                f"The last scoring run evaluated {len(scored)} atom(s) but none "
                f"cleared the relevance bar — it needs fresh ideas."
            )
        )
        return

    channel_id = settings.slack_channel_content.lstrip("#")
    # Prefer the explicit channel ID from .env if set
    import os

    channel_id = os.environ.get("SLACK_CHANNEL_CONTENT_ID") or channel_id

    post_digest_header(channel_id, len(to_post))

    import uuid
    for rank, (atom, result) in enumerate(to_post, 1):
        card = build_topic_card(atom=atom, score=result, rank=rank, total=len(to_post))
        ts = post_card(channel_id, card["blocks"], card["text"])
        if not ts:
            print(f"  ✗ failed to post card #{rank}")
            continue

        print(f"  ✓ posted card #{rank} (ts={ts})")

        # Persist so the reaction poller can detect the approval and drive drafting
        approval_id = uuid.uuid4().hex
        score_row_id = result.get("_score_row_id")
        if score_row_id is None:
            continue
        with brain_db.connect() as conn:
            brain_db.upsert_topic_approval(
                conn,
                approval_id=approval_id,
                score_id=score_row_id,
                slack_ts=ts,
                final_angle=result.get("suggested_angle", ""),
            )
            # Mark the source atom (and any cross-source content duplicates)
            # as used, so future scoring runs don't re-surface the same topic.
            # Bug observed 2026-04-16 16:00 IST: 3 atoms with the same
            # Hormonal Blindspot content all scored ~73 and posted as 3 spam
            # topic cards while a draft was already in flight. Now blocked.
            atom_id = atom["id"]
            n_marked = brain_db.mark_atom_used(conn, atom_id, also_dups=True)
            if n_marked > 1:
                print(f"  ↳ marked atom + {n_marked - 1} content duplicate(s) as used")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--top", type=int, default=3)
    args = p.parse_args()
    run(top_n=args.top)


if __name__ == "__main__":
    main()
