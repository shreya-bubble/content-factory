"""Stage-1 calibration gate: v2 Critic verdicts vs human verdicts.

Usage:
    uv run python scripts/critic/calibrate.py \
        --artifact-root state/reels_lane_a \
        --verdicts scripts/critic/human_verdicts.json

Walks every <artifact-root>/<date>/<reel_id>/critique.json that has a
matching entry in the verdicts file and computes:
  - per-reel agreement (True/False)
  - overall agreement percent
  - 3×3 confusion matrix (rows=human, cols=critic)
  - a disagreement list (reel_id, human, critic, critic.reason-summary)

Stage-2 gate: overall agreement ≥ 0.80 across ≥ 5 reels.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Iterator

GRADES = ("ship", "tune", "reshoot")


def iter_reels(root: Path) -> Iterator[tuple[str, Path]]:
    """Yield (reel_id, critique_path) for every critique.json under root."""
    for date_dir in sorted(root.iterdir()):
        if not date_dir.is_dir():
            continue
        for reel_dir in sorted(date_dir.iterdir()):
            if not reel_dir.is_dir():
                continue
            critique = reel_dir / "critique.json"
            if critique.exists():
                yield reel_dir.name, critique


def summarise_critique(path: Path) -> tuple[str, str]:
    """Return (grade, one-line reason) from a critique.json."""
    try:
        data = json.loads(path.read_text())
    except Exception as exc:
        return "unknown", f"(unreadable: {exc})"
    grade = data.get("overall_grade") or "unknown"
    # Pick the first non-ship beat reason for the summary line.
    for bg in (data.get("per_beat") or {}).values():
        if bg.get("grade") in {"tune", "reshoot"}:
            return grade, f"{bg.get('attributed_skill')}: {bg.get('reason', '')[:80]}"
    return grade, ""


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate v2 Critic vs human verdicts")
    ap.add_argument("--artifact-root", required=True, type=Path,
                    help="state/reels_lane_a root")
    ap.add_argument("--verdicts", required=True, type=Path,
                    help="JSON file mapping reel_id -> ship|tune|reshoot")
    args = ap.parse_args()

    if not args.artifact_root.is_dir():
        print(f"artifact root not a directory: {args.artifact_root}", file=sys.stderr)
        return 2
    if not args.verdicts.is_file():
        print(f"verdicts file missing: {args.verdicts}", file=sys.stderr)
        return 2

    raw_verdicts = json.loads(args.verdicts.read_text())
    verdicts = {k: v for k, v in raw_verdicts.items() if not k.startswith("_")}

    rows: list[tuple[str, str, str, str]] = []  # (reel_id, human, critic, reason)
    confusion: Counter[tuple[str, str]] = Counter()

    for reel_id, critique_path in iter_reels(args.artifact_root):
        human = verdicts.get(reel_id)
        if human is None:
            continue
        if human not in GRADES:
            print(f"skipping {reel_id}: invalid human grade {human!r}", file=sys.stderr)
            continue
        critic, reason = summarise_critique(critique_path)
        rows.append((reel_id, human, critic, reason))
        confusion[(human, critic)] += 1

    if not rows:
        print("no matching reels found between verdicts file and artifact root", file=sys.stderr)
        return 1

    matches = sum(1 for _, h, c, _ in rows if h == c)
    pct = matches / len(rows)

    print(f"=== Calibration — {len(rows)} reels ===")
    for reel_id, human, critic, reason in rows:
        mark = "OK  " if human == critic else "MISS"
        print(f"  {mark}  {reel_id}: human={human} critic={critic}")
        if human != critic and reason:
            print(f"        └─ critic reason: {reason}")

    print(f"\nAgreement: {matches}/{len(rows)} = {pct:.0%}")

    print("\nConfusion matrix (rows=human, cols=critic):")
    hdr = "        " + "  ".join(f"{g:>7}" for g in GRADES)
    print(hdr)
    for h in GRADES:
        cells = "  ".join(f"{confusion[(h, c)]:>7}" for c in GRADES)
        print(f"  {h:>5} {cells}")

    gate_met = pct >= 0.80 and len(rows) >= 5
    print(f"\nGate (>=80% agreement on >=5 reels): {'MET' if gate_met else 'NOT MET'}")
    return 0 if gate_met else 1


if __name__ == "__main__":
    sys.exit(main())
