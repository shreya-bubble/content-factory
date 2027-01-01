"""CLI: scan any draft file (or stdin) for AI-tell + voice-rule violations.

Usage:
  python -m content_factory.drafting.check_draft path/to/draft.txt
  echo "your draft text" | python -m content_factory.drafting.check_draft -

Runs TWO passes: structural AI-tell rules from ai_tells.yaml (via filters.py)
and cross-channel voice rules from voice_rules.yaml (forbidden characters,
banned jargon). Exits non-zero if either fires.

Useful for scanning hand-written posts before they go live.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .filters import load_active_rules, scan_draft
from .voice_check import check as voice_check


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("file", help="path to file, or - for stdin")
    args = p.parse_args()

    text = sys.stdin.read() if args.file == "-" else Path(args.file).read_text()

    active = load_active_rules()
    print(f"Scanning {len(text)} chars against {len(active)} AI-tell rules + voice rules...\n")

    ai_tell_violations = scan_draft(text)
    voice_result = voice_check(text)

    if not ai_tell_violations and voice_result.ok:
        print("✓ Clean — no AI-tell or voice-rule violations.")
        return

    if ai_tell_violations:
        print(f"✗ {len(ai_tell_violations)} AI-tell rule(s) fired:\n")
        for v in ai_tell_violations:
            print(f"  [{v.rule_name}] {v.count} occurrence(s)")
            for pos, snip in zip(v.positions[:5], v.snippets[:5], strict=False):
                print(f"    at pos {pos}: {snip[:120]}")
            if v.count > 5:
                print(f"    ... and {v.count - 5} more")
            print(f"    Fix: {v.fix[:120]}")
            print()

    if voice_result.violations:
        print(f"✗ {len(voice_result.violations)} voice-rule violation(s):\n")
        for v in voice_result.violations:
            print(f"  [{v.rule}] {v.count} occurrence(s)")
            for s in v.snippets[:3]:
                print(f"    {s[:120]}")
            print(f"    Fix: {v.fix[:120]}")
            print()

    sys.exit(1)


if __name__ == "__main__":
    main()
