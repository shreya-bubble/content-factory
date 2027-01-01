"""Fetch any Google Doc and cache it locally.

Usage:
  .venv/bin/python fetch_gdoc.py <DOC_ID_OR_URL>
  .venv/bin/python fetch_gdoc.py --folder          # fetch all .gdoc stubs in watched folders

Cached files go to .gdoc_cache/<doc_id>.txt so you can read them
without network access.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")

from content_factory.ingestion.gdoc_reader import read_gdoc, _extract_doc_id
from content_factory.settings import settings

CACHE_DIR = Path(".gdoc_cache")
CACHE_DIR.mkdir(exist_ok=True)


def fetch_one(doc_id_or_url: str) -> Path:
    doc_id = _extract_doc_id(doc_id_or_url)
    text = read_gdoc(doc_id)
    out_path = CACHE_DIR / f"{doc_id}.txt"
    out_path.write_text(text)
    print(f"  ✓ {doc_id}: {len(text)} chars, {len(text.split())} words → {out_path}")
    return out_path


def fetch_all_stubs():
    """Walk all watched Drive folders, fetch every .gdoc stub."""
    folders = [
        settings.clinical_briefs_local_path,
        settings.published_posts_local_path,
    ]
    # Also check Content_outputs
    drive_root = Path(settings.published_posts_local_path).parent
    content_outputs = drive_root / "Content_outputs"
    if content_outputs.exists():
        folders.append(str(content_outputs))

    count = 0
    for folder_path in folders:
        if not folder_path:
            continue
        root = Path(folder_path)
        if not root.exists():
            continue
        for p in root.rglob("*.gdoc"):
            if p.name.startswith("."):
                continue
            try:
                stub = json.loads(p.read_text())
                doc_id = stub.get("doc_id", "")
                if not doc_id:
                    continue
                print(f"[{p.parent.name}/{p.name}]")
                fetch_one(doc_id)
                count += 1
            except Exception as exc:
                print(f"  ✗ {p.name}: {exc}")

    print(f"\nDone. Fetched {count} doc(s) to {CACHE_DIR}/")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  .venv/bin/python fetch_gdoc.py <DOC_ID_OR_URL>")
        print("  .venv/bin/python fetch_gdoc.py --folder")
        sys.exit(1)

    if sys.argv[1] == "--folder":
        fetch_all_stubs()
    else:
        fetch_one(sys.argv[1])
