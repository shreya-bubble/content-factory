"""Google Drive content watcher.

Two modes, chosen per-folder by whether a Drive folder ID is configured:

1. **Drive API mode** (production): BRIEFS_DRIVE_FOLDER_ID /
   PUBLISHED_POSTS_DRIVE_FOLDER_ID are set. Files are listed + downloaded
   via the Drive API. Works on headless servers — no local sync client
   required. This is the path used on EC2.

2. **Local sync mode** (Mac dev fallback): BRIEFS_LOCAL_PATH /
   PUBLISHED_POSTS_LOCAL_PATH point at Google Drive File Stream paths.
   Preserved so `cf` works on a Mac without configuring Drive API.

Idempotency:
  - Local mode: brief_id = hash(path + file bytes).
  - Drive mode: brief_id = hash(drive_file_id + modifiedTime) — stable per
    revision, survives temp-dir churn across polling runs.

Run one-shot:
  python -m content_factory.ingestion.external.drive_watcher
"""

from __future__ import annotations

import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ...brain import db as brain_db
from ...brain.embed import embed_texts
from ...settings import settings
from ..atom import ContentAtom
from ..authorship import resolve_author_from_filename
from ..classify import classify_atom
from ..readers import SUPPORTED_EXTENSIONS, read_file
from .drive_api import DriveFile, download_to_temp, list_supported_files, make_temp_dir


def _brief_id_from_path(path: Path, mtime: float) -> str:
    """brief_id for local-sync mode. Hashes path + file contents."""
    h = hashlib.sha256()
    h.update(b"gdrive:")
    h.update(str(path).encode())
    h.update(b":")
    try:
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
    except OSError:
        h.update(str(int(mtime)).encode())
    return h.hexdigest()[:32]


def _brief_id_from_drive(drive_file: DriveFile) -> str:
    """brief_id for Drive API mode. Hashes (file_id + modifiedTime).

    Stable per revision: unchanged file → same id → skipped on re-scan.
    Edited file → new modifiedTime → new id → re-ingested.
    """
    h = hashlib.sha256()
    h.update(b"drive_api:")
    h.update(drive_file.id.encode())
    h.update(b":")
    h.update(drive_file.modified_time.encode())
    return h.hexdigest()[:32]


def _infer_author(filename: str) -> str | None:
    return resolve_author_from_filename(filename)


def ingest_one_file(
    path: Path,
    source_name: str = "gdrive_briefs",
    source_tier: str = "internal_expert",
    *,
    brief_id: str | None = None,
    mtime_override: float | None = None,
    url_override: str | None = None,
) -> str | None:
    """Ingest one file on disk. `path` may be a real Drive-synced path OR a
    temp file downloaded via the Drive API. The keyword overrides let the
    caller pass stable identity when ingesting from the API (so brief_id
    survives temp-dir churn).
    """
    mtime = mtime_override if mtime_override is not None else path.stat().st_mtime
    if brief_id is None:
        brief_id = _brief_id_from_path(path, mtime)

    with brain_db.connect() as conn:
        if brain_db.brief_id_exists(conn, brief_id):
            return None

    body = read_file(path)
    if not body or len(body.strip()) < 50:
        with brain_db.connect() as conn:
            brain_db.upsert_content_brief(conn, {
                "id": brief_id,
                "source": source_name,
                "body": body or "",
                "received_at": mtime,
                "processing_status": "processed",
            })
            brain_db.mark_brief_processed(
                conn, brief_id, atom_id=None, status="processed",
                error="too_short_or_unreadable",
            )
        return None

    author = _infer_author(path.name)
    title = path.stem.replace("_", " ").replace("-", " ").strip()
    url_for_atom = url_override or str(path)

    print(f"[drive watcher] ingesting: {path.name} (author={author or 'unknown'}, tier={source_tier})")

    brief_row = {
        "id": brief_id,
        "source": source_name,
        "author_name": author or "unknown",
        "author_slack_id": None,
        "hashtags": [],
        "body": body[:5000],
        "attachment_urls": [url_for_atom],
        "received_at": mtime,
        "processing_status": "pending",
    }
    with brain_db.connect() as conn:
        brain_db.upsert_content_brief(conn, brief_row)

    try:
        tags = classify_atom(title, body)
    except Exception as exc:
        tags = {
            "topics": [],
            "focus_drivers": [],
            "audience_fit": {},
            "sentiment_to_brand": "friendly",
        }
        print(f"  [warn] classify failed: {exc}")

    atom_id = ContentAtom.make_id(
        source=source_name,
        url=url_for_atom,
        published_at=datetime.fromtimestamp(mtime, tz=timezone.utc),
        body=body,
    )
    atom = ContentAtom(
        id=atom_id,
        source=source_name,
        source_tier=source_tier,
        title=title,
        body=body,
        url=url_for_atom,
        author=author,
        published_at=datetime.fromtimestamp(mtime, tz=timezone.utc),
        topics=tags.get("topics", []),
        focus_drivers=tags.get("focus_drivers", []),
        audience_fit=tags.get("audience_fit", {}),
        sentiment_to_brand=tags.get("sentiment_to_brand", "friendly"),
        raw={"source_path": url_for_atom, "mtime": mtime},
    )

    vectors = embed_texts([f"{atom.title}\n\n{atom.body}"])
    atom.embedding = vectors[0]
    with brain_db.connect() as conn:
        brain_db.upsert_atom(conn, atom)
        brain_db.mark_brief_processed(
            conn, brief_id, atom_id=atom.id, status="processed"
        )

    print(f"  ✓ atom {atom.id}")
    return atom.id


# (drive_folder_id_attr, local_path_attr, source_name, source_tier)
_FOLDERS_TO_WATCH = [
    (
        "briefs_drive_folder_id",
        "briefs_local_path",
        "gdrive_briefs",
        "internal_expert",
    ),
    (
        "published_posts_drive_folder_id",
        "published_posts_local_path",
        "gdrive_published_posts",
        "internal_published",
    ),
]


def _poll_drive_folder(folder_id: str, source_name: str, source_tier: str) -> int:
    """Drive API path: list folder, download each unseen file, ingest."""
    created = 0
    try:
        files = list_supported_files(folder_id)
    except Exception as exc:
        print(f"[drive watcher] {source_name}: Drive API list failed: {exc}")
        return 0

    if not files:
        return 0

    print(f"[drive watcher] {source_name}: {len(files)} file(s) in Drive folder")

    # Filter out already-ingested revisions before downloading (bandwidth win).
    pending: list[DriveFile] = []
    with brain_db.connect() as conn:
        for df in files:
            bid = _brief_id_from_drive(df)
            if not brain_db.brief_id_exists(conn, bid):
                pending.append(df)

    if not pending:
        return 0

    print(f"[drive watcher] {source_name}: {len(pending)} new revision(s) to download")
    temp_dir = make_temp_dir()
    try:
        for df in pending:
            try:
                local = download_to_temp(df, temp_dir)
                if local.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                mtime_epoch = datetime.fromisoformat(
                    df.modified_time.replace("Z", "+00:00")
                ).timestamp()
                atom_id = ingest_one_file(
                    local,
                    source_name=source_name,
                    source_tier=source_tier,
                    brief_id=_brief_id_from_drive(df),
                    mtime_override=mtime_epoch,
                    url_override=f"https://drive.google.com/file/d/{df.id}/view",
                )
                if atom_id:
                    created += 1
            except Exception as exc:
                print(f"  [error] {df.name}: {exc}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    if created:
        print(f"[drive watcher] {source_name}: created {created} new atom(s)")
    return created


def _poll_local_folder(folder_path: str, source_name: str, source_tier: str) -> int:
    """Local-sync path: walk a filesystem dir (Mac dev fallback)."""
    root = Path(folder_path)
    if not root.exists():
        print(f"[drive watcher] {source_name}: path does not exist: {folder_path}")
        return 0

    files = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        and not p.name.startswith(".")
    ]
    if not files:
        return 0

    print(f"[drive watcher] {source_name}: found {len(files)} file(s) under {root.name}")

    created = 0
    for f in files:
        try:
            atom_id = ingest_one_file(f, source_name=source_name, source_tier=source_tier)
            if atom_id:
                created += 1
        except Exception as exc:
            print(f"  [error] {f.name}: {exc}")

    if created:
        print(f"[drive watcher] {source_name}: created {created} new atom(s)")
    return created


def run_once() -> int:
    """Poll all configured folders. Drive API takes precedence over local sync."""
    total = 0
    for drive_attr, local_attr, source_name, source_tier in _FOLDERS_TO_WATCH:
        drive_id = getattr(settings, drive_attr, "") or ""
        local_path = getattr(settings, local_attr, "") or ""

        if drive_id:
            total += _poll_drive_folder(drive_id, source_name, source_tier)
        elif local_path:
            total += _poll_local_folder(local_path, source_name, source_tier)

    return total


def main() -> None:
    run_once()


if __name__ == "__main__":
    main()
