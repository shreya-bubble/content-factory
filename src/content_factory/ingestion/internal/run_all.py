"""First-run internal ingester.

Walks the internal sources defined in config/sources.yaml, reads each file,
classifies it via Haiku, embeds via Voyage, and upserts into content_atoms.

Put your own documents in our_data/docs; they are read from there.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import yaml

from ...brain import db as brain_db
from ...brain.embed import embed_texts
from ...settings import CONFIG_DIR, settings
from ..atom import ContentAtom
from ..authorship import resolve_author_from_filename
from ..classify import classify_atom
from ..readers import read_file, walk_dir


def _resolve(path_template: str) -> Path:
    """Expand {var} placeholders from settings."""
    resolved = path_template.format(
        content_factory_docs_path=settings.content_factory_docs_path,
        briefs_local_path=settings.briefs_local_path,
    )
    return Path(resolved)


def _load_sources_config() -> dict:
    with open(CONFIG_DIR / "sources.yaml") as f:
        return yaml.safe_load(f)


def _gather_paths(source_cfg: dict) -> list[Path]:
    """Collect all file paths for a single internal source entry."""
    paths: list[Path] = []

    if "path" in source_cfg:
        single = _resolve(source_cfg["path"])
        if single.is_file():
            paths.append(single)
        elif single.is_dir():
            paths.extend(walk_dir(single))
        else:
            print(f"  [warn] path does not exist: {single}")

    if "paths" in source_cfg:
        for template in source_cfg["paths"]:
            p = _resolve(template)
            if p.is_file():
                paths.append(p)
            elif p.is_dir():
                paths.extend(walk_dir(p))
            else:
                print(f"  [warn] path does not exist: {p}")

    return paths


def ingest_file(
    path: Path,
    source_name: str,
    tier: str,
) -> ContentAtom | None:
    """Read, classify, and return an un-embedded atom."""
    body = read_file(path)
    if not body or len(body.strip()) < 50:
        return None

    title = path.stem.replace("_", " ").replace("-", " ")

    print(f"  classifying: {path.name}")
    try:
        tags = classify_atom(title, body)
    except Exception as exc:
        print(f"    [warn] classify failed, using defaults: {exc}")
        tags = {
            "topics": [],
            "focus_drivers": [],
            "audience_fit": {},
            "sentiment_to_brand": "neutral",
        }

    atom_id = ContentAtom.make_id(
        source=source_name,
        url=None,
        published_at=None,
        body=body,
    )
    author = resolve_author_from_filename(path)
    return ContentAtom(
        id=atom_id,
        source=source_name,
        source_tier=tier,
        title=title,
        body=body,
        url=str(path),
        author=author,
        published_at=datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc),
        topics=tags.get("topics", []),
        focus_drivers=tags.get("focus_drivers", []),
        audience_fit=tags.get("audience_fit", {}),
        sentiment_to_brand=tags.get("sentiment_to_brand", "neutral"),
        raw={"source_path": str(path), "file_size": path.stat().st_size},
    )


def run() -> None:
    cfg = _load_sources_config()
    internal = cfg.get("internal", {})

    all_atoms: list[ContentAtom] = []

    for source_name, source_cfg in internal.items():
        if not source_cfg.get("enabled", False):
            print(f"[skip] {source_name} (disabled)")
            continue

        tier = source_cfg.get("tier", "internal_product")
        print(f"[source] {source_name} (tier={tier})")

        paths = _gather_paths(source_cfg)
        print(f"  found {len(paths)} files")

        for path in paths:
            atom = ingest_file(path, source_name, tier)
            if atom:
                all_atoms.append(atom)

    if not all_atoms:
        print("No atoms to ingest.")
        return

    print(f"\nEmbedding {len(all_atoms)} atoms via Voyage...")
    # Embed title + body (title-first improves retrieval for short docs)
    texts = [f"{a.title}\n\n{a.body}" for a in all_atoms]
    vectors = embed_texts(texts)
    for atom, vec in zip(all_atoms, vectors):
        atom.embedding = vec

    print(f"Upserting {len(all_atoms)} atoms into pgvector...")
    with brain_db.connect() as conn:
        for atom in all_atoms:
            brain_db.upsert_atom(conn, atom)

    print(f"\n✓ Ingested {len(all_atoms)} atoms.")
    for atom in all_atoms:
        print(f"  {atom.source_tier:20} {atom.title[:60]}")


if __name__ == "__main__":
    run()
