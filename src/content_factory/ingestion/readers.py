"""Document readers — parse .docx, .md, .txt, .gdoc into plain text.

Google Doc stubs (.gdoc) are JSON pointers — we read actual content via the
Docs API if OAuth is configured, otherwise fall back to empty (with a warning).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator
from xml.etree import ElementTree as ET
from zipfile import ZipFile

WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def read_docx(path: Path) -> str:
    """Extract plain text from a .docx file using only stdlib."""
    try:
        with ZipFile(path) as z:
            with z.open("word/document.xml") as f:
                tree = ET.parse(f)
    except Exception as exc:
        raise RuntimeError(f"Failed to parse docx {path}: {exc}") from exc

    paragraphs: list[str] = []
    for p in tree.iter(f"{WORD_NS}p"):
        text = "".join((t.text or "") for t in p.iter(f"{WORD_NS}t"))
        if text.strip():
            paragraphs.append(text)
    return "\n\n".join(paragraphs)


def read_gdoc_stub(path: Path) -> str:
    """Read a .gdoc stub via the Docs API if OAuth is configured.

    Falls back to empty string (with warning) if credentials aren't set up.
    """
    from .gdoc_reader import read_gdoc_file

    return read_gdoc_file(path)


def read_markdown(path: Path) -> str:
    return path.read_text(errors="ignore")


def read_text(path: Path) -> str:
    return path.read_text(errors="ignore")


SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".docx", ".gdoc", ".json"}


def read_file(path: Path) -> str | None:
    """Dispatch by extension. Returns None if unsupported or unreadable."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".docx":
            return read_docx(path)
        if suffix == ".gdoc":
            return read_gdoc_stub(path)
        if suffix in {".md", ".markdown", ".txt"}:
            return read_markdown(path)
        if suffix == ".json":
            # Plain-text dump of JSON — useful for ingredients.json etc.
            data = json.loads(path.read_text())
            return json.dumps(data, indent=2)
    except Exception as exc:
        print(f"  [warn] could not read {path.name}: {exc}")
        return None
    return None


def walk_dir(
    root: Path, exclude: set[str] | None = None
) -> Iterator[Path]:
    """Walk a directory yielding supported files. Skips hidden + excluded dirs."""
    exclude = exclude or {
        "node_modules",
        "__pycache__",
        ".git",
        "dist",
        "build",
        ".venv",
        "content-factory",  # don't ingest our own repo
        "postgres-data",
        "redis-data",
        "postiz-data",
    }
    for p in root.rglob("*"):
        if p.is_dir():
            continue
        if any(part.startswith(".") for part in p.parts):
            continue
        if any(part in exclude for part in p.parts):
            continue
        if p.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield p
