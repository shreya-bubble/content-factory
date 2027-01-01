"""Google Drive API helpers for listing folders + downloading files.

Shares OAuth credentials with gdoc_reader (SCOPES now include drive.readonly).
Used by drive_watcher to enumerate and fetch files when running on servers
where the Google Drive Mac/Windows sync client is not available.

Handles both native Google Docs (exported as plain text) and uploaded
binaries (.docx/.pdf/.txt/.md — downloaded as-is).
"""

from __future__ import annotations

import io
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ..gdoc_reader import _get_credentials, _patch_ssl_for_oauthlib

# MIME types we care about. Native Google Docs get exported to text; other
# supported types are downloaded as-is and dispatched by readers.py.
NATIVE_DOC_MIME = "application/vnd.google-apps.document"

_BINARY_MIME_TO_EXT = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/pdf": ".pdf",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/x-markdown": ".md",
}


@dataclass(frozen=True)
class DriveFile:
    id: str
    name: str
    mime_type: str
    modified_time: str  # RFC3339 from Drive API


def _build_drive_service():
    from googleapiclient.discovery import build
    _patch_ssl_for_oauthlib()
    creds = _get_credentials()
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def list_supported_files(folder_id: str) -> list[DriveFile]:
    """List non-trashed files in a Drive folder that we know how to ingest.

    Recurses into subfolders. Returns native Docs + supported uploaded types.
    """
    service = _build_drive_service()
    results: list[DriveFile] = []
    stack: list[str] = [folder_id]
    seen_folders: set[str] = set()

    while stack:
        fid = stack.pop()
        if fid in seen_folders:
            continue
        seen_folders.add(fid)

        page_token: str | None = None
        while True:
            resp = service.files().list(
                q=f"'{fid}' in parents and trashed = false",
                fields="nextPageToken, files(id, name, mimeType, modifiedTime)",
                pageToken=page_token,
                pageSize=1000,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            ).execute()

            for f in resp.get("files", []):
                mime = f["mimeType"]
                if mime == "application/vnd.google-apps.folder":
                    stack.append(f["id"])
                    continue
                if mime == NATIVE_DOC_MIME or mime in _BINARY_MIME_TO_EXT:
                    results.append(DriveFile(
                        id=f["id"],
                        name=f["name"],
                        mime_type=mime,
                        modified_time=f["modifiedTime"],
                    ))

            page_token = resp.get("nextPageToken")
            if not page_token:
                break

    return results


def download_to_temp(drive_file: DriveFile, temp_dir: Path) -> Path:
    """Download a Drive file into a local temp path and return it.

    Native Google Docs are exported as plain text (saved with .txt extension +
    original filename stem so downstream authorship inference still works).
    Uploaded files are downloaded verbatim with the correct extension.
    """
    from googleapiclient.http import MediaIoBaseDownload

    service = _build_drive_service()
    temp_dir.mkdir(parents=True, exist_ok=True)

    if drive_file.mime_type == NATIVE_DOC_MIME:
        request = service.files().export_media(
            fileId=drive_file.id, mimeType="text/plain"
        )
        ext = ".txt"
    else:
        ext = _BINARY_MIME_TO_EXT.get(drive_file.mime_type, "")
        request = service.files().get_media(fileId=drive_file.id)

    buf = io.BytesIO()
    downloader = MediaIoBaseDownload(buf, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()

    safe_name = drive_file.name.replace("/", "_")
    out_name = safe_name if safe_name.endswith(ext) or not ext else f"{safe_name}{ext}"
    out_path = temp_dir / out_name
    out_path.write_bytes(buf.getvalue())
    return out_path


def make_temp_dir(prefix: str = "cf_drive_") -> Path:
    """Return a fresh temp directory for a single polling pass."""
    return Path(tempfile.mkdtemp(prefix=prefix))
