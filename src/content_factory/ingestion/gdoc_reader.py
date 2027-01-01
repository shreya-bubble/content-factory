"""Read Google Docs content via the Docs API.

Auth: OAuth2 installed-app flow. First run opens a browser for consent;
the refresh token is cached at GDOC_TOKEN_PATH so subsequent reads are
automatic. Requires a client-secrets JSON from Google Cloud Console
(APIs & Services → Credentials → OAuth 2.0 Client → Desktop app).

Setup (one-time):
  1. Go to console.cloud.google.com → APIs & Services → Library
     Enable "Google Docs API"
  2. APIs & Services → Credentials → Create Credentials → OAuth client ID
     Application type: Desktop app.  Download the JSON.
  3. Save the JSON as credentials/gdoc_oauth_client.json (or set
     GDOC_OAUTH_CLIENT_PATH in .env).
  4. Run:  python -m content_factory.ingestion.gdoc_reader --auth
     This opens a browser, you approve, and the token is saved.

After that, read_gdoc("DOC_ID_OR_URL") just works.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from ..settings import settings

SCOPES = [
    "https://www.googleapis.com/auth/documents.readonly",
    # drive.readonly is needed to list folder contents + download non-Doc files
    # (e.g., uploaded .docx/.pdf). Adding a scope invalidates the existing
    # token — a one-time re-auth is required after updating.
    "https://www.googleapis.com/auth/drive.readonly",
]


def _client_path() -> Path:
    return Path(settings.gdoc_oauth_client_path)


def _token_path() -> Path:
    return Path(settings.gdoc_token_path)


def _extract_doc_id(doc_id_or_url: str) -> str:
    """Accept a raw doc ID or a full Google Docs URL."""
    m = re.search(r"/document/d/([a-zA-Z0-9_-]+)", doc_id_or_url)
    if m:
        return m.group(1)
    # Assume it's already a bare ID
    return doc_id_or_url.strip()


def _patch_ssl_for_oauthlib():
    """Work around corrupt certifi bundle in some venvs.

    Forces requests_oauthlib to use the system default SSL context
    instead of certifi's CA bundle, which avoids X509_NO_CERTIFICATE
    errors on macOS with pyenv-built Pythons.
    """
    import ssl
    import urllib3.util.ssl_

    _orig = urllib3.util.ssl_.ssl_wrap_socket

    def _patched(sock, **kwargs):
        # Replace the ca_certs path with the system default context
        kwargs.pop("ca_certs", None)
        kwargs.pop("ca_cert_dir", None)
        kwargs.pop("ca_cert_data", None)
        if "ssl_context" not in kwargs or kwargs["ssl_context"] is None:
            kwargs["ssl_context"] = ssl.create_default_context()
        return _orig(sock, **kwargs)

    urllib3.util.ssl_.ssl_wrap_socket = _patched


def _get_credentials():
    """Load or create OAuth2 credentials."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    token_path = _token_path()
    creds = None

    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            client_path = _client_path()
            if not client_path.exists():
                raise FileNotFoundError(
                    f"OAuth client secrets not found at {client_path}.\n"
                    "Download from Google Cloud Console → APIs & Services → Credentials → "
                    "OAuth 2.0 Client (Desktop app) and save as:\n"
                    f"  {client_path}"
                )
            _patch_ssl_for_oauthlib()
            flow = InstalledAppFlow.from_client_secrets_file(str(client_path), SCOPES)
            creds = flow.run_local_server(port=0)

        # Save for next time
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json())

    return creds


def _build_service():
    from googleapiclient.discovery import build

    _patch_ssl_for_oauthlib()
    creds = _get_credentials()
    return build("docs", "v1", credentials=creds)


def _extract_text_from_doc(doc: dict) -> str:
    """Walk the Docs API structural elements and extract plain text."""
    body = doc.get("body", {})
    content = body.get("content", [])
    parts: list[str] = []

    for element in content:
        paragraph = element.get("paragraph")
        if not paragraph:
            continue
        line_parts: list[str] = []
        for pe in paragraph.get("elements", []):
            text_run = pe.get("textRun")
            if text_run:
                line_parts.append(text_run.get("content", ""))
        parts.append("".join(line_parts))

    return "".join(parts).strip()


def read_gdoc(doc_id_or_url: str) -> str:
    """Read a Google Doc and return its plain-text content."""
    doc_id = _extract_doc_id(doc_id_or_url)
    service = _build_service()
    doc = service.documents().get(documentId=doc_id).execute()
    return _extract_text_from_doc(doc)


def read_gdoc_file(path: Path) -> str:
    """Read a .gdoc stub file, extract the doc_id, fetch content via API.

    Returns empty string if API isn't configured (graceful fallback).
    """
    try:
        stub = json.loads(path.read_text())
        doc_id = stub.get("doc_id", "")
        if not doc_id:
            return ""
        return read_gdoc(doc_id)
    except FileNotFoundError:
        # OAuth not set up — fall back silently
        print(f"  [gdoc] OAuth not configured, skipping {path.name}")
        return ""
    except Exception as exc:
        print(f"  [gdoc] Failed to read {path.name}: {exc}")
        return ""


def auth_flow() -> None:
    """Run the OAuth consent flow interactively. Call once to set up."""
    creds = _get_credentials()
    print(f"✓ Authenticated. Token saved to {_token_path()}")
    print(f"  Scopes: {creds.scopes}")


if __name__ == "__main__":
    if "--auth" in sys.argv:
        auth_flow()
    elif len(sys.argv) > 1:
        doc_id = sys.argv[1]
        text = read_gdoc(doc_id)
        print(f"--- Document text ({len(text)} chars) ---")
        print(text)
    else:
        print("Usage:")
        print("  python -m content_factory.ingestion.gdoc_reader --auth")
        print("  python -m content_factory.ingestion.gdoc_reader <DOC_ID_OR_URL>")
