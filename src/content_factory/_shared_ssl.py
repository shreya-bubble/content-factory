"""Shared SSL context to dodge a Python 3.11 + macOS thread race.

When apscheduler's BlockingScheduler fires two jobs in the same 60s window,
httpx.Client(...) inside each job calls ssl.create_default_context() →
context.load_verify_locations(cafile). On macOS, that hits flock() on the
certifi CA bundle and races with the other thread, raising
OSError: [Errno 11] Resource deadlock avoided.

The bug manifested 2026-04-17 onwards, spamming ~1500 EDEADLK tracebacks
and stranding a sign-off-pending draft for 4 days.

Fix: build the SSL context once at module import (main thread, no
contention) and hand the same context to every httpx.Client via verify=CTX.
Python's SSLContext is thread-safe for concurrent handshake use.
"""

from __future__ import annotations

import ssl

SHARED_SSL_CONTEXT: ssl.SSLContext = ssl.create_default_context()
