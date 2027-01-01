"""HTTP surface for in-cluster callers (your other tools).

The whole pipeline is CLI-first by design. This package is the one
exception: a single FastAPI app that wraps `drafting.draft_from_brief`
so they can send draft requests through the factory's
voice-checked, citation-grounded pipeline instead of drafting natively.

Reachable only on the prod compose network (no host port). Auth is a
shared secret in `Authorization: Bearer ...`.
"""
