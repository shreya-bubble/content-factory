"""Planning primitives — multi-day rolling plans that feed the drafting pipeline.

Today this module hosts the content-calendar regen CLI. It's intentionally
separate from `drafting/` (per-post generation) and `ops/` (scheduler +
infra) because a calendar is longer-horizon, less frequently regenerated,
and reads across every channel rather than one post at a time.
"""
