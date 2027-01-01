-- Migration: persist the text-overlay companion alongside the plain AI image.
-- Run once against content_factory DB. Idempotent.
--
-- Why: drafts now ship two variants to Slack (plain + overlay). We want the
-- overlay path + spec saved so we can (a) re-upload the same overlay without
-- re-running PIL, (b) audit which template/copy actually went out, and
-- (c) regenerate overlays downstream if the brand template ever changes.

ALTER TABLE drafts ADD COLUMN IF NOT EXISTS image_path_overlay  TEXT;
ALTER TABLE drafts ADD COLUMN IF NOT EXISTS image_overlay_spec  JSONB;
