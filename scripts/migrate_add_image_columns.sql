-- Migration: add image generation columns to drafts table
-- Run once against content_factory DB.
-- Idempotent — safe to run multiple times.

ALTER TABLE drafts ADD COLUMN IF NOT EXISTS image_prompt TEXT;
ALTER TABLE drafts ADD COLUMN IF NOT EXISTS image_path TEXT;
