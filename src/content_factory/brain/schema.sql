-- Content Factory — pgvector schema
-- Runs once against content_factory DB. Idempotent.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Backfill for installs created before reference-reels ingestion (2026-05-05)
ALTER TABLE IF EXISTS content_atoms
    ADD COLUMN IF NOT EXISTS visual_signature JSONB;

-- ============================================================================
-- content_atoms: every ingested piece of content, normalised.
-- ============================================================================
CREATE TABLE IF NOT EXISTS content_atoms (
    id              TEXT PRIMARY KEY,                       -- hash(source + url + date)
    source          TEXT NOT NULL,                          -- 'reddit' | 'pubmed' | 'internal_doc' | 'x_creator' | 'linkedin_voice' | 'corpus_approved' | 'corpus_pending' | 'gap_registry' | ...
    source_tier     TEXT NOT NULL CHECK (source_tier IN (
                        'internal_expert', 'internal_product', 'internal_published',
                        'external_peer', 'external_research', 'external_trend'
                    )),
    title           TEXT,
    body            TEXT NOT NULL,
    url             TEXT,
    author          TEXT,
    published_at    TIMESTAMPTZ,
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    topics          TEXT[] NOT NULL DEFAULT '{}',           -- from taxonomy.yaml
    focus_drivers   TEXT[] NOT NULL DEFAULT '{}',           -- insulin_resistance, cortisol, ...
    audience_fit    JSONB  NOT NULL DEFAULT '{}'::jsonb,    -- {audience: 0.8}
    sentiment_to_brand TEXT,                                -- friendly|neutral|competitive

    embedding       vector(384),                            -- BAAI/bge-small-en-v1.5 via fastembed (local ONNX)
    raw             JSONB NOT NULL DEFAULT '{}'::jsonb,     -- original payload
    visual_signature JSONB,                                 -- non-null for reels analyzed multimodally (see ingestion/media/video_analyze.py)

    -- Evidence-corpus metadata (only populated when source = corpus_* or gap_registry)
    evidence_tier           TEXT CHECK (evidence_tier IN ('T1','T2','T3','T4','T5')),
    approval_status         TEXT CHECK (approval_status IN ('approved','pending','rejected')),
    gap_publishability      TEXT CHECK (gap_publishability IN ('public','redacted','private')),
    gap_type                TEXT CHECK (gap_type IN ('retrieval','knowledge')),

    -- Dedup: set when we find a semantic duplicate
    duplicate_of    TEXT REFERENCES content_atoms(id) ON DELETE SET NULL,

    used            BOOLEAN NOT NULL DEFAULT FALSE,         -- was this atom ever cited in a published post
    rejected        BOOLEAN NOT NULL DEFAULT FALSE,
    rejection_reason TEXT
);

CREATE INDEX IF NOT EXISTS content_atoms_source_idx        ON content_atoms (source);
CREATE INDEX IF NOT EXISTS content_atoms_published_idx     ON content_atoms (published_at DESC);
CREATE INDEX IF NOT EXISTS content_atoms_ingested_idx      ON content_atoms (ingested_at DESC);
CREATE INDEX IF NOT EXISTS content_atoms_topics_gin        ON content_atoms USING GIN (topics);
CREATE INDEX IF NOT EXISTS content_atoms_focus_gin         ON content_atoms USING GIN (focus_drivers);
CREATE INDEX IF NOT EXISTS content_atoms_embedding_hnsw    ON content_atoms USING hnsw (embedding vector_cosine_ops);

-- ============================================================================
-- atom_scores: every scoring cron run produces one row per atom it evaluates.
-- Kept historical so the learning loop can regress on features later.
-- ============================================================================
CREATE TABLE IF NOT EXISTS atom_scores (
    id                      BIGSERIAL PRIMARY KEY,
    atom_id                 TEXT NOT NULL REFERENCES content_atoms(id) ON DELETE CASCADE,
    scored_at               TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    brand_fit          INT NOT NULL,
    audience_resonance          INT NOT NULL,
    founder_pov_credibility INT NOT NULL,
    trend_velocity          INT NOT NULL,
    repeat_risk             INT NOT NULL,
    composite               NUMERIC(5,2) NOT NULL,

    suggested_angle         TEXT,
    best_channel            TEXT CHECK (best_channel IN ('linkedin','x','both')),
    recommended_template    TEXT,
    evidence_atom_ids       TEXT[] NOT NULL DEFAULT '{}',
    rationale               TEXT
);

CREATE INDEX IF NOT EXISTS atom_scores_atom_idx      ON atom_scores (atom_id);
CREATE INDEX IF NOT EXISTS atom_scores_composite_idx ON atom_scores (composite DESC, scored_at DESC);

-- ============================================================================
-- topic_approvals: one row per topic card sent to Slack.
-- ============================================================================
CREATE TABLE IF NOT EXISTS topic_approvals (
    id              TEXT PRIMARY KEY,                       -- uuid
    score_id        BIGINT NOT NULL REFERENCES atom_scores(id) ON DELETE CASCADE,
    slack_ts        TEXT,                                   -- message ts for edit-in-place
    sent_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    decided_at      TIMESTAMPTZ,
    decision        TEXT CHECK (decision IN ('approve','reject','regenerate','edit')),
    decision_note   TEXT,
    final_angle     TEXT
);

-- ============================================================================
-- drafts: one row per generated draft. A topic approval may spawn 1–2 drafts
-- (LinkedIn + X if best_channel = 'both').
-- ============================================================================
CREATE TABLE IF NOT EXISTS drafts (
    id                  TEXT PRIMARY KEY,                   -- uuid
    topic_approval_id   TEXT NOT NULL REFERENCES topic_approvals(id) ON DELETE CASCADE,
    channel             TEXT NOT NULL CHECK (channel IN (
                            'linkedin_brand',      -- brand account
                            'linkedin_personal',    -- personal account
                            'x_personal',           -- personal account
                            'substack_personal'     -- personal newsletter
                        )),
    -- Two-stage drafting (MrBeast Rule 3 — Hook Lab → Deliver)
    hook_candidates     JSONB NOT NULL DEFAULT '[]'::jsonb, -- all hooks considered
    chosen_hook_index   INT,
    template            TEXT,
    angle               TEXT NOT NULL,

    title               TEXT,
    hook                TEXT,
    body                TEXT NOT NULL,
    citation_atom_ids   TEXT[] NOT NULL DEFAULT '{}',
    draft_confidence    TEXT CHECK (draft_confidence IN ('high','medium','low')),
    risk_flags          TEXT[] NOT NULL DEFAULT '{}',

    -- security_gate fields (Phase 2 — columns exist but NULL in Phase 1)
    security_gate_status TEXT CHECK (security_gate_status IN ('pass','fail','skipped')),
    security_gate_reasons TEXT[] NOT NULL DEFAULT '{}',

    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    slack_ts            TEXT,                               -- draft-card slack ts
    decided_at          TIMESTAMPTZ,
    decision            TEXT CHECK (decision IN ('approve','kill','redraft','edit')),
    redraft_note        TEXT,
    redraft_of          TEXT REFERENCES drafts(id) ON DELETE SET NULL,

    -- imaging (Draw Things local generation)
    image_prompt        TEXT,                                -- prompt sent to FLUX.1-schnell
    image_path          TEXT,                                -- local file path of generated image
    image_path_overlay  TEXT,                                -- local file path of text-overlay variant
    image_overlay_spec  JSONB,                               -- template + copy Haiku chose for the overlay

    -- publishing
    published_post_id   TEXT,                               -- Postiz post id
    scheduled_at        TIMESTAMPTZ,
    published_at        TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS drafts_topic_idx     ON drafts (topic_approval_id);
CREATE INDEX IF NOT EXISTS drafts_created_idx   ON drafts (created_at DESC);
CREATE INDEX IF NOT EXISTS drafts_channel_idx   ON drafts (channel, published_at DESC);

-- ============================================================================
-- post_metrics: engagement pulls at T+24h, T+72h, T+7d. Phase 3.
-- Schema exists now so publishing can write the published_post_id without a
-- later migration.
-- ============================================================================
CREATE TABLE IF NOT EXISTS post_metrics (
    id                  BIGSERIAL PRIMARY KEY,
    draft_id            TEXT NOT NULL REFERENCES drafts(id) ON DELETE CASCADE,
    pulled_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    pulled_at_bucket    TEXT NOT NULL CHECK (pulled_at_bucket IN ('t24h','t72h','t7d')),

    impressions         INT,
    reactions           INT,
    comments            INT,
    reshares            INT,
    link_clicks         INT,
    bookmarks           INT,
    profile_visits      INT,
    raw                 JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS post_metrics_draft_idx ON post_metrics (draft_id, pulled_at_bucket);

-- ============================================================================
-- ingestion_runs: was the job healthy?
-- ============================================================================
CREATE TABLE IF NOT EXISTS ingestion_runs (
    id          BIGSERIAL PRIMARY KEY,
    source      TEXT NOT NULL,
    started_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    status      TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running','ok','error')),
    atoms_ingested INT NOT NULL DEFAULT 0,
    error_message TEXT
);

CREATE INDEX IF NOT EXISTS ingestion_runs_source_idx ON ingestion_runs (source, started_at DESC);

-- ============================================================================
-- budget_ledger: track token spend per stage per day. Enforces daily cap.
-- ============================================================================
CREATE TABLE IF NOT EXISTS budget_ledger (
    id              BIGSERIAL PRIMARY KEY,
    day             DATE NOT NULL DEFAULT (NOW() AT TIME ZONE 'UTC')::date,
    stage           TEXT NOT NULL CHECK (stage IN ('classification','scoring','drafting','security_gate','other')),
    model           TEXT NOT NULL,
    input_tokens    INT NOT NULL,
    output_tokens   INT NOT NULL,
    cost_usd        NUMERIC(10,6) NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS budget_ledger_day_idx ON budget_ledger (day, stage);

-- ============================================================================
-- post_retrospectives: per-post "one thing we'd improve next time"
-- (MrBeast Rule 7 — explicit single-variable improvement per post)
-- Haiku generates this after every publish. Phase 1 logs only; Phase 3 learning
-- loop reads the corpus to extract recurring themes.
-- ============================================================================
CREATE TABLE IF NOT EXISTS post_retrospectives (
    id              BIGSERIAL PRIMARY KEY,
    draft_id        TEXT NOT NULL REFERENCES drafts(id) ON DELETE CASCADE,
    channel         TEXT NOT NULL,
    topics          TEXT[] NOT NULL DEFAULT '{}',
    one_thing_to_improve  TEXT NOT NULL,
    dimension       TEXT CHECK (dimension IN (
                        'hook','structure','voice','evidence','length','angle','timing','other'
                    )),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS post_retros_draft_idx    ON post_retrospectives (draft_id);
CREATE INDEX IF NOT EXISTS post_retros_channel_idx  ON post_retrospectives (channel, created_at DESC);
CREATE INDEX IF NOT EXISTS post_retros_dimension_idx ON post_retrospectives (dimension);

-- ============================================================================
-- content_briefs: raw input from humans via Slack #content-briefs or Google Drive briefs folder.
-- Before a brief is classified into atoms, it lives here unprocessed.
-- ============================================================================
CREATE TABLE IF NOT EXISTS content_briefs (
    id              TEXT PRIMARY KEY,
    source          TEXT NOT NULL CHECK (source IN (
                        'slack_content_briefs',
                        'gdrive_briefs',
                        'gdrive_published_posts',
                        'cli',
                        'email'
                    )),
    author_name     TEXT,                                   -- e.g. "Sam"
    author_slack_id TEXT,
    hashtags        TEXT[] NOT NULL DEFAULT '{}',           -- #idea, #direction, #voice, #evidence, #urgent
    body            TEXT NOT NULL,
    attachment_urls TEXT[] NOT NULL DEFAULT '{}',           -- screenshots, PDFs, .docx
    received_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    processed_at    TIMESTAMPTZ,
    atom_id         TEXT REFERENCES content_atoms(id) ON DELETE SET NULL,
    processing_status TEXT NOT NULL DEFAULT 'pending' CHECK (
                        processing_status IN ('pending','processed','failed')
                    ),
    error_message   TEXT
);

CREATE INDEX IF NOT EXISTS content_briefs_status_idx  ON content_briefs (processing_status, received_at);
CREATE INDEX IF NOT EXISTS content_briefs_author_idx  ON content_briefs (author_name, received_at DESC);

-- ============================================================================
-- schedule_skips: when the skip-the-slot rule fires (nothing good enough to post), log which slot was skipped and why. Feeds weekly digest.
-- ============================================================================
CREATE TABLE IF NOT EXISTS schedule_skips (
    id              BIGSERIAL PRIMARY KEY,
    channel         TEXT NOT NULL,
    slot_time       TIMESTAMPTZ NOT NULL,
    reason          TEXT NOT NULL,
    last_draft_id   TEXT REFERENCES drafts(id) ON DELETE SET NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS schedule_skips_channel_idx ON schedule_skips (channel, slot_time DESC);

