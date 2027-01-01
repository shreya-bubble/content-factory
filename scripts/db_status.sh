#!/bin/bash
# Quick DB introspection. Prints row counts + a sample of recent atoms.
set -e
cd "$(dirname "$0")/.."
export PATH="$PATH:/opt/homebrew/opt/postgresql@17/bin"
DB="$(grep '^DATABASE_URL=' .env | cut -d= -f2-)"
psql "$DB" -c "
  SELECT
    'content_atoms' AS tbl, count(*)::text AS rows FROM content_atoms
  UNION ALL SELECT 'atom_scores', count(*)::text FROM atom_scores
  UNION ALL SELECT 'topic_approvals', count(*)::text FROM topic_approvals
  UNION ALL SELECT 'drafts', count(*)::text FROM drafts
  UNION ALL SELECT 'content_briefs', count(*)::text FROM content_briefs
  UNION ALL SELECT 'post_metrics', count(*)::text FROM post_metrics
  UNION ALL SELECT 'post_retrospectives', count(*)::text FROM post_retrospectives
  ORDER BY tbl;
"
echo ""
echo "Most recent atoms:"
psql "$DB" -c "
  SELECT source_tier, substring(title FROM 1 FOR 60) AS title,
         array_length(topics, 1) AS n_topics,
         (embedding IS NOT NULL) AS has_vec
  FROM content_atoms
  ORDER BY ingested_at DESC
  LIMIT 20;
"
