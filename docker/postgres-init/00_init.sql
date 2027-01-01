-- Runs once on first Postgres container startup.
-- Installs pgvector extension and creates the postiz database Postiz needs.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Postiz needs its own database on the same cluster.
SELECT 'CREATE DATABASE postiz' WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'postiz')\gexec
