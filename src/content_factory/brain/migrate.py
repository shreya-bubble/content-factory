"""Run schema.sql against the configured Postgres database. Idempotent.

Usage: python -m content_factory.brain.migrate
"""

from __future__ import annotations

from pathlib import Path

import psycopg

from ..settings import settings


def main() -> None:
    schema_path = Path(__file__).parent / "schema.sql"
    sql = schema_path.read_text()

    print(f"Connecting to {settings.database_url.split('@')[-1]}...")
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
    print(f"OK: schema applied from {schema_path.name}")


if __name__ == "__main__":
    main()
