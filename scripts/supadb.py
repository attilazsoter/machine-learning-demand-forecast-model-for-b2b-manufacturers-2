"""Minimal Supabase/Postgres helper: connect from env vars, COPY a DataFrame.

Env vars (see .env.example): SUPABASE_HOST, SUPABASE_PORT, SUPABASE_DB,
SUPABASE_USER, SUPABASE_PASSWORD. Values may live in a gitignored .env file
at the repo root; nothing is ever committed.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import psycopg

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv() -> None:
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"'))


def connect() -> psycopg.Connection:
    _load_dotenv()
    return psycopg.connect(
        host=os.environ["SUPABASE_HOST"],
        port=int(os.environ.get("SUPABASE_PORT", "5432")),
        dbname=os.environ.get("SUPABASE_DB", "postgres"),
        user=os.environ["SUPABASE_USER"],
        password=os.environ["SUPABASE_PASSWORD"],
        sslmode="require",
        options="-c statement_timeout=0",
        connect_timeout=15,
    )


def copy_frame(conn: psycopg.Connection, df: pd.DataFrame, schema: str, table: str) -> int:
    """Truncate-and-load a DataFrame into schema.table (idempotent re-runs)."""
    columns = list(df.columns)
    placeholders = ", ".join(columns)
    with conn.cursor() as cur:
        cur.execute(f"create schema if not exists {schema}")
        cur.execute(
            f"""
            create table if not exists {schema}.{table} (
                {', '.join(f'{c} text' for c in columns)}
            )
            """
        )
        cur.execute(f"truncate table {schema}.{table}")

        import io

        buffer = io.StringIO()
        df.to_csv(buffer, index=False, header=False, na_rep="")
        buffer.seek(0)
        with cur.copy(
            f"copy {schema}.{table} ({placeholders}) from stdin with (format csv)"
        ) as copy:
            copy.write(buffer.read())
        cur.execute(f"select count(*) from {schema}.{table}")
        count = cur.fetchone()[0]
    conn.commit()
    return count
