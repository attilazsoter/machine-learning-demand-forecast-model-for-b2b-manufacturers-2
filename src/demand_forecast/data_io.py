"""Shared Supabase/Postgres connection helper.

Credentials come from environment variables (SUPABASE_HOST, SUPABASE_PORT,
SUPABASE_DB, SUPABASE_USER, SUPABASE_PASSWORD). For local runs they may live in
a gitignored `.env` file, searched upward from the current working directory -
`.env` is a developer convenience, never a committed artifact.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import psycopg

_REQUIRED_VARS = ("SUPABASE_HOST", "SUPABASE_USER", "SUPABASE_PASSWORD")


def find_env_file(start: Path | None = None) -> Path | None:
    """Search for a .env file from `start` (default: cwd) upward to the filesystem root."""
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        env_file = candidate / ".env"
        if env_file.exists():
            return env_file
    return None


def load_dotenv(path: Path | None = None, override: bool = False) -> dict[str, str]:
    """Load KEY=VALUE pairs into os.environ (setdefault semantics).

    Real environment variables win over .env unless override=True - this matches
    standard dotenv behavior and keeps CI (which exports real variables) safe from
    a stray local file.
    """
    env_file = path or find_env_file()
    loaded: dict[str, str] = {}
    if env_file is None:
        return loaded
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        loaded[key] = value
        os.environ.setdefault(key, value) if not override else os.environ.update({key: value})
    return loaded


def connect(role: str | None = None) -> psycopg.Connection:
    """Open a validated TLS connection; raises KeyError naming the missing variable.

    role=None (default): SUPABASE_USER/SUPABASE_PASSWORD - administrative and
    migration contexts. role="role_training": the OPERATIONAL training identity -
    the user name is the role itself and the password comes from
    SUPABASE_TRAINING_PASSWORD; the training pipeline never needs deployment or
    registry-owner credentials."""
    load_dotenv()
    if role is None:
        missing = [v for v in _REQUIRED_VARS if not os.environ.get(v)]
        if missing:
            raise KeyError(
                f"missing Supabase connection variables: {missing} (see .env.example)"
            )
        user = os.environ["SUPABASE_USER"]
        password = os.environ["SUPABASE_PASSWORD"]
    else:
        if not os.environ.get("SUPABASE_TRAINING_PASSWORD"):
            raise KeyError(
                "missing Supabase connection variable: SUPABASE_TRAINING_PASSWORD "
                f"(required for role={role}; see .env.example)"
            )
        user = role
        password = os.environ["SUPABASE_TRAINING_PASSWORD"]
    return psycopg.connect(
        host=os.environ["SUPABASE_HOST"],
        port=int(os.environ.get("SUPABASE_PORT", "5432")),
        dbname=os.environ.get("SUPABASE_DB", "postgres"),
        user=user,
        password=password,
        sslmode=os.environ.get("SUPABASE_SSLMODE", "require"),
        options="-c statement_timeout=0",
        connect_timeout=15,
    )


def copy_frame(conn: psycopg.Connection, df: pd.DataFrame, schema: str, table: str) -> int:
    """Truncate-and-load a DataFrame into schema.table (idempotent re-runs)."""
    import io

    columns = list(df.columns)
    placeholders = ", ".join(columns)
    with conn.cursor() as cur:
        cur.execute(f"create schema if not exists {schema}")
        cur.execute(
            f"create table if not exists {schema}.{table} ("
            + ", ".join(f"{c} text" for c in columns)
            + ")"
        )
        cur.execute(f"truncate table {schema}.{table}")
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
