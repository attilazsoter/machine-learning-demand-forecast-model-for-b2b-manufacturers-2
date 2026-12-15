"""Storage admission checks for training publication.

Application-level guards: they prevent ACCIDENTAL overfill by refusing publications
that would exceed the configured share of the database. PostgreSQL community edition
has no built-in database-size cap, so these checks are best-effort application
controls - NOT provider-enforced storage limits. Documented as exactly that.
"""

from __future__ import annotations

DEFAULT_CAP_BYTES = 419_430_400  # 80% of the Supabase free-tier 500 MiB database
INDEX_ALLOWANCE_FACTOR = 2.5  # staged bytes plus a rough index/WAL allowance


def projected_publication_bytes(staged_lines_bytes: int, staged_artifact_bytes: int) -> int:
    """Projected permanent-storage footprint of a publication, including an
    allowance for indexes and WAL churn around the bulk insert."""
    return int((staged_lines_bytes + staged_artifact_bytes) * INDEX_ALLOWANCE_FACTOR)


def admission_decision(used_bytes: int, cap_bytes: int, projected_bytes: int) -> dict:
    """Pure admission decision: pass when the projection fits the remaining
    headroom between the measured usage and the configured cap."""
    headroom = max(0, cap_bytes - used_bytes)
    status = "pass" if projected_bytes <= headroom else "refuse"
    return {
        "status": status,
        "used_bytes": used_bytes,
        "cap_bytes": cap_bytes,
        "projected_bytes": projected_bytes,
        "headroom": headroom,
    }


def measured_usage(conn) -> dict:
    """Live database size plus the per-relation sizes of the publication targets
    (indexes and TOAST included via pg_total_relation_size). Best-effort: a
    caller without per-relation visibility gets the database size only - the
    authoritative admission check runs inside the publication transaction with
    owner privileges."""
    import psycopg

    database_bytes = conn.execute(
        "select pg_database_size(current_database())"
    ).fetchone()[0]
    try:
        rows = conn.execute(
            """
            select c.relname, pg_total_relation_size(c.oid)
            from pg_class c
            join pg_namespace n on n.oid = c.relnamespace
            where n.nspname = 'forecast_output' and c.relkind = 'r'
            """
        ).fetchall()
    except psycopg.errors.InsufficientPrivilege:
        rows = []
    return {
        "database_bytes": database_bytes,
        "relations": {name: size for name, size in rows},
    }
