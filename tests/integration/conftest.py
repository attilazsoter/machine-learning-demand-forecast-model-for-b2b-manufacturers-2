"""Integration-test harness: an EPHEMERAL Postgres database loaded with controlled
fixtures, on which the real dbt project + training core run end to end.

Activation: set TEST_POSTGRES_URL (e.g. postgresql://postgres:postgres@localhost:5432/postgres).
Without it the integration tests SKIP - no database is touched. In CI (Phase 7) a
Postgres service container provides the URL; locally a one-liner works:

    docker run -d --name df-it-pg -p 5433:5432 -e POSTGRES_PASSWORD=postgres postgres:16
    export TEST_POSTGRES_URL=postgresql://postgres:postgres@localhost:5433/postgres
"""

from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from pathlib import Path

import fixture_factory  # pytest adds this directory to sys.path (no __init__.py)
import pandas as pd
import psycopg
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _postgres_available() -> bool:
    return bool(os.environ.get("TEST_POSTGRES_URL"))


pytestmark = pytest.mark.skipif(
    not _postgres_available(),
    reason="set TEST_POSTGRES_URL to run integration tests (see tests/integration/conftest.py docstring)",
)


def _dbt_executable() -> str:
    local = REPO_ROOT / ".venv" / "bin" / "dbt"
    return str(local) if local.exists() else shutil.which("dbt") or "dbt"


def _run_bootstrap(conn: psycopg.Connection) -> None:
    """Execute scripts/bootstrap_supabase.sql against the ephemeral database."""
    sql_file = REPO_ROOT / "scripts" / "bootstrap_supabase.sql"
    text = "".join(
        line for line in sql_file.read_text().splitlines() if not line.strip().startswith("--")
    )
    with conn.cursor() as cur:
        for statement in [s.strip() for s in text.split(";") if s.strip()]:
            cur.execute(statement)
    conn.commit()


def _write_ci_profile(directory: Path, conninfo: dict) -> Path:
    """Generate a profiles.yml pointing dbt at the ephemeral database - no env vars,
    no secrets: CI runs against a container it owns."""
    profile = f"""
demand_plan:
  target: ci
  outputs:
    ci:
      type: postgres
      host: {conninfo["host"]}
      port: {conninfo["port"]}
      user: {conninfo["user"]}
      password: {conninfo["password"]}
      dbname: {conninfo["dbname"]}
      schema: ci_test
      sslmode: disable
      threads: 2
"""
    path = directory / "profiles.yml"
    path.write_text(profile)
    return directory


def _run_dbt(profiles_dir: Path) -> str:
    result = subprocess.run(  # noqa: PLW1510 - returncode is asserted with a custom error below
        [
            _dbt_executable(),
            "build",
            "--profiles-dir",
            str(profiles_dir),
            "--target-path",
            str(profiles_dir / "target"),
            "--threads",
            "2",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, f"dbt build failed:\n{output[-3000:]}"
    return output


@pytest.fixture(scope="session")
def conninfo() -> dict:
    """Parse TEST_POSTGRES_URL and create a fresh, uniquely named database."""
    import psycopg.conninfo

    base = psycopg.conninfo.conninfo_to_dict(os.environ["TEST_POSTGRES_URL"])
    admin = psycopg.connect(**{**base, "autocommit": True})
    test_dbname = f"df_it_{uuid.uuid4().hex[:8]}"
    with admin.cursor() as cur:
        cur.execute(f'create database "{test_dbname}"')
    admin.close()
    info = {**base, "dbname": test_dbname}
    yield info
    cleanup = psycopg.connect(**{**base, "autocommit": True})
    with cleanup.cursor() as cur:
        cur.execute(f'drop database if exists "{test_dbname}" with (force)')
    cleanup.close()


@pytest.fixture(scope="session")
def fixture_files(tmp_path_factory) -> dict:
    """Build the controlled fixture: raw Kaggle-shaped strings + generator output,
    written as CSVs ready for COPY, plus the golden expectations."""
    tmp = tmp_path_factory.mktemp("it_fixtures")
    from demand_forecast import kaggle_data, simulate

    raw = pd.DataFrame(
        fixture_factory.raw_rows(),
        columns=["Product_Code", "Warehouse", "Product_Category", "Date", "Order_Demand"],
        dtype=str,
    )
    normalized = kaggle_data.normalize(raw)

    kaggle = raw.rename(
        columns={
            "Product_Code": "product_code",
            "Warehouse": "warehouse",
            "Product_Category": "product_category",
            "Date": "order_date",
            "Order_Demand": "order_demand",
        }
    )[kaggle_data.RAW_COLUMNS]

    supply = simulate.build_attributes(normalized)
    supply_csv = supply.copy()
    supply_csv["month"] = supply_csv["month"].dt.strftime("%Y-%m-%d")

    kaggle_path = tmp / "order_history.csv"
    supply_path = tmp / "demand_attributes.csv"
    kaggle.to_csv(kaggle_path, index=False)
    supply_csv.to_csv(supply_path, index=False)
    return {
        "kaggle_path": kaggle_path,
        "supply_path": supply_path,
        "expected": fixture_factory.expected(),
        "normalized": normalized,
        "supply": supply,
    }


@pytest.fixture(scope="session")
def warehouse(conninfo, fixture_files, tmp_path_factory):
    """Full end-to-end setup on the ephemeral database:
    bootstrap -> load fixtures -> dbt build (warehouse) -> training -> dbt build (marts)."""
    from demand_forecast import data_io, train

    conn = psycopg.connect(**conninfo)
    _run_bootstrap(conn)

    kaggle = pd.read_csv(fixture_files["kaggle_path"], dtype=str)
    supply = pd.read_csv(fixture_files["supply_path"], dtype=str)
    data_io.copy_frame(conn, kaggle, "raw_kaggle", "order_history")
    data_io.copy_frame(conn, supply, "raw_supply", "demand_attributes")

    profiles_dir = _write_ci_profile(tmp_path_factory.mktemp("dbt"), conninfo)
    first_build = _run_dbt(profiles_dir)

    snapshot = train.load_snapshot(conn)
    runs, lines = train.run_training(snapshot)
    train.write_output(conn, runs, lines)

    second_build = _run_dbt(profiles_dir)
    conn.close()

    return {
        "conninfo": conninfo,
        "expected": fixture_files["expected"],
        "first_build": first_build,
        "second_build": second_build,
        "runs": runs,
    }


def query(warehouse: dict, sql: str):
    """Helper for tests: run a query on the ephemeral database."""
    with psycopg.connect(**warehouse["conninfo"]) as conn:
        return conn.execute(sql).fetchall()
