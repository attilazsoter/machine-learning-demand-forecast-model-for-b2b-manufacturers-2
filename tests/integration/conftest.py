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


ROLE_TEST_PASSWORDS = {
    "role_training": "it-training-pw",
    "role_deploy": "it-deploy-pw",
    "role_monitor": "it-monitor-pw",
    "role_reporting": "it-report-pw",
}


def _split_sql_statements(sql_text: str) -> list[str]:
    """Split a SQL script into statements, respecting line/block comments,
    single-quoted strings and dollar-quoted bodies ($$ / $tag$) — required because
    registry_foundation.sql contains PL/pgSQL function bodies full of semicolons."""
    import re

    statements: list[str] = []
    buf: list[str] = []
    i, n = 0, len(sql_text)
    in_line = in_block = in_squote = False
    dollar_tag = None
    while i < n:
        ch = sql_text[i]
        if in_line:
            buf.append(ch)
            if ch == "\n":
                in_line = False
            i += 1
            continue
        if in_block:
            buf.append(ch)
            if sql_text[i : i + 2] == "*/":
                buf.append(sql_text[i + 1])
                i += 2
                in_block = False
                continue
            i += 1
            continue
        if in_squote:
            buf.append(ch)
            if ch == "'":
                if i + 1 < n and sql_text[i + 1] == "'":
                    buf.append("'")
                    i += 2
                    continue
                in_squote = False
            i += 1
            continue
        if dollar_tag is not None:
            buf.append(ch)
            closer = f"${dollar_tag}$"
            if sql_text[i : i + len(closer)] == closer:
                buf.append(closer[1:])
                i += len(closer)
                dollar_tag = None
                continue
            i += 1
            continue
        if ch == "-" and sql_text[i : i + 2] == "--":
            in_line = True
            buf.append(ch)
            i += 1
            continue
        if ch == "/" and sql_text[i : i + 2] == "/*":
            in_block = True
            buf.append(ch)
            i += 1
            continue
        if ch == "'":
            in_squote = True
            buf.append(ch)
            i += 1
            continue
        if ch == "$":
            match = re.match(r"\$[A-Za-z_0-9]*\$", sql_text[i:])
            if match:
                dollar_tag = match.group(0)[1:-1]
                buf.append(match.group(0))
                i += len(match.group(0))
                continue
            buf.append(ch)
            i += 1
            continue
        if ch == ";":
            statement = "".join(buf).strip()
            if statement:
                statements.append(statement)
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


def _exec_script(conn: psycopg.Connection, path: Path) -> None:
    text = "".join(
        line
        for line in path.read_text().splitlines(keepends=True)
        if not line.lstrip().startswith("--")
    )
    statements = _split_sql_statements(text)
    with conn.cursor() as cur:
        for index, statement in enumerate(statements, start=1):
            try:
                cur.execute(statement)
            except Exception as exc:
                raise RuntimeError(
                    f"{path.name} statement {index}/{len(statements)} failed: {statement[:160]!r}"
                ) from exc
    conn.commit()


def _run_bootstrap(conn: psycopg.Connection) -> None:
    """Execute scripts/bootstrap_supabase.sql (source schemas + forecast_output)."""
    _exec_script(conn, REPO_ROOT / "scripts" / "bootstrap_supabase.sql")


def _run_foundation(conn: psycopg.Connection) -> None:
    """Execute scripts/registry_foundation.sql (registry objects, roles, grants).

    Runs AFTER the first dbt build: the foundation grants SELECT on marts.* tables,
    which only exist once dbt has built them."""
    _exec_script(conn, REPO_ROOT / "scripts" / "registry_foundation.sql")
    from psycopg import sql

    with conn.cursor() as cur:
        for role, password in ROLE_TEST_PASSWORDS.items():
            # utility statements cannot take bind parameters: compose client-side
            cur.execute(
                sql.SQL("alter role {} login password {}").format(
                    sql.Identifier(role), sql.Literal(password)
                )
            )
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


def _run_dbt(profiles_dir: Path, select: str | None = None) -> str:
    command = [
        _dbt_executable(),
        "build",
        "--profiles-dir",
        str(profiles_dir),
        "--target-path",
        str(profiles_dir / "target"),
        "--threads",
        "2",
    ]
    if select is not None:
        command += ["--select", select]
    result = subprocess.run(  # noqa: PLW1510 - returncode is asserted with a custom error below
        command,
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
    """Parse TEST_POSTGRES_URL and create a fresh, uniquely named database.

    Fail-closed: the URL must reference an APPROVED local loopback address and port
    (127.0.0.1:5433) — any other host or port is refused, so the tests can never
    reach the live system or anything external."""
    import psycopg.conninfo

    approved_hosts = {"127.0.0.1", "localhost", "::1"}
    approved_port = "5433"

    raw = os.environ["TEST_POSTGRES_URL"]
    base = psycopg.conninfo.conninfo_to_dict(raw)
    host = str(base.get("host", ""))
    port = str(base.get("port", "5432"))
    if host not in approved_hosts:
        raise RuntimeError(
            f"TEST_POSTGRES_URL host {host!r} is not an approved local loopback "
            f"address {sorted(approved_hosts)} - refusing (fail-closed)"
        )
    if port != approved_port:
        raise RuntimeError(
            f"TEST_POSTGRES_URL port must be {approved_port} (the approved local "
            f"binding), got {port!r} - refusing (fail-closed)"
        )
    admin = psycopg.connect(**{**base, "autocommit": True})
    test_dbname = f"df_it_{uuid.uuid4().hex[:8]}"
    with admin.cursor() as cur:
        cur.execute(f'create database "{test_dbname}"')
    admin.close()
    info = {**base, "dbname": test_dbname}
    check = psycopg.connect(**info)
    actual = check.execute("select current_database()").fetchone()[0]
    check.close()
    if actual != test_dbname:
        raise RuntimeError(f"ephemeral database not positively identified: connected to {actual!r}")
    yield info
    cleanup = psycopg.connect(**{**base, "autocommit": True})
    with cleanup.cursor() as cur:
        cur.execute(f'drop database if exists "{test_dbname}" with (force)')
    cleanup.close()


_AUTHORIZED_TEST_ENV: dict[str, str] = {}
_CRED_STATE_AT_START: dict[str, str | None] = {}


def pytest_configure(config):
    """Snapshot the test environment at session start: DF_SCRUBBED=1 arms the
    sanitized-run guard, TEST_POSTGRES_URL is the ONE authorized extra variable
    (the ephemeral connection string), and the credential variables are recorded
    so the session-finish guard can detect anything that APPEARED mid-run."""
    _AUTHORIZED_TEST_ENV.update(
        {k: v for k, v in os.environ.items() if k in ("TEST_POSTGRES_URL", "DF_SCRUBBED")}
    )
    _CRED_STATE_AT_START.update(
        {
            name: os.environ.get(name)
            for name in (
                "SUPABASE_HOST",
                "SUPABASE_PORT",
                "SUPABASE_DB",
                "SUPABASE_USER",
                "SUPABASE_PASSWORD",
                "KAGGLE_USERNAME",
                "KAGGLE_KEY",
            )
        }
    )


def pytest_sessionfinish(session, exitstatus):
    """Sanitized-run guard (DF_SCRUBBED=1): fails if a credential variable APPEARED
    during the session - i.e. something loaded the canonical .env or another secret
    source mid-run. Variables already present at session start (a stale shell) are
    reported as pre-existing, not as a test failure."""
    if os.environ.get("DF_SCRUBBED") != "1":
        return
    sensitive = (
        "SUPABASE_HOST",
        "SUPABASE_PORT",
        "SUPABASE_DB",
        "SUPABASE_USER",
        "SUPABASE_PASSWORD",
        "KAGGLE_USERNAME",
        "KAGGLE_KEY",
    )
    appeared = [
        name
        for name in sensitive
        if _CRED_STATE_AT_START.get(name) in (None, "") and os.environ.get(name)
    ]
    if appeared:
        raise RuntimeError(
            f"sanitized-run violation: credential variables appeared during the test "
            f"session: {appeared} (the canonical .env must never be loaded during tests)"
        )
    pre_existing = [
        name for name in sensitive if _CRED_STATE_AT_START.get(name) and os.environ.get(name)
    ]
    if pre_existing:
        print(
            f"NOTE: credential variables were already present in the shell before the "
            f"test run (not loaded by the tests): {pre_existing}"
        )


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


def _clean_tree_provenance(snapshot, tmp_dir):
    """Build deployment-eligible provenance (git_dirty=False) from a local,
    credential-free Git snapshot of the ACTUALLY-EXECUTED code and lockfile."""
    import shutil

    from demand_forecast import train as _train

    repo_root = Path(__file__).resolve().parents[2]
    repo = tmp_dir / "clean-snapshot-repo"
    (repo / "src/demand_forecast").mkdir(parents=True)
    for rel in (
        "src/demand_forecast/__init__.py",
        "src/demand_forecast/train.py",
        "src/demand_forecast/evaluate.py",
        "src/demand_forecast/data_io.py",
        "src/demand_forecast/admission.py",
        "uv.lock",
    ):
        shutil.copyfile(repo_root / rel, repo / rel)

    def git(args):
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()

    git(["init", "-q"])
    git(["config", "user.email", "fixture@example.invalid"])
    git(["config", "user.name", "fixture"])
    git(["add", "-A"])
    git(["commit", "-qm", "clean-tree fixture snapshot"])
    return _train.capture_provenance(snapshot, repo_root=repo)


def _provision_warehouse(info: dict, fixture_files: dict, tmp_path_factory) -> tuple[dict, Path]:
    """Provision a complete warehouse inside an ALREADY-CREATED database:
    bootstrap -> load fixtures -> dbt build (warehouse) -> registry foundation ->
    training (legacy write_output) -> dbt build (marts). Used by the shared
    `warehouse` fixture and by the isolated `serving_warehouse` fixture."""
    from demand_forecast import data_io, train

    conn = psycopg.connect(**info)
    _run_bootstrap(conn)

    kaggle = pd.read_csv(fixture_files["kaggle_path"], dtype=str)
    supply = pd.read_csv(fixture_files["supply_path"], dtype=str)
    data_io.copy_frame(conn, kaggle, "raw_kaggle", "order_history")
    data_io.copy_frame(conn, supply, "raw_supply", "demand_attributes")

    profiles_dir = _write_ci_profile(tmp_path_factory.mktemp("dbt"), info)

    # Step 8.3: the foundation runs BEFORE the first dbt build - the 8.3 staging
    # layer reads v_model_registry_metadata (foundation-created), and the
    # foundation now creates the reporting schemas itself. Table-level SELECT
    # grants come from dbt's +grants config on every build.
    _run_foundation(conn)

    first_build = _run_dbt(profiles_dir)

    snapshot = train.load_snapshot(conn)
    runs, lines = train.run_training(snapshot)
    train.write_output(conn, runs, lines)
    trained_run_id = conn.execute(
        "select run_id from forecast_output.forecast_runs limit 1"
    ).fetchone()[0]

    second_build = _run_dbt(profiles_dir)
    conn.close()

    result = {
        "conninfo": info,
        "expected": fixture_files["expected"],
        "first_build": first_build,
        "second_build": second_build,
        "runs": runs,
        "trained_run_id": trained_run_id,
        "role_passwords": ROLE_TEST_PASSWORDS,
    }
    return result, profiles_dir


@pytest.fixture(scope="session")
def warehouse(conninfo, fixture_files, tmp_path_factory):
    """Full end-to-end setup on the ephemeral database (see _provision_warehouse)."""
    result, _profiles_dir = _provision_warehouse(conninfo, fixture_files, tmp_path_factory)
    return result


@pytest.fixture(scope="session")
def serving_warehouse(conninfo, fixture_files, tmp_path_factory):
    """A SECOND disposable database for the 8.2c serving tests.

    Published and registered training runs are immutable (database-enforced), so
    the serving scenarios - which publish additional runs and rebuild the marts -
    must not run against the shared `warehouse` (they would pollute it and
    depend on execution order). This fixture provisions an independent
    throwaway database with the identical lifecycle and drops it on teardown."""
    import psycopg.conninfo

    base = {k: v for k, v in conninfo.items() if k != "dbname"}
    admin = psycopg.connect(**{**base, "dbname": "postgres", "autocommit": True})
    serving_dbname = f"df_it_{uuid.uuid4().hex[:8]}"
    with admin.cursor() as cur:
        cur.execute(f'create database "{serving_dbname}"')
    admin.close()

    serving_info = {**conninfo, "dbname": serving_dbname}
    result, profiles_dir = _provision_warehouse(serving_info, fixture_files, tmp_path_factory)
    result["profiles_dir"] = profiles_dir

    from demand_forecast import train as _train

    conn = psycopg.connect(**result["conninfo"])
    snapshot = _train.load_snapshot(conn)
    conn.close()
    # deployment-eligible provenance: the canonical working tree is dirty during
    # development and the promotion gate refuses dirty-tree candidates, so the
    # serving tests promote runs published under a local, credential-free Git
    # snapshot of the executed code
    result["clean_provenance"] = _clean_tree_provenance(
        snapshot, tmp_path_factory.mktemp("clean-repo")
    )

    def rebuild(selector: str = "int_active_model_run+ rpt_registry_state") -> str:
        """Coordinated rebuild: the selector covers the active-identity
        selection, both comparative reporting chains, the production mart and
        the registry-state reporting mart, in dbt's dependency order."""
        return _run_dbt(profiles_dir, select=selector)

    result["rebuild"] = rebuild
    yield result

    cleanup = psycopg.connect(**{**base, "dbname": "postgres", "autocommit": True})
    with cleanup.cursor() as cur:
        cur.execute(f'drop database if exists "{serving_dbname}" with (force)')
    cleanup.close()


@pytest.fixture(scope="session")
def unpromoted_warehouse(conninfo, fixture_files, tmp_path_factory):
    """A THIRD disposable database in the post-provisioning state: one published
    (never registered) harness run, an EMPTY registry, and a completed mart
    build. This is the permanent no-active-model state the serving tests for
    "publication is not deployment" need - order-independent, because no test
    ever promotes anything here."""
    admin = psycopg.connect(
        **{
            **{k: v for k, v in conninfo.items() if k != "dbname"},
            "dbname": "postgres",
            "autocommit": True,
        }
    )
    dbname = f"df_it_{uuid.uuid4().hex[:8]}"
    with admin.cursor() as cur:
        cur.execute(f'create database "{dbname}"')
    admin.close()

    info = {**conninfo, "dbname": dbname}
    result, profiles_dir = _provision_warehouse(info, fixture_files, tmp_path_factory)
    result["profiles_dir"] = profiles_dir

    from demand_forecast import train as _train

    conn = psycopg.connect(**result["conninfo"])
    snapshot = _train.load_snapshot(conn)
    conn.close()
    result["clean_provenance"] = _clean_tree_provenance(
        snapshot, tmp_path_factory.mktemp("clean-repo")
    )

    def rebuild(selector: str = "int_active_model_run+") -> str:
        return _run_dbt(profiles_dir, select=selector)

    result["rebuild"] = rebuild

    yield result

    cleanup = psycopg.connect(
        **{
            **{k: v for k, v in conninfo.items() if k != "dbname"},
            "dbname": "postgres",
            "autocommit": True,
        }
    )
    with cleanup.cursor() as cur:
        cur.execute(f'drop database if exists "{dbname}" with (force)')
    cleanup.close()


@pytest.fixture(scope="function")
def boundary_warehouse(conninfo, fixture_files, tmp_path_factory):
    """A FUNCTION-scoped disposable database for the degradation-threshold
    boundary test: the test deliberately adjusts a registered metric (the
    monitoring surface's documented input), which must never leak into the
    shared session warehouses. Fresh database, provisioned and dropped per
    test - order-independent by construction."""
    base = {k: v for k, v in conninfo.items() if k != "dbname"}
    admin = psycopg.connect(**{**base, "dbname": "postgres", "autocommit": True})
    dbname = f"df_it_{uuid.uuid4().hex[:8]}"
    with admin.cursor() as cur:
        cur.execute(f'create database "{dbname}"')
    admin.close()

    info = {**conninfo, "dbname": dbname}
    result, profiles_dir = _provision_warehouse(info, fixture_files, tmp_path_factory)
    result["profiles_dir"] = profiles_dir

    from demand_forecast import train as _train

    conn = psycopg.connect(**result["conninfo"])
    snapshot = _train.load_snapshot(conn)
    conn.close()
    result["clean_provenance"] = _clean_tree_provenance(
        snapshot, tmp_path_factory.mktemp("clean-repo")
    )

    def rebuild(selector: str = "int_active_model_run+ rpt_registry_state") -> str:
        return _run_dbt(profiles_dir, select=selector)

    result["rebuild"] = rebuild
    yield result

    cleanup = psycopg.connect(**{**base, "dbname": "postgres", "autocommit": True})
    with cleanup.cursor() as cur:
        cur.execute(f'drop database if exists "{dbname}" with (force)')
    cleanup.close()


@pytest.fixture(scope="session")
def empty_warehouse(conninfo, fixture_files, tmp_path_factory):
    """Warehouse-layer-only database (bootstrap + fixtures + first dbt build),
    NO training: the pre-training state in which no published runs exist. The
    8.2c serving marts must build successfully and be empty here. Runs in its
    OWN throwaway database - the shared conninfo database is already fully
    provisioned by the `warehouse` fixture when tests run later in a session."""
    from demand_forecast import data_io

    base = {k: v for k, v in conninfo.items() if k != "dbname"}
    admin = psycopg.connect(**{**base, "dbname": "postgres", "autocommit": True})
    empty_dbname = f"df_it_{uuid.uuid4().hex[:8]}"
    with admin.cursor() as cur:
        cur.execute(f'create database "{empty_dbname}"')
    admin.close()

    info = {**conninfo, "dbname": empty_dbname}
    conn = psycopg.connect(**info)
    _run_bootstrap(conn)
    kaggle = pd.read_csv(fixture_files["kaggle_path"], dtype=str)
    supply = pd.read_csv(fixture_files["supply_path"], dtype=str)
    data_io.copy_frame(conn, kaggle, "raw_kaggle", "order_history")
    data_io.copy_frame(conn, supply, "raw_supply", "demand_attributes")
    profiles_dir = _write_ci_profile(tmp_path_factory.mktemp("dbt-empty"), info)
    _run_foundation(conn)
    first_build = _run_dbt(profiles_dir)
    conn.close()
    yield {
        "conninfo": info,
        "first_build": first_build,
        "profiles_dir": profiles_dir,
        "role_passwords": ROLE_TEST_PASSWORDS,
    }

    cleanup = psycopg.connect(**{**base, "dbname": "postgres", "autocommit": True})
    with cleanup.cursor() as cur:
        cur.execute(f'drop database if exists "{empty_dbname}" with (force)')
    cleanup.close()


@pytest.fixture(scope="session")
def connect_as(warehouse: dict):
    """Fixture: connect to the ephemeral database AS one of the operational roles.

    autocommit=True: every statement commits immediately, so a failed function call
    can never leave an aborted transaction holding the registry advisory lock (the
    hang class observed in earlier runs). Tests needing multi-statement transactions
    open explicit BEGIN blocks on their own connections."""

    def _connect(role: str) -> psycopg.Connection:
        info = dict(warehouse["conninfo"])
        info["user"] = role
        info["password"] = warehouse["role_passwords"][role]
        conn = psycopg.connect(**info)
        conn.autocommit = True
        return conn

    return _connect


def query(warehouse: dict, sql: str):
    """Helper for tests: run a query on the ephemeral database."""
    with psycopg.connect(**warehouse["conninfo"]) as conn:
        return conn.execute(sql).fetchall()
