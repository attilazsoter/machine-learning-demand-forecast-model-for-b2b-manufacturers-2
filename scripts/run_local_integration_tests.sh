#!/usr/bin/env bash
# Local integration-test runner: ephemeral PostgreSQL 17 container + sanitized pytest.
#
# Safeguards implemented:
#   - docker engine endpoint must be LOCAL (unix socket / named pipe); ssh/tcp refused
#   - container-name and port conflicts abort before anything starts
#   - postgres:17 must already be cached locally (--pull=never)
#   - exact container ID captured once; readiness, inspection and cleanup use it
#   - bounded, wall-clock-enforced readiness check
#   - pytest runs from an isolated workspace via env -i (allowlisted environment:
#     PATH, HOME, DF_SCRUBBED, TEST_POSTGRES_URL only) — the canonical .env is
#     unreachable, and DF_SCRUBBED=1 arms the conftest guard that fails the run if
#     any credential variable appears
#   - overall wall-clock timeout on pytest; cleanup runs on exit, failure, timeout
#     and interruption; the pytest exit code is preserved and cleanup failures are
#     reported loudly (never masked as success)
#
# Usage: scripts/run_local_integration_tests.sh
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
PYTEST="$REPO/.venv/bin/pytest"
DB_PORT=5433
CONTAINER="df-it-pg"
WORKSPACE="/tmp/df-workspace"
READINESS_DEADLINE_SECS=30
TEST_TIMEOUT_SECS=900

fail() { echo "FAIL: $*" >&2; exit 1; }

# ─── 0. docker engine must be local ─────────────────────────────────────────
# (endpoint shape varies across docker versions; ssh:// and tcp:// are remote)
ENDPOINT_JSON="$(docker context inspect --format '{{json .Endpoints}}' 2>/dev/null || echo '{}')"
case "$ENDPOINT_JSON" in
  *ssh://*|*tcp://*) fail "docker engine endpoint is remote: $ENDPOINT_JSON" ;;
  *) echo "docker engine endpoint: local ($ENDPOINT_JSON)" ;;
esac
docker info > /dev/null 2>&1 || fail "docker daemon not reachable"

# ─── 1. conflict checks (abort on conflict — never modify existing resources) ─
test "$(docker ps -a --format '{{.Names}}' | grep -cx "$CONTAINER")" = "0" \
  || fail "container name conflict: '$CONTAINER' already exists"
if ss -ltn | grep -q ":${DB_PORT} "; then
  fail "port conflict: ${DB_PORT} is already bound"
fi

# ─── 2. image must already be cached locally (--pull=never) ──────────────────
docker image inspect postgres:17 > /dev/null 2>&1 \
  || fail "postgres:17 is not cached locally - downloading requires separate approval"

# ─── 3. start container; capture and verify the exact ID ─────────────────────
DF_PG_PASSWORD="$(openssl rand -hex 16)"
DF_CID="$(docker run -d --pull=never --name "$CONTAINER" \
  -p "127.0.0.1:${DB_PORT}:5432" \
  -e POSTGRES_USER=df_test -e POSTGRES_PASSWORD="$DF_PG_PASSWORD" -e POSTGRES_DB=postgres \
  --memory 512m --cpus 1 \
  postgres:17)" || fail "container start failed"
echo "container id: $DF_CID"
docker inspect -f 'image={{.Config.Image}} name={{.Name}}' "$DF_CID"
docker port "$CONTAINER"

CLEANED=0
cleanup() {
  if [ "${CLEANED:-0}" = "0" ] && [ -n "${DF_CID:-}" ]; then
    docker rm -f -v "$DF_CID" > /dev/null 2>&1
    if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
      echo "CLEANUP FAILURE: container $DF_CID is still present" >&2
    else
      CLEANED=1
      echo "cleanup complete: container $DF_CID and its anonymous volumes removed"
    fi
  fi
}
trap cleanup EXIT INT TERM

# ─── 4. bounded readiness check (wall-clock deadline) ────────────────────────
DEADLINE=$((SECONDS + READINESS_DEADLINE_SECS))
until docker exec "$CONTAINER" pg_isready -U df_test -d postgres > /dev/null 2>&1; do
  if [ "$SECONDS" -ge "$DEADLINE" ]; then
    fail "postgres not ready within ${READINESS_DEADLINE_SECS}s (wall-clock deadline)"
  fi
  sleep 1
done
echo "postgres ready"

# ─── 5. sanitized, bounded pytest: all 98 tests ──────────────────────────────
# (50 unit + 6 chain + 13 golden + 29 registry — run from an isolated workspace
#  whose directory tree contains no .env file reachable by the pipeline)
rm -rf "$WORKSPACE"
mkdir -p "$WORKSPACE"
cd "$WORKSPACE"
env -i \
  PATH="$PATH" \
  HOME="$HOME" \
  PYTHONUNBUFFERED=1 \
  DF_SCRUBBED=1 \
  TEST_POSTGRES_URL="postgresql://df_test:${DF_PG_PASSWORD}@127.0.0.1:${DB_PORT}/postgres" \
  timeout "$TEST_TIMEOUT_SECS" "$PYTEST" -v "$REPO/tests"
PYTEST_RC=$?
echo "pytest exit code: $PYTEST_RC"

# ─── 6. cleanup (verified container + anonymous volumes) ─────────────────────
trap - EXIT INT TERM
cleanup
if [ "$CLEANED" != "1" ]; then
  echo "CLEANUP FAILURE: see message above - not reporting success" >&2
  exit 90
fi
exit "$PYTEST_RC"
