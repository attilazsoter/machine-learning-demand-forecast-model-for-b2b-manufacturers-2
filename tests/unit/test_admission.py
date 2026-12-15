"""Unit tests for the storage-admission decision logic (pure, no database)."""

from demand_forecast.admission import (
    DEFAULT_CAP_BYTES,
    INDEX_ALLOWANCE_FACTOR,
    admission_decision,
    projected_publication_bytes,
)


def test_default_cap_is_eighty_percent_of_free_tier_database():
    # the Supabase free-tier database is 500 MiB; the cap reserves headroom
    assert DEFAULT_CAP_BYTES == int(500 * 1024 * 1024 * 0.8)


def test_projection_scales_staged_bytes_by_allowance_factor():
    # 1000 lines x 100 bytes + a 5 MiB artifact, inflated by the index/WAL factor
    lines = 1000 * 100
    artifacts = 5 * 1024 * 1024
    projected = projected_publication_bytes(lines, artifacts)
    assert projected == int((lines + artifacts) * INDEX_ALLOWANCE_FACTOR)
    # the projection must exceed the raw staged bytes (the allowance is additive)
    assert projected > lines + artifacts


def test_admission_passes_when_projection_fits_headroom():
    decision = admission_decision(
        used_bytes=100_000_000, cap_bytes=419_430_400, projected_bytes=300_000_000
    )
    assert decision["status"] == "pass"
    assert decision["headroom"] == 419_430_400 - 100_000_000


def test_admission_passes_exactly_at_headroom_boundary():
    used, cap = 100, 1000
    projected = cap - used  # exactly the remaining headroom
    assert admission_decision(used, cap, projected)["status"] == "pass"


def test_admission_refuses_one_byte_over_headroom():
    used, cap = 100, 1000
    projected = cap - used + 1
    assert admission_decision(used, cap, projected)["status"] == "refuse"


def test_admission_refuses_when_usage_already_exceeds_cap():
    # zero (clamped) headroom: any positive projection is refused
    decision = admission_decision(used_bytes=500, cap_bytes=400, projected_bytes=1)
    assert decision["status"] == "refuse"
    assert decision["headroom"] == 0


def test_admission_passes_zero_projection_on_exhausted_headroom():
    # the boundary is inclusive (projected <= headroom): a zero-byte projection
    # passes even with no headroom - empty batches are refused by the publish
    # function's own staging check, not by admission
    decision = admission_decision(used_bytes=500, cap_bytes=400, projected_bytes=0)
    assert decision["status"] == "pass"


def test_admission_decision_reports_measurement_context():
    decision = admission_decision(used_bytes=10, cap_bytes=100, projected_bytes=50)
    assert decision == {
        "status": "pass",
        "used_bytes": 10,
        "cap_bytes": 100,
        "projected_bytes": 50,
        "headroom": 90,
    }
