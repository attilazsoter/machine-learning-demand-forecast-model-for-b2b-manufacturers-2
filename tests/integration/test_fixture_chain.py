"""Pure-python integration test: the whole Python chain (raw Kaggle-shaped strings ->
normalize -> monthly demand -> causal supply simulation) on the controlled fixture.
Runs everywhere - no database, no network."""

import pandas as pd
import pytest

import fixture_factory


@pytest.fixture
def raw_fixture():
    return fixture_factory.build_all()


def test_audit_demand_reproduces_dense_input(raw_fixture):
    # independent re-derivation of the dense panel - the pieces check each other
    raw, supply, _ = raw_fixture
    dense = _dense_monthly(raw)
    merged = supply.merge(dense, on=["product_code", "month"], how="left")
    assert (merged["demand_monthly_units"] == merged["total_demand"]).all()


def test_high_season_is_top4_increasing_pattern(raw_fixture):
    # Product_B's demand rises 10->120 within every year: top-4 = months 9..12,
    # unambiguous by construction (no tie-breaking assumptions)
    _, supply, expected = raw_fixture
    b = supply[supply["product_code"] == "Product_B"]
    flagged = set(b[b["high_season"] == 1]["month"].dt.month.unique())
    assert flagged == expected["product_b_high_season_months"]


def test_high_season_alive_in_2016_test_period(raw_fixture):
    # regression: the flag was once keyed on year-months and dead outside 2011-2015
    _, supply, _ = raw_fixture
    b = supply[supply["product_code"] == "Product_B"]
    dec_2016 = b[(b["month"].dt.year == 2016) & (b["month"].dt.month == 12)]
    assert dec_2016["high_season"].iloc[0] == 1


def test_returns_only_month_floors_to_zero(raw_fixture):
    _, supply, expected = raw_fixture
    a_jun14 = supply[
        (supply["product_code"] == "Product_A")
        & (supply["month"] == expected["product_a_returns_month"])
    ]
    assert a_jun14["demand_monthly_units"].iloc[0] == 0.0


def test_intermittent_product_zero_filled(raw_fixture):
    _, supply, expected = raw_fixture
    c = supply[supply["product_code"] == "Product_C"]
    assert len(c) == expected["n_months"]
    gap = c[c["month"] == expected["product_c_first_gap"]]
    assert gap["demand_monthly_units"].iloc[0] == 0.0


def test_simulation_is_deterministic(raw_fixture):
    from demand_forecast import kaggle_data, simulate

    raw, supply, _ = raw_fixture
    second = simulate.build_attributes(kaggle_data.normalize(raw))
    pd.testing.assert_frame_equal(supply, second)


def _dense_monthly(raw: pd.DataFrame) -> pd.DataFrame:
    """Independent re-derivation of the dense monthly panel (deliberately NOT the
    pipeline's own monthly_demand - integration means the pieces check each other)."""
    from demand_forecast import kaggle_data

    norm = kaggle_data.normalize(raw)
    norm = norm[norm["order_date"].notna()]
    norm = norm.assign(month=norm["order_date"].dt.to_period("M").dt.to_timestamp())
    summed = norm.groupby(["product_code", "month"])["order_demand"].sum()
    products = sorted(norm["product_code"].unique())
    months = pd.period_range("2011-01", "2016-12", freq="M").to_timestamp()
    grid = pd.MultiIndex.from_product([products, months], names=["product_code", "month"])
    return summed.reindex(grid, fill_value=0).reset_index(name="total_demand")
