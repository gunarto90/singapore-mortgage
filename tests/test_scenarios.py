import pytest

from engine.household import Decisions, Scenario
from engine.scenarios import baseline_of, earliest, run, shock_table, sweep, with_field


def test_with_field_revalidates(household):
    s = Scenario(household=household)
    assert with_field(s, "decisions.tenure_years", 20).decisions.tenure_years == 20
    with pytest.raises(ValueError):
        with_field(s, "decisions.tenure_years", 40)
    with pytest.raises(KeyError):
        with_field(s, "decisions.nope", 1)


def test_baseline_has_no_purchase(household):
    assert baseline_of(Scenario(household=household)).decisions.purchase_month is None


def test_timing_sweep_and_earliest(household, policy):
    s = Scenario(household=household)
    df = sweep(s, "decisions.purchase_month", [0, 12, 24], policy)
    assert list(df["value"]) == [0, 12, 24]
    assert {"rating", "net_worth_end", "vs_rent_end"} <= set(df.columns)
    first = earliest(df, df["rating"].iloc[0])
    assert first == 0


def test_rate_sweep_changes_interest(household, policy):
    s = Scenario(household=household, decisions=Decisions(purchase_month=0))
    df = sweep(s, "decisions.rate_float", [0.02, 0.045], policy)
    assert df.loc[1, "total_interest"] > df.loc[0, "total_interest"]


def test_loan_amount_sweep_smaller_loan_sells_more_etf(household, policy):
    s = Scenario(household=household, decisions=Decisions(purchase_month=0))
    df = sweep(s, "decisions.loan_amount", [450_000, 300_000], policy)
    assert df.loc[1, "upfront_etf"] > df.loc[0, "upfront_etf"]


def test_shock_table_has_all_presets(household, policy):
    s = Scenario(household=household, decisions=Decisions(purchase_month=6))
    df = shock_table(s, policy)
    assert len(df) == 6
    assert df.loc[0, "shock"] == "No shock"
