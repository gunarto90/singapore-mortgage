import pytest

from engine.household import Decisions, Scenario, Shocks
from engine.scenarios import baseline_of, earliest, run, shock_presets, shock_table, sweep, with_field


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


def test_shock_presets_move_with_the_purchase_month(household):
    crash = shock_presets()["Investments -35% just before purchase"]
    job = shock_presets()["You: no income 6 months after purchase"]
    for pm in (0, 12, 36):
        s = with_field(Scenario(household=household, shocks=crash), "decisions.purchase_month", pm)
        assert s.shocks.resolved(pm).market_crash_month == max(pm - 1, 0)
        assert job.resolved(pm).income[0].start_month == pm
        # the renting baseline gets the same calendar months, not month 0
        assert baseline_of(s).shocks == s.shocks.resolved(pm)


def test_when_to_buy_sweep_crashes_just_before_each_purchase(household, policy):
    crash = shock_presets()["Investments -35% just before purchase"]
    s = Scenario(household=household, shocks=crash)
    for pm in (0, 24):
        result, base, _ = run(with_field(s, "decisions.purchase_month", pm), policy)
        assert "market_crash" in result.frame.loc[max(pm - 1, 0), "events"]


def test_absolute_crash_month_cannot_be_negative():
    with pytest.raises(ValueError):
        Shocks(market_crash_pct=0.2, market_crash_month=-1)
