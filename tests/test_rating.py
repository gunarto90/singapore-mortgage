import pytest

from engine.household import Decisions, Property, RatingThresholds, Scenario
from engine.rating import milestones, rate
from engine.scenarios import run

T = RatingThresholds()


@pytest.mark.parametrize(
    "args, expected",
    [
        ((False, 9, 0.1, 0, 0), "Not feasible"),
        ((True, 2.9, 0.1, 0, 0), "Stretched"),
        ((True, 6, 0.31, 0, 0), "Stretched"),
        ((True, 6, 0.1, 1, 0), "Stretched"),
        ((True, 6, 0.1, 0, 1), "Stretched"),
        ((True, 4, 0.1, 0, 0), "Acceptable"),
        ((True, 6, 0.25, 0, 0), "Acceptable"),
        ((True, 6, 0.2, 0, 0), "Comfortable"),
    ],
)
def test_rate(args, expected):
    assert rate(*args, T) == expected


def test_milestones_inside_horizon(household):
    s = Scenario(household=household)
    marks = milestones(s)
    assert marks["year_5"] == 59
    assert marks["age_55"] == round((55 - 32) * 12) - 1
    assert marks["end"] == s.horizon_months() - 1


def test_summary_for_reference_purchase(household, policy):
    s = Scenario(household=household, property=Property(), decisions=Decisions(purchase_month=0))
    _, _, summary = run(s, policy)
    assert summary.feasible
    assert summary.loan == pytest.approx(450_000)
    assert summary.binding_limit == "LTV"
    assert summary.instalment > 0
    assert summary.total_interest > 0
    assert set(summary.net_worth) >= {"year_5", "year_10", "year_20", "age_55"}
    assert summary.cpf_refund_on_sale[5] > summary.upfront["cpf_you"]
    assert summary.rating in {"Comfortable", "Acceptable", "Stretched"}


def test_smaller_loan_lowers_min_liquid_months(household, policy):
    full = Scenario(household=household, property=Property(), decisions=Decisions(purchase_month=0))
    small = Scenario(household=household, property=Property(),
                     decisions=Decisions(purchase_month=0, loan_amount=300_000))
    assert run(small, policy)[2].min_liquid_months < run(full, policy)[2].min_liquid_months


def test_buffer_setting_does_not_change_liquid_months(household, policy):
    out = {}
    for months in (3, 6):
        hh = household.model_copy(update={"buffer_months": months})
        s = Scenario(household=hh, property=Property(), decisions=Decisions(purchase_month=0))
        summary = run(s, policy)[2]
        out[months] = (summary.min_liquid_months, summary.rating)
    assert out[3][0] == pytest.approx(out[6][0], rel=0.01)  # differs only by ETF growth on invested cash
    assert out[3][1] == out[6][1]


def test_summary_infeasible(household, policy):
    s = Scenario(household=household, decisions=Decisions(purchase_month=0, loan_amount=900_000))
    _, _, summary = run(s, policy)
    assert summary.rating == "Not feasible"
    assert summary.reasons
