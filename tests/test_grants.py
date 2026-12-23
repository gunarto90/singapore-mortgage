import pytest

from engine.cpf import lease_factor
from engine.grants import ehg_amount, grants_for


def test_lease_factor(policy):
    assert lease_factor(70, 30, policy.cpf) == 1.0          # 30 + 70 = 100 >= 95
    assert lease_factor(50, 31, policy.cpf) == pytest.approx(0.72)  # 14 years short
    assert lease_factor(19, 30, policy.cpf) == 0.0           # below the 20-year minimum


@pytest.mark.parametrize("income, expected", [
    (1_000, 120_000), (1_500, 120_000), (1_501, 110_000), (6_250, 40_000), (9_000, 5_000), (9_001, 0),
])
def test_ehg_bands(policy, income, expected):
    assert ehg_amount(income, policy.grants) == expected


def _g(policy, **kw):
    args = dict(household="sc_sc", income=6_000, flat_size="2-4 room", proximity="none",
                remaining_lease=70, youngest_age=30)
    args.update(kw)
    return grants_for(policy=policy, **args)


def test_sc_sc_small_flat_family_and_ehg(policy):
    g = _g(policy)
    assert (g.family, g.ehg, g.phg) == (80_000, 50_000, 0)
    assert g.total == 130_000


def test_sc_pr_large_flat_with_parents(policy):
    g = _g(policy, household="sc_pr", flat_size="5-room or bigger", proximity="with", income=12_000)
    assert (g.family, g.ehg, g.phg) == (40_000, 0, 30_000)   # EHG ceiling 9,000


def test_family_grant_income_ceiling_keeps_phg(policy):
    g = _g(policy, income=16_001, proximity="near")
    assert (g.family, g.ehg, g.phg) == (0, 0, 20_000)
    assert _g(policy, income=16_000).family == 80_000


def test_no_grant_household(policy):
    assert _g(policy, household=None, proximity="with").total == 0


def test_short_lease_cuts_ehg_only_and_under_20_years_cuts_all(policy):
    g = _g(policy, remaining_lease=50, youngest_age=31)       # 14 years short of 95 -> 72%
    assert g.ehg == pytest.approx(50_000 * 0.72)
    assert g.family == 80_000
    assert _g(policy, remaining_lease=20, proximity="with").total == 0   # needs MORE than 20 years
