import pytest

from engine.tax import annual_income_tax


@pytest.mark.parametrize(
    "chargeable, expected",
    [
        (0, 0),
        (20_000, 0),
        (30_000, 200),
        (40_000, 550),
        (80_000, 3_350),
        (120_000, 7_950),
        (160_000, 13_950),
        (200_000, 21_150),
        (1_000_000, 199_150),
        (1_100_000, 223_150),
    ],
)
def test_bracket_boundaries(policy, chargeable, expected):
    assert annual_income_tax(chargeable, 0, 0, policy.income_tax) == pytest.approx(expected)


def test_cpf_and_reliefs_reduce_chargeable_income(policy):
    # 100k gross - 15k employee CPF - 5k reliefs = 80k chargeable
    assert annual_income_tax(100_000, 15_000, 5_000, policy.income_tax) == pytest.approx(3_350)


def test_never_negative(policy):
    assert annual_income_tax(10_000, 20_000, 5_000, policy.income_tax) == 0
