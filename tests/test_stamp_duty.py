import pytest

from engine.stamp_duty import absd, bsd, dutiable_value


def test_reference_flat(policy):
    sd = policy.stamp_duty
    assert bsd(600_000, 600_000, sd) == pytest.approx(12_600)
    assert absd(600_000, 600_000, sd.absd_pr_first) == pytest.approx(30_000)


@pytest.mark.parametrize(
    "amount, expected",
    [
        (100_000, 1_000),
        (180_000, 1_800),
        (360_000, 5_400),
        (1_000_000, 24_600),
        (1_500_000, 44_600),
        (3_000_000, 119_600),
        (4_000_000, 179_600),
    ],
)
def test_bsd_tier_boundaries(policy, amount, expected):
    assert bsd(amount, amount, policy.stamp_duty) == pytest.approx(expected)


def test_duty_uses_higher_of_price_and_valuation(policy):
    assert dutiable_value(700_000, 680_000) == 700_000
    assert bsd(680_000, 700_000, policy.stamp_duty) == bsd(700_000, 700_000, policy.stamp_duty)
