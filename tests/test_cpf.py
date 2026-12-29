import pytest

from engine.cpf import (
    additional_contribution,
    band_for,
    cpf_usage_limit,
    monthly_interest,
    ordinary_contribution,
)


def test_below_ceiling(policy):
    c = ordinary_contribution(6_000, 30, policy.cpf)
    assert c.employee == pytest.approx(1_200)
    assert c.oa == pytest.approx(1_380)
    assert c.sa == pytest.approx(360)
    assert c.ma == pytest.approx(480)
    assert c.total == pytest.approx(2_220)


def test_at_and_above_ceiling_are_equal(policy):
    at = ordinary_contribution(8_000, 30, policy.cpf)
    above = ordinary_contribution(15_000, 30, policy.cpf)
    assert at == above
    assert above.oa == pytest.approx(8_000 * 0.23)


def test_age_band_changes_allocation(policy):
    assert band_for(35, policy.cpf).oa == 0.23
    assert band_for(35.1, policy.cpf).oa == 0.21
    assert ordinary_contribution(8_000, 40, policy.cpf).oa == pytest.approx(1_680)


def test_bonus_within_aw_ceiling(policy):
    # salary 6,000: annual OW 72,000, AW cap 30,000, bonus 12,000 fully subject
    c = additional_contribution(12_000, 6_000, 30, policy.cpf)
    assert c.oa == pytest.approx(12_000 * 0.23)


def test_bonus_capped_by_aw_ceiling(policy):
    # salary 8,000: annual OW 96,000, AW cap 6,000
    c = additional_contribution(16_000, 8_000, 30, policy.cpf)
    assert c.oa == pytest.approx(6_000 * 0.23)
    assert c.employee == pytest.approx(6_000 * 0.20)


def test_monthly_interest(policy):
    assert monthly_interest(120_000, policy.cpf.oa_rate) == pytest.approx(250)


def test_usage_limit_full_when_lease_covers_to_95(policy):
    assert cpf_usage_limit(600_000, 590_000, 70, 30, policy.cpf) == pytest.approx(590_000)


def test_usage_limit_cpf_example_lease_to_age_90(policy):
    # CPF example: youngest 25, 65 years of lease left (ends at 90), S$550k -> 90% usable
    assert cpf_usage_limit(550_000, 550_000, 65, 25, policy.cpf) == pytest.approx(495_000)


def test_usage_limit_lease_to_age_80_is_70_pct(policy):
    assert cpf_usage_limit(400_000, 400_000, 50, 30, policy.cpf) == pytest.approx(280_000)


def test_no_cpf_below_minimum_lease(policy):
    assert cpf_usage_limit(300_000, 300_000, 19, 30, policy.cpf) == 0.0
