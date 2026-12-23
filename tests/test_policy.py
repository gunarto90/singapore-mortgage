from datetime import date

import pytest
from pydantic import ValidationError

from engine.policy import CpfBand, load_policy


def test_loads_default_policy():
    p = load_policy()
    assert isinstance(p.checked_on, date)
    assert p.loan.ltv_high == 0.75
    assert p.loan.ltv_high_max_tenure == 25
    assert p.stamp_duty.bsd_tiers[0] == (180000, 0.01)
    assert p.stamp_duty.bsd_tiers[-1] == (None, 0.06)
    assert p.income_tax.brackets[0] == (20000, 0.0)


def test_cpf_band_above_70():
    band = load_policy().cpf.age_bands[-1]
    assert (band.employee, band.total, band.oa, band.sa) == (0.05, 0.125, 0.01, 0.01)


def test_cpf_bands_are_ordered_by_age():
    ages = [b.max_age for b in load_policy().cpf.age_bands]
    assert ages == sorted(ages)


def test_cpf_band_rejects_shares_that_do_not_add_up():
    with pytest.raises(ValidationError):
        CpfBand(max_age=35, employee=0.2, total=0.37, oa=0.23, sa=0.06, ma=0.07)


def test_citizen_rules_load():
    p = load_policy()
    assert p.stamp_duty.absd_sc_first == 0.0
    assert (p.hdb_loan.rate, p.hdb_loan.ltv, p.hdb_loan.income_ceiling) == (0.026, 0.75, 16000)
    assert p.grants.family_grant.small_sc_sc == 80000
    bands = p.grants.ehg_bands
    assert bands[0] == (1500, 120000) and bands[-1] == (9000, 5000)
    assert [b[0] for b in bands] == sorted(b[0] for b in bands)
    assert bands[-1][0] == p.grants.ehg_income_ceiling
