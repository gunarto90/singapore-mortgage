import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from engine.household import Decisions, IncomeShock, Person, Property, Scenario, load_household, save_household


def test_example_household_loads(household):
    assert household.you.age == 32
    assert household.partner.gross_monthly_income == 7000
    assert household.rent == 3000


def test_valuation_defaults_to_price():
    assert Property(price=700_000).valuation_today == 700_000
    assert Property(price=700_000, valuation=680_000).valuation_today == 680_000


def test_solo_forces_full_share_and_single_owner():
    d = Decisions(owners="solo", payment_split_pct=30)
    assert d.owner_keys() == ["you"]
    assert d.share("you") == 1.0
    assert d.share("partner") == 0.0


def test_joint_split():
    d = Decisions(owners="joint", payment_split_pct=70)
    assert d.share("you") == pytest.approx(0.7)
    assert d.share("partner") == pytest.approx(0.3)


def test_cpf_cap_max_is_infinite():
    d = Decisions(cpf_downpayment_you="max", cpf_downpayment_partner=20000)
    assert d.cpf_downpayment_cap("you") == math.inf
    assert d.cpf_downpayment_cap("partner") == 20000


@pytest.mark.parametrize(
    "bad",
    [
        dict(payment_split_pct=120),
        dict(tenure_years=31),
        dict(tenure_years=4),
        dict(loan_amount=-1),
        dict(cpf_downpayment_you=-5),
        dict(purchase_month=61),
    ],
)
def test_bad_decisions_are_rejected(bad):
    with pytest.raises(ValidationError):
        Decisions(**bad)


def test_bad_person_age_rejected(household):
    data = household.model_dump()
    data["you"]["age"] = 18
    with pytest.raises(ValidationError):
        type(household).model_validate(data)


def test_horizon_runs_to_younger_person_65(household):
    s = Scenario(household=household)
    assert s.horizon_months() == math.ceil((65 - 31) * 12)


def test_income_shock_rejects_zero_months():
    with pytest.raises(ValidationError):
        IncomeShock(person="you", factor=0, start_month=0, months=0)


def test_misspelled_household_key_is_rejected(household):
    data = household.model_dump()
    data["you"]["bonus_month"] = 2  # typo for bonus_months
    with pytest.raises(ValidationError, match="bonus_month"):
        type(household).model_validate(data)


def test_unknown_decision_key_is_rejected():
    with pytest.raises(ValidationError):
        Decisions(tenure=25)  # typo for tenure_years


def test_example_household_is_citizens(household):
    assert (household.you.residency, household.partner.residency) == ("citizen", "citizen")


def test_residency_defaults_to_citizen(make_person):
    assert Person(age=30, gross_monthly_income=5000).residency == "citizen"
    with pytest.raises(ValidationError):
        make_person(residency="tourist")


def test_new_choices_have_defaults():
    assert Property().flat_size == "2-4 room"
    d = Decisions()
    assert (d.loan_type, d.proximity) == ("bank", "none")


def test_saved_household_loads_back_unchanged(household, tmp_path):
    changed = household.model_copy(update={"cash": 12_345, "you": household.you.model_copy(update={"age": 40})})
    path = tmp_path / "private_data" / "household.yaml"   # folder does not exist yet
    save_household(changed, path)
    assert load_household(path) == changed
    assert path.read_text().startswith("# ")   # explains what the file is


def test_profile_file_is_git_ignored():
    import subprocess
    root = Path(__file__).resolve().parent.parent
    ignored = subprocess.run(["git", "check-ignore", "-q", "private_data/household.yaml"], cwd=root)
    assert ignored.returncode == 0
