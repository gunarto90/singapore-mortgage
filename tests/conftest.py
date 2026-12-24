from pathlib import Path

import pytest

from engine.household import Household, Person, load_household
from engine.policy import load_policy

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "household.example.yaml"


@pytest.fixture
def policy():
    return load_policy()


@pytest.fixture
def household() -> Household:
    return load_household(EXAMPLE)


@pytest.fixture
def make_person():
    def _make(**overrides) -> Person:
        base = dict(residency="pr", age=32, gross_monthly_income=8000, bonus_months=0, cpf_oa=50000)
        base.update(overrides)
        return Person(**base)

    return _make
