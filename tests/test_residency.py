import pytest

from engine.household import Decisions
from engine.residency import absd_rate, eligibility_reasons, grant_household


def _hh(household, you, partner):
    return household.model_copy(update={
        "you": household.you.model_copy(update={"residency": you}),
        "partner": household.partner.model_copy(update={"residency": partner}),
    })


JOINT, SOLO = Decisions(owners="joint"), Decisions(owners="solo")


@pytest.mark.parametrize("you, partner, d", [
    ("pr", "pr", JOINT), ("pr", "pr", SOLO),
    ("citizen", "citizen", JOINT), ("citizen", "pr", JOINT), ("pr", "citizen", JOINT),
    ("citizen", "foreigner", SOLO),   # citizen with a foreign spouse as occupier
    ("pr", "citizen", SOLO),          # PR owner, citizen spouse as occupier
])
def test_allowed_households(household, you, partner, d):
    assert eligibility_reasons(_hh(household, you, partner), d) == []


def test_foreigner_cannot_own(household):
    reasons = eligibility_reasons(_hh(household, "citizen", "foreigner"), JOINT)
    assert reasons and "foreigner cannot own" in reasons[0]
    assert eligibility_reasons(_hh(household, "foreigner", "citizen"), SOLO)


def test_pr_owner_needs_a_citizen_or_pr_partner(household):
    reasons = eligibility_reasons(_hh(household, "pr", "foreigner"), SOLO)
    assert reasons and "PR" in reasons[0]


@pytest.mark.parametrize("you, partner, d, expected", [
    ("pr", "pr", JOINT, 0.05),
    ("pr", "pr", SOLO, 0.05),
    ("citizen", "citizen", JOINT, 0.0),
    ("citizen", "pr", JOINT, 0.0),     # married SC + PR buying jointly: remission at stamping
    ("citizen", "pr", SOLO, 0.0),      # citizen owns alone
    ("pr", "citizen", SOLO, 0.05),     # PR owns alone: PR rate, no joint remission
])
def test_absd_rate(household, policy, you, partner, d, expected):
    assert absd_rate(_hh(household, you, partner), d, policy.stamp_duty) == expected


@pytest.mark.parametrize("you, partner, d, expected", [
    ("citizen", "citizen", JOINT, "sc_sc"),
    ("citizen", "pr", JOINT, "sc_pr"),
    ("pr", "citizen", JOINT, "sc_pr"),
    ("citizen", "citizen", SOLO, "sc_sc"),   # spouse is an occupier but still part of the family
    ("pr", "citizen", SOLO, None),           # the owner must be a citizen
    ("pr", "pr", JOINT, None),
    ("citizen", "foreigner", SOLO, None),    # non-resident spouse grants are not modelled
])
def test_grant_household(household, you, partner, d, expected):
    assert grant_household(_hh(household, you, partner), d) == expected
