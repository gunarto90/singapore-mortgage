"""What citizenship and PR status mean for a resale HDB purchase: who may buy, the ABSD rate, and which
grant table applies. A foreigner cannot own an HDB flat; a citizen may buy with a foreign spouse as occupier."""

from typing import Literal

from engine.household import PEOPLE, Decisions, Household
from engine.policy import StampDutyPolicy

GrantHousehold = Literal["sc_sc", "sc_pr"]


def _owners_and_other(hh: Household, d: Decisions):
    owners = [hh.person(k) for k in d.owner_keys()]
    other = [hh.person(k) for k in PEOPLE if k not in d.owner_keys()]
    return owners, other


def eligibility_reasons(hh: Household, d: Decisions) -> list[str]:
    owners, _ = _owners_and_other(hh, d)
    if any(p.residency == "foreigner" for p in owners):
        return ["A foreigner cannot own an HDB flat; only a citizen or PR can be an owner."]
    if any(p.residency == "citizen" for p in owners):
        return []
    # PR-only owners: the household needs another citizen or PR (both PRs must have held PR for 3+ years,
    # which is assumed rather than checked).
    if any(p.residency == "foreigner" for p in (hh.you, hh.partner)):
        return ["A PR owner needs a citizen or PR spouse in the household; a foreign spouse does not qualify."]
    return []


def absd_rate(hh: Household, d: Decisions, policy: StampDutyPolicy) -> float:
    """First-property ABSD rate. Joint buyers pay the highest owner's rate, except that a married citizen +
    PR couple gets the PR rate remitted at stamping."""
    owners, _ = _owners_and_other(hh, d)
    if any(p.residency == "citizen" for p in owners):
        return policy.absd_sc_first
    return policy.absd_pr_first


def grant_household(hh: Household, d: Decisions) -> GrantHousehold | None:
    """Which family grant table applies: needs a citizen owner and a citizen or PR spouse."""
    owners, _ = _owners_and_other(hh, d)
    if not any(p.residency == "citizen" for p in owners):
        return None
    both = {hh.you.residency, hh.partner.residency}
    if both == {"citizen"}:
        return "sc_sc"
    if both == {"citizen", "pr"}:
        return "sc_pr"
    return None
