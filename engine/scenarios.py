"""Run a scenario against its keep-renting baseline, sweep one input, and run the stress presets."""

from typing import Any, Callable

import pandas as pd

from engine.household import IncomeShock, Scenario, Shocks
from engine.market import MarketPath, deterministic
from engine.policy import Policy
from engine.rating import Summary, summarise
from engine.simulate import SimResult, simulate

MarketBuilder = Callable[[Scenario], MarketPath]


def with_field(scenario: Scenario, path: str, value: Any) -> Scenario:
    """Copy of `scenario` with one dotted field replaced, e.g. "decisions.purchase_month". Re-validated."""
    data = scenario.model_dump()
    node = data
    *parents, leaf = path.split(".")
    for p in parents:
        node = node[p]
    if leaf not in node:
        raise KeyError(path)
    node[leaf] = value
    return Scenario.model_validate(data)


def baseline_of(scenario: Scenario) -> Scenario:
    """Keep renting, with the scenario's shocks pinned to the same calendar months as in the purchase run."""
    base = with_field(scenario, "decisions.purchase_month", None)
    return base.model_copy(update={"shocks": scenario.shocks.resolved(scenario.decisions.purchase_month)})


def run(scenario: Scenario, policy: Policy, market_builder: MarketBuilder = deterministic
        ) -> tuple[SimResult, SimResult, Summary]:
    result = simulate(scenario, policy, market_builder(scenario))
    base_s = baseline_of(scenario)
    base = simulate(base_s, policy, market_builder(base_s))
    return result, base, summarise(result, base, scenario)


def sweep(scenario: Scenario, path: str, values: list, policy: Policy,
          market_builder: MarketBuilder = deterministic) -> pd.DataFrame:
    rows = []
    for v in values:
        _, _, summary = run(with_field(scenario, path, v), policy, market_builder)
        rows.append({"value": v, **summary.as_row()})
    return pd.DataFrame(rows)


def earliest(sweep_frame: pd.DataFrame, rating: str = "Comfortable"):
    hits = sweep_frame[sweep_frame["rating"] == rating]
    return None if hits.empty else hits["value"].min()


def shock_presets() -> dict[str, Shocks]:
    """Stress presets, timed relative to the purchase month so they move with it in sweeps."""
    def income(*people_factor_months):
        return Shocks(relative_to_purchase=True, income=[
            IncomeShock(person=p, factor=f, start_month=0, months=n) for p, f, n in people_factor_months])

    def crash(pct):
        return Shocks(relative_to_purchase=True, market_crash_pct=pct, market_crash_month=-1)

    return {
        "No shock": Shocks(),
        "You: no income 6 months after purchase": income(("you", 0, 6)),
        "Partner: no income 6 months after purchase": income(("partner", 0, 6)),
        "Both: -20% pay from purchase": income(("you", 0.8, 1000), ("partner", 0.8, 1000)),
        "Investments -20% just before purchase": crash(0.20),
        "Investments -35% just before purchase": crash(0.35),
    }


def shock_table(scenario: Scenario, policy: Policy) -> pd.DataFrame:
    rows = []
    for name, shocks in shock_presets().items():
        s = scenario.model_copy(update={"shocks": shocks})
        _, _, summary = run(s, policy)
        rows.append({"shock": name, **summary.as_row()})
    return pd.DataFrame(rows)
