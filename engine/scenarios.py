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
    return with_field(scenario, "decisions.purchase_month", None)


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


def shock_presets(scenario: Scenario) -> dict[str, Shocks]:
    pm = scenario.decisions.purchase_month or 0
    crash_month = max(pm - 1, 0)
    return {
        "No shock": Shocks(),
        "You: no income 6 months after purchase": Shocks(income=[IncomeShock(person="you", factor=0, start_month=pm, months=6)]),
        "Partner: no income 6 months after purchase": Shocks(income=[IncomeShock(person="partner", factor=0, start_month=pm, months=6)]),
        "Both: -20% pay from purchase": Shocks(income=[
            IncomeShock(person="you", factor=0.8, start_month=pm, months=1000),
            IncomeShock(person="partner", factor=0.8, start_month=pm, months=1000),
        ]),
        "ETF -20% just before purchase": Shocks(market_crash_pct=0.20, market_crash_month=crash_month),
        "ETF -35% just before purchase": Shocks(market_crash_pct=0.35, market_crash_month=crash_month),
    }


def shock_table(scenario: Scenario, policy: Policy) -> pd.DataFrame:
    rows = []
    for name, shocks in shock_presets(scenario).items():
        s = scenario.model_copy(update={"shocks": shocks})
        _, _, summary = run(s, policy)
        rows.append({"shock": name, **summary.as_row()})
    return pd.DataFrame(rows)
