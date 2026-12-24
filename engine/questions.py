"""The four questions the main page answers: when to buy, what price and renovation you can afford, what money
you need by the purchase date, and what is left after buying. Each builds on scenarios.run."""

from dataclasses import dataclass

import pandas as pd

from engine.household import PEOPLE, Scenario
from engine.policy import Policy
from engine.scenarios import run
from engine.simulate import SimResult

OK = ("Comfortable",)
YEARS_LATER = 5


@dataclass(frozen=True)
class MoneyNeeded:
    """What the purchase needs, against what you will have at the start of the purchase month if you keep
    renting until then. Cash can stand in for CPF, but CPF cannot stand in for cash."""
    month: int
    cash_only: float     # 5% cash minimum, HDB fees, renovation, moving: cash or ETFs only
    cpf_payable: float   # rest of the downpayment, stamp duty, legal fees, after grants: CPF OA or cash
    from_cpf: float      # the part of cpf_payable the owners' CPF OA pays (within caps and the CPF limit)
    grants: float
    buffer: float        # emergency buffer to keep afterwards: buffer_months of spending
    have_cash: float     # cash in the bank
    have_etf: float      # ETF portfolio value
    have_cpf: float      # owners' CPF OA

    @property
    def have_liquid(self) -> float:
        return self.have_cash + self.have_etf

    @property
    def cash_to_pay(self) -> float:
        """What cash and ETFs must pay: the cash-only costs plus whatever CPF cannot cover."""
        return self.cash_only + self.cpf_payable - self.from_cpf

    @property
    def etf_to_sell(self) -> float:
        """ETFs to sell (before selling fees) if you spend cash above the emergency buffer first. Capped at what you
        hold; the rest would come out of the buffer. (The simulation itself reinvests spare cash every month and
        sells ETFs as bills fall due, so its own split between cash and ETFs is not advice.)"""
        above_buffer = max(0.0, self.have_cash - self.buffer)
        return min(max(0.0, self.cash_to_pay - above_buffer), self.have_etf)

    @property
    def cash_to_use(self) -> float:
        return self.cash_to_pay - self.etf_to_sell

    @property
    def cash_needed(self) -> float:
        return self.cash_to_pay + self.buffer

    @property
    def spare_cash(self) -> float:
        """Cash + ETFs left over after paying and keeping the buffer; negative = short by this much."""
        return self.have_liquid - self.cash_needed


@dataclass(frozen=True)
class MoneyLeft:
    """Cash + ETFs and CPF OA (both of you) after buying."""
    move_in_month: int
    after_move_in: float
    after_move_in_cpf: float
    lowest: float
    lowest_month: int
    later_month: int | None   # YEARS_LATER years after the purchase, if inside the simulation
    later: float | None
    later_cpf: float | None


COST_NAMES = {
    "bsd": "Buyer's stamp duty",
    "absd": "Additional buyer's stamp duty (ABSD)",
    "legal": "Legal fees",
    "hdb_fees": "HDB fees",
    "agent_fee": "Buyer's agent fee",
    "renovation": "Renovation + furnishing (with contingency)",
    "moving": "Moving",
}


@dataclass(frozen=True)
class Costs:
    """Everything the purchase costs (price first, then costs on top), and what pays for it."""
    price: float
    cov: float                 # cash over valuation, part of the price
    items: dict[str, float]    # plain name -> amount, costs on top of the price; zero amounts left out
    paid_by: dict[str, float]  # loan, grants, each owner's CPF OA, cash, ETFs sold

    @property
    def total(self) -> float:
        return self.price + sum(self.items.values())


def costs(result: SimResult, need: "MoneyNeeded | None" = None) -> Costs | None:
    """With `need`, cash and ETFs are split as MoneyNeeded advises (cash above the buffer first); without it they
    are one line."""
    plan = result.plan
    if plan is None:
        return None
    by_label = {o.label: o.amount for o in plan.outflows}
    up = result.upfront
    liquid = ({"Cash": need.cash_to_use, "ETFs to sell": need.etf_to_sell} if need is not None
              else {"Cash + ETFs": up["cash"] + up["etf"]})
    return Costs(
        price=plan.price,
        cov=by_label.get("cov", 0.0),
        items={name: by_label[k] for k, name in COST_NAMES.items() if by_label.get(k, 0) > 0},
        paid_by={"Loan": plan.loan, "Housing grants": up["grant"], "Your CPF OA": up["cpf_you"],
                 "Partner's CPF OA": up["cpf_partner"], **liquid},
    )


def _liquid(frame: pd.DataFrame, m: int) -> float:
    return float(frame.loc[m, "cash"] + frame.loc[m, "etf"])


def _oa(frame: pd.DataFrame, m: int, keys) -> float:
    return float(sum(frame.loc[m, f"oa_{k}"] for k in keys))


def money_needed(result: SimResult, baseline: SimResult, scenario: Scenario) -> MoneyNeeded | None:
    plan = result.plan
    if plan is None:
        return None
    m, hh = plan.purchase_month, scenario.household
    owners = scenario.decisions.owner_keys()
    if m == 0:
        have_cash, have_etf = hh.cash, hh.etf_value
        have_cpf = sum(hh.person(k).cpf_oa for k in owners)
    else:
        row = baseline.frame.loc[m - 1]
        have_cash, have_etf = float(row["cash"]), float(row["etf"])
        have_cpf = _oa(baseline.frame, m - 1, owners)
    up = result.upfront
    return MoneyNeeded(
        month=m,
        cash_only=sum(o.amount for o in plan.outflows if not o.cpf_eligible),
        cpf_payable=sum(o.amount for o in plan.outflows if o.cpf_eligible) - up["grant"],
        from_cpf=sum(up[f"cpf_{k}"] for k in PEOPLE),
        grants=up["grant"],
        buffer=float(result.frame.loc[m, "buffer"]),
        have_cash=have_cash,
        have_etf=have_etf,
        have_cpf=have_cpf,
    )


def money_left(result: SimResult) -> MoneyLeft | None:
    plan, f = result.plan, result.frame
    if plan is None:
        return None
    last = len(f) - 1
    move_in = min(plan.move_in_month, last)
    after = f.loc[plan.purchase_month:, "cash"] + f.loc[plan.purchase_month:, "etf"]
    low = int(after.idxmin())
    later = plan.purchase_month + YEARS_LATER * 12 - 1
    inside = later <= last
    return MoneyLeft(
        move_in_month=move_in,
        after_move_in=_liquid(f, move_in),
        after_move_in_cpf=_oa(f, move_in, PEOPLE),
        lowest=float(after[low]),
        lowest_month=low,
        later_month=later if inside else None,
        later=_liquid(f, later) if inside else None,
        later_cpf=_oa(f, later, PEOPLE) if inside else None,
    )


def when_to_buy(scenario: Scenario, policy: Policy, months: list[int], net_worth_month: int) -> pd.DataFrame:
    """One row per purchase month: rating, spare cash at that date, the lowest cash + ETFs after buying, and net
    worth at one fixed month, so buying now (no more rent) and waiting (ETFs keep growing) compare on the same date.
    Net worth counts the flat at market value, cash, ETFs and all CPF, less the loan."""
    rows = []
    for m in months:
        s = scenario.model_copy(update={"decisions": scenario.decisions.model_copy(update={"purchase_month": m})})
        result, baseline, summary = run(s, policy)
        need, left = money_needed(result, baseline, s), money_left(result)
        rows.append({"month": m, "rating": summary.rating,
                     "spare_cash": need.spare_cash if need else None,
                     "lowest": left.lowest if left else None,
                     "net_worth": float(result.frame.loc[net_worth_month, "net_worth"]),
                     "reasons": "; ".join(summary.reasons)})
    return pd.DataFrame(rows)


def with_price_and_renovation(scenario: Scenario, price: float | None = None,
                              renovation: float | None = None) -> Scenario:
    """Copy with a new price (valuation keeps the same ratio to price) and/or a single renovation total."""
    prop = scenario.property
    update = {}
    if price is not None:
        update.update(price=price,
                      valuation=None if prop.valuation is None else price * prop.valuation / prop.price)
    if renovation is not None:
        update.update(renovation_budget=renovation, renovation_items=None)
    return scenario.model_copy(update={"property": prop.model_copy(update=update)})


def rating_at(scenario: Scenario, policy: Policy, price: float | None = None,
              renovation: float | None = None) -> str:
    return run(with_price_and_renovation(scenario, price, renovation), policy)[2].rating


def max_price(scenario: Scenario, policy: Policy, renovation: float | None = None, ok=OK,
              low: float = 100_000, high: float = 2_000_000, step: float = 5_000) -> float | None:
    """Highest price today (to the nearest `step`) still rated `ok`, assuming a higher price never rates better.
    None if even `low` is not ok."""
    if rating_at(scenario, policy, low, renovation) not in ok:
        return None
    if rating_at(scenario, policy, high, renovation) in ok:
        return high
    while high - low > step:
        mid = round((low + high) / 2 / step) * step
        if mid in (low, high):
            break
        if rating_at(scenario, policy, mid, renovation) in ok:
            low = mid
        else:
            high = mid
    return low


def affordability_grid(scenario: Scenario, policy: Policy, prices: list[float],
                       renovations: list[float]) -> pd.DataFrame:
    """Rating for each renovation budget (rows) and price today (columns)."""
    return pd.DataFrame({p: [rating_at(scenario, policy, p, r) for r in renovations] for p in prices},
                        index=renovations)
