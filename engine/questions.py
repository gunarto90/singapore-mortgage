"""The four questions the main page answers: when to buy, what price and renovation you can afford, what money
you need by the purchase date, and what is left after buying. Each builds on scenarios.run."""

import math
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
    cpf_that_month: float = 0.0   # owners' OA contributions in the purchase month, paid in before the flat is

    @property
    def cpf_available(self) -> float:
        """Owners' OA to show against what the purchase uses. When it uses more than the opening balance, the
        purchase month's contributions paid the difference, so count them: an OA never goes below zero."""
        return self.have_cpf + (self.cpf_that_month if self.from_cpf > self.have_cpf else 0.0)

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
    def left_after_paying(self) -> float:
        """Cash + ETFs left once the purchase is paid, buffer included; negative = the money runs out."""
        return self.have_liquid - self.cash_to_pay

    @property
    def spare_cash(self) -> float:
        """Cash + ETFs left over after paying and keeping the buffer; negative = short by this much."""
        return self.have_liquid - self.cash_needed


@dataclass(frozen=True)
class Build:
    """How one pot gets from today to the start of the purchase month: today + added + growth = by then."""
    today: float
    added: float     # cash + ETFs: savings from take-home pay after rent and spending; CPF OA: contributions
    growth: float    # cash + ETFs: ETF returns after selling fees; CPF OA: interest
    months: int      # months in which something can be added (for CPF: months working before the purchase)
    moved: float = 0.0   # moved in from the other pot (cash <-> ETFs); negative = moved out

    @property
    def by_then(self) -> float:
        return self.today + self.added + self.growth + self.moved

    @property
    def added_per_month(self) -> float:
        return self.added / self.months if self.months else 0.0

    def needed_per_month(self, target: float) -> float:
        """Average to add each month to reach `target` by then, with the same growth: 0 if already enough,
        infinite if short with no months to add in."""
        gap = max(0.0, target - self.today - self.growth)
        if not self.months:
            return math.inf if gap > 0.5 else 0.0
        return gap / self.months


@dataclass(frozen=True)
class SavingPlan:
    """Saving and CPF contributions from now until the purchase, separate from what you have today."""
    months: int
    liquid: Build                  # cash + ETFs together
    cash: Build                    # the same, split: cash is kept up to the buffer, the rest is invested in ETFs
    etf: Build
    cpf_by: dict[str, Build]       # each owner's CPF OA
    liquid_target: float           # cash + ETFs needed at the purchase (incl. the emergency buffer)
    cash_target: float             # of which cash (incl. the buffer)
    etf_target: float              # of which ETFs to sell
    cpf_target_by: dict[str, float]  # each owner's share of what CPF OA could pay at the purchase

    @property
    def cpf(self) -> Build:
        """Owners' CPF OA together."""
        b = self.cpf_by.values()
        return Build(sum(x.today for x in b), sum(x.added for x in b), sum(x.growth for x in b), self.months)

    @property
    def cpf_target(self) -> float:
        return sum(self.cpf_target_by.values())


@dataclass(frozen=True)
class Sources:
    """Where a payment from one pot comes from: added before the purchase first, then growth, then today's money."""
    added: float
    growth: float
    today: float


def by_source(amount: float, pot: Build, same_month: float = 0.0) -> Sources:
    """`same_month` = added in the purchase month itself, after `pot` ends. It pays whatever the pot can't, and counts
    as added, so `today` never exceeds what you hold today."""
    late = min(max(0.0, same_month), max(0.0, amount - pot.by_then))
    added = min(amount - late, max(0.0, pot.added))
    growth = min(amount - late - added, max(0.0, pot.growth))
    return Sources(added + late, growth, amount - late - added - growth)


@dataclass(frozen=True)
class TodaySplit:
    """Today's money used for the purchase: bank cash above the emergency buffer first, then ETFs, then the
    buffer itself (only when short)."""
    cash: float
    etf: float
    buffer: float


def today_split(amount: float, cash: float, etf: float, buffer: float) -> TodaySplit:
    from_cash = min(amount, max(0.0, cash - buffer))
    from_etf = min(amount - from_cash, etf)
    return TodaySplit(from_cash, from_etf, amount - from_cash - from_etf)


def saving_plan(baseline: SimResult, scenario: Scenario, need: MoneyNeeded) -> SavingPlan:
    """From the keep-renting baseline before the purchase month (nothing to save when buying now). Each owner's
    CPF target is their payment share of the CPF-payable costs."""
    hh, d, m = scenario.household, scenario.decisions, need.month
    f = baseline.frame.loc[: m - 1]
    saved = float((f["income_net"] - f["rent"] - f["expenses"] - f["debt"]).sum())
    growth = float((f["etf_gain"] - f["sell_fees"]).sum())
    # Savings top up cash first, the rest goes into ETFs; any other change in cash was moved to or from ETFs.
    change = need.have_cash - hh.cash
    to_cash = min(max(change, min(0.0, saved)), max(0.0, saved))
    moved = to_cash - change
    return SavingPlan(
        months=m,
        liquid=Build(hh.cash + hh.etf_value, saved, growth, m),
        cash=Build(hh.cash, to_cash, 0.0, m, -moved),
        etf=Build(hh.etf_value, saved - to_cash, growth, m, moved),
        cpf_by={k: Build(hh.person(k).cpf_oa, float(f[f"oa_contrib_{k}"].sum()), float(f[f"oa_interest_{k}"].sum()),
                         m - min(hh.person(k).income_starts_month, m))
                for k in d.owner_keys()},
        liquid_target=need.cash_needed,
        cash_target=need.cash_to_use + need.buffer,
        etf_target=need.etf_to_sell,
        cpf_target_by={k: need.cpf_payable * d.share(k) for k in d.owner_keys()},
    )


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
    before: float | None = None           # cash + ETFs just before the purchase, if given
    recovered_month: int | None = None    # first month after the lowest point back at `before`; None = never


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
    loan: float
    due: dict[str, int]        # name in items -> month it is paid

    @property
    def total(self) -> float:
        return self.price + sum(self.items.values())

    @property
    def downpayment(self) -> float:
        return self.price - self.loan

    @property
    def upfront(self) -> float:
        """What must be paid without the loan: the downpayment and every cost on top of the price."""
        return self.total - self.loan


@dataclass(frozen=True)
class Ownership:
    """What the flat costs after the upfront payment, until the loan is paid off (or the simulation ends)."""
    until: int             # last month counted
    loan_repaid: float     # includes any early repayment
    interest: float
    interest_first: float  # part of the first instalment
    running: float         # S&CC, property tax, insurance, HPS from move-in
    owed: float            # loan still unpaid at `until`


def ownership(result: SimResult) -> Ownership | None:
    plan, f = result.plan, result.frame
    if plan is None:
        return None
    paying = f[f["instalment"] > 0]
    until = int(f["month"].iloc[-1])
    owed = float(f["loan_balance"].iloc[-1])
    if len(paying) and owed < 0.5:
        until, owed = int(paying["month"].iloc[-1]), 0.0
    interest = float(f["loan_interest"].sum())
    return Ownership(until=until, loan_repaid=plan.loan - owed, interest=interest,
                     interest_first=float(paying["loan_interest"].iloc[0]) if len(paying) else 0.0,
                     running=float(f.loc[:until, "running"].sum()), owed=owed)


def costs(result: SimResult, need: "MoneyNeeded | None" = None) -> Costs | None:
    """With `need`, cash and ETFs are split as MoneyNeeded advises (cash above the buffer first); without it they
    are one line."""
    plan = result.plan
    if plan is None:
        return None
    by_label = {o.label: o.amount for o in plan.outflows}
    up = result.upfront
    liquid = ({"Cash": need.cash_to_use, "Investments to sell": need.etf_to_sell} if need is not None
              else {"Cash + investments": up["cash"] + up["etf"]})
    return Costs(
        price=plan.price,
        cov=by_label.get("cov", 0.0),
        items={name: by_label[k] for k, name in COST_NAMES.items() if by_label.get(k, 0) > 0},
        paid_by={"Loan": plan.loan, "Housing grants": up["grant"], "Your CPF OA": up["cpf_you"],
                 "Partner's CPF OA": up["cpf_partner"], **liquid},
        loan=plan.loan,
        due={COST_NAMES[o.label]: o.month for o in plan.outflows if o.label in COST_NAMES},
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
        cpf_that_month=sum(float(result.frame.loc[m, f"oa_contrib_{k}"]) for k in owners),
    )


def money_left(result: SimResult, before: float | None = None) -> MoneyLeft | None:
    """`before` = cash + ETFs just before the purchase (MoneyNeeded.have_liquid), to find when you are back there."""
    plan, f = result.plan, result.frame
    if plan is None:
        return None
    last = len(f) - 1
    move_in = min(plan.move_in_month, last)
    after = f.loc[plan.purchase_month:, "cash"] + f.loc[plan.purchase_month:, "etf"]
    low = int(after.idxmin())
    back = after.loc[low:][after.loc[low:] >= before] if before is not None else after.iloc[:0]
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
        before=before,
        recovered_month=int(back.index[0]) if len(back) else None,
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


@dataclass(frozen=True)
class PrepaymentEffect:
    """Paying off early against keeping the money (it stays invested in ETFs), the same scenario otherwise."""
    first_month: int                 # first early repayment
    prepaid: float
    penalties: float
    from_cash: float                 # cash above the buffer: that month's savings
    from_etf: float                  # raised by selling ETFs
    etf_fees: float                  # selling fees on those ETFs
    interest_saved: float            # inside the simulation
    instalment_before: float         # in the month of the first early repayment
    instalment_after: float          # the month after
    last_payment: int | None         # final instalment; None = still owing when the simulation ends
    last_payment_without: int | None
    net_worth_gain: dict[int, float] # month -> net worth with early repayment minus without (negative = keeping
                                     # the money invested wins)


def last_payment_month(frame: pd.DataFrame) -> int | None:
    if frame["loan_balance"].iloc[-1] > 0.5:
        return None
    paid = frame.index[frame["instalment"] > 0]
    return int(paid[-1]) if len(paid) else None


def without_prepayment(scenario: Scenario) -> Scenario:
    return scenario.model_copy(update={"decisions": scenario.decisions.model_copy(update={"prepayment": None})})


def prepayment_effect(scenario: Scenario, policy: Policy, result: SimResult, months: list[int],
                      without: SimResult | None = None) -> PrepaymentEffect | None:
    """None unless an early repayment actually happened. `without` = the same scenario run without it, if
    already at hand."""
    f = result.frame
    if scenario.decisions.prepayment is None or result.plan is None or f["prepaid"].sum() < 0.5:
        return None
    g = (without or run(without_prepayment(scenario), policy)[0]).frame
    first = int(f.index[f["prepaid"] > 0][0])
    return PrepaymentEffect(
        first_month=first,
        prepaid=float(f["prepaid"].sum()),
        penalties=float(f["prepay_penalty"].sum()),
        from_cash=float(f["prepay_cash"].sum()),
        from_etf=float(f["prepay_etf"].sum()),
        etf_fees=float(f["prepay_etf_fee"].sum()),
        interest_saved=float(g["loan_interest"].sum() - f["loan_interest"].sum()),
        instalment_before=float(f.loc[first, "instalment"]),
        instalment_after=float(f.loc[min(first + 1, len(f) - 1), "instalment"]),
        last_payment=last_payment_month(f),
        last_payment_without=last_payment_month(g),
        net_worth_gain={m: float(f.loc[m, "net_worth"] - g.loc[m, "net_worth"]) for m in months},
    )
