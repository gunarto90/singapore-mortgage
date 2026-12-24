"""Headline numbers for one scenario and its Comfortable / Acceptable / Stretched / Not feasible rating."""

from dataclasses import asdict, dataclass

from engine.household import PEOPLE, RatingThresholds, Scenario
from engine.simulate import SimResult

EPS = 1e-6
MILESTONE_YEARS = (5, 10, 20)


@dataclass(frozen=True)
class Summary:
    feasible: bool
    rating: str
    reasons: list[str]
    warnings: list[str]
    loan: float
    max_loan: float
    binding_limit: str
    upfront: dict[str, float]
    instalment: float
    instalment_cash: dict[str, float]  # per person, first full month of the loan
    min_liquid_months: float
    max_cash_instalment_share: float   # cash part of instalment / household take-home
    total_interest: float
    cpf_refund_on_sale: dict[int, float]   # year -> CPF used + accrued interest owed back
    net_worth: dict[str, float]            # milestone -> net worth
    net_worth_vs_rent: dict[str, float]    # milestone -> net worth minus the keep-renting baseline
    liquid_net_worth: dict[str, float]
    forced_sales: int
    buffer_breaches: int
    insolvent_months: int

    def as_row(self) -> dict:
        row = {k: v for k, v in asdict(self).items() if not isinstance(v, (dict, list))}
        row.update({f"net_worth_{k}": v for k, v in self.net_worth.items()})
        row.update({f"vs_rent_{k}": v for k, v in self.net_worth_vs_rent.items()})
        row.update({f"upfront_{k}": v for k, v in self.upfront.items()})
        row["reasons"] = "; ".join(self.reasons)
        return row


def cpf_breakdown(result: SimResult, scenario: Scenario) -> dict[str, dict[str, float]]:
    """Per person: CPF used upfront (downpayment, stamp duty, legal fees), housing grant, and the instalment
    split between CPF and cash (first month and over the whole simulation)."""
    f = result.frame
    plan = result.plan
    loan_rows = f[f["instalment"] > 0]
    out = {}
    for k in PEOPLE:
        share = scenario.decisions.share(k)
        cpf = f[f"instalment_cpf_{k}"]
        out[k] = {
            "upfront": result.upfront.get(f"cpf_{k}", 0.0),
            "grant": plan.grant_by.get(k, 0.0) if plan else 0.0,
            "instalment_first_month": float(loan_rows[f"instalment_cpf_{k}"].iloc[0]) if len(loan_rows) else 0.0,
            "instalment_cash_first_month": (float(loan_rows["instalment"].iloc[0] * share
                                                  - loan_rows[f"instalment_cpf_{k}"].iloc[0])
                                            if len(loan_rows) else 0.0),
            "instalments_total": float(cpf.sum()),
            "instalments_cash_total": float((f["instalment"] * share - cpf).sum()),
        }
    return out


def milestones(scenario: Scenario) -> dict[str, int]:
    """Label -> month index for years 5/10/20 and your ages 55/65, if inside the horizon."""
    last = scenario.horizon_months() - 1
    out = {f"year_{y}": y * 12 - 1 for y in MILESTONE_YEARS}
    you_age = scenario.household.you.age
    out.update({f"age_{a}": round((a - you_age) * 12) - 1 for a in (55, 65)})
    out["end"] = last
    return {k: v for k, v in out.items() if 0 <= v <= last}


def rate(feasible: bool, min_liquid_months: float, cash_share: float, forced: int, breaches: int,
         t: RatingThresholds) -> str:
    if not feasible:
        return "Not feasible"
    if (min_liquid_months + EPS < t.stretched_liquid_months or cash_share > t.stretched_instalment_share
            or forced or breaches):
        return "Stretched"
    if min_liquid_months + EPS < t.comfortable_liquid_months or cash_share > t.comfortable_instalment_share:
        return "Acceptable"
    return "Comfortable"


def _count(frame, event: str) -> int:
    return int(frame["events"].str.contains(event).sum())


def summarise(result: SimResult, baseline: SimResult, scenario: Scenario) -> Summary:
    f, b = result.frame, baseline.frame
    plan = result.plan
    d = scenario.decisions

    start = plan.purchase_month if plan else 0
    after = f.iloc[start:]
    min_liquid = float(((after["cash"] + after["etf"]) / after["monthly_need"]).min())

    loan_rows = f[f["instalment"] > 0]
    share = float((loan_rows["instalment_cash"] / loan_rows["take_home"]).max()) if len(loan_rows) else 0.0
    instalment = float(loan_rows["instalment"].iloc[0]) if len(loan_rows) else 0.0
    first = loan_rows.iloc[0] if len(loan_rows) else None
    instalment_cash = {
        k: (instalment * d.share(k) - float(first[f"instalment_cpf_{k}"])) if first is not None else 0.0
        for k in PEOPLE
    }

    marks = milestones(scenario)
    nw = {k: float(f.loc[m, "net_worth"]) for k, m in marks.items()}
    nw_rent = {k: nw[k] - float(b.loc[m, "net_worth"]) for k, m in marks.items()}
    liquid = {k: float(f.loc[m, "liquid_net_worth"]) for k, m in marks.items()}
    refund = {
        y: float(sum(f.loc[y * 12 - 1, f"cpf_used_{k}"] + f.loc[y * 12 - 1, f"accrued_{k}"] for k in PEOPLE))
        for y in MILESTONE_YEARS if y * 12 - 1 < len(f)
    }

    forced, breaches, insolvent = _count(f, "forced_sale"), _count(f, "buffer_breach"), _count(f, "insolvent")
    t = scenario.household.rating
    return Summary(
        feasible=result.feasible,
        rating=rate(result.feasible, min_liquid, share, forced, breaches, t),
        reasons=result.reasons,
        warnings=result.warnings,
        loan=plan.loan if plan else 0.0,
        max_loan=plan.max_loan.amount if plan else 0.0,
        binding_limit=plan.max_loan.binding if plan else "",
        upfront=result.upfront,
        instalment=instalment,
        instalment_cash=instalment_cash,
        min_liquid_months=min_liquid,
        max_cash_instalment_share=share,
        total_interest=float(f["loan_interest"].sum()),
        cpf_refund_on_sale=refund,
        net_worth=nw,
        net_worth_vs_rent=nw_rent,
        liquid_net_worth=liquid,
        forced_sales=forced,
        buffer_breaches=breaches,
        insolvent_months=insolvent,
    )
