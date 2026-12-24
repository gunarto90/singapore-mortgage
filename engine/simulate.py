"""The monthly loop. One row per month; every chart and summary is built from it."""

from dataclasses import dataclass, field

import pandas as pd

from engine.cpf import additional_contribution, monthly_interest, ordinary_contribution
from engine.funding import Funded, Wallet, fund
from engine.household import PEOPLE, Scenario
from engine.loan import loan_step, months_for_instalment
from engine.market import MarketPath
from engine.policy import Policy
from engine.purchase import PurchasePlan, income_at, plan_purchase
from engine.tax import annual_income_tax

BONUS_MONTH = 11  # bonus paid in the 12th month of each simulated year


@dataclass
class SimResult:
    frame: pd.DataFrame
    feasible: bool
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    plan: PurchasePlan | None = None
    upfront: dict[str, float] = field(default_factory=dict)  # how purchase outflows were paid, by source


def _shock_factor(scenario: Scenario, key: str, month: int) -> float:
    factor = 1.0
    for s in scenario.shocks.income:
        if s.person == key and s.start_month <= month < s.start_month + s.months:
            factor *= s.factor
    return factor


def simulate(scenario: Scenario, policy: Policy, market: MarketPath) -> SimResult:
    hh, prop, d = scenario.household, scenario.property, scenario.decisions
    cp = policy.cpf
    months = scenario.horizon_months()

    plan: PurchasePlan | None = None
    reasons: list[str] = []
    warnings: list[str] = []
    if d.purchase_month is not None:
        plan = plan_purchase(scenario, policy)
        warnings += plan.warnings
        if not plan.loan_ok:
            reasons += plan.reasons
            plan = None  # loan not allowed: keep renting, report why

    w = Wallet(
        cash=hh.cash,
        etf=hh.etf_value,
        oa={k: hh.person(k).cpf_oa for k in PEOPLE},
        cpf_used={k: 0.0 for k in PEOPLE},
        cpf_limit_left=0.0,
        buffer=0.0,
        sell_fee_pct=hh.etf_sell_fee_pct,
    )
    sa = {k: hh.person(k).cpf_sa for k in PEOPLE}
    ma = {k: hh.person(k).cpf_ma for k in PEOPLE}
    accrued = {k: 0.0 for k in PEOPLE}
    cap_left = {k: d.cpf_downpayment_cap(k) for k in PEOPLE}
    owners = d.owner_keys()
    loan_balance = 0.0
    loan_end = 0  # month after the last instalment; moves earlier with 'same instalment' early repayments
    prepay_short_warned = False
    property_value = 0.0
    housing_cash_prev = hh.rent
    vl_warned = wl_warned = False
    upfront = {"cash": 0.0, "etf": 0.0, **{f"cpf_{k}": 0.0 for k in PEOPLE}, "grant": 0.0}
    rate_override = policy.hdb_loan.rate if plan is not None and plan.loan_type == "hdb" else None
    rows = []

    for m in range(months):
        events: list[str] = []
        etf_for_running = [0.0]
        flows = dict(income_net=0.0, cpf_contrib=0.0, etf_gain=0.0, cpf_interest=0.0, property_gain=0.0,
                     grant=0.0, rent=0.0, expenses=0.0, debt=0.0, running=0.0, loan_interest=0.0, costs=0.0, sell_fees=0.0,
                     prepaid=0.0, prepay_penalty=0.0, prepay_cash=0.0, prepay_etf=0.0, prepay_etf_fee=0.0)
        rent_m = hh.rent * (1 + hh.rent_growth) ** (m // 12)
        rate_m = market.rates[m] if rate_override is None else rate_override  # HDB loan: fixed rate
        expenses_m = hh.monthly_expenses * (1 + hh.expense_inflation) ** (m // 12)
        need = expenses_m + housing_cash_prev
        # Beyond the Valuation Limit, OA can pay only above the Basic Retirement Sum (less what the SA holds).
        brs = cp.basic_retirement_sum * (1 + cp.retirement_sum_growth) ** (m // 12)
        w.oa_floor = {k: max(0.0, brs - sa[k]) for k in PEOPLE}
        w.buffer = hh.buffer_months * need

        def pay(amount: float, allowance=None, purpose: str = "running") -> Funded:
            r = fund(w, amount, allowance)
            flows["sell_fees"] += r.etf_fee
            if purpose == "running":
                etf_for_running[0] += r.etf_sold
            if r.breach:
                events.append("buffer_breach")
            if r.insolvent:
                events.append("insolvent")
            return r

        # 0. Market crash shock
        if scenario.shocks.market_crash_pct > 0 and m == scenario.shocks.market_crash_month:
            loss = w.etf * scenario.shocks.market_crash_pct
            w.etf -= loss
            flows["etf_gain"] -= loss
            events.append("market_crash")

        # 1-3. Income, CPF, tax
        take_home = 0.0
        oa_in = {k: 0.0 for k in PEOPLE}
        oa_interest = {k: 0.0 for k in PEOPLE}
        for k in PEOPLE:
            person = hh.person(k)
            age = person.age + m / 12
            salary = income_at(person, m) * _shock_factor(scenario, k, m)
            ow = ordinary_contribution(salary, age, cp)
            annual_bonus = salary * person.bonus_months
            aw = additional_contribution(annual_bonus, salary, age, cp)
            tax_m = annual_income_tax(salary * 12 + annual_bonus, ow.employee * 12 + aw.employee,
                                      person.tax_reliefs_annual, policy.income_tax) / 12
            net = salary - ow.employee - tax_m
            contrib = [ow]
            if m % 12 == BONUS_MONTH and annual_bonus > 0:
                net += annual_bonus - aw.employee
                contrib.append(aw)
            for c in contrib:
                w.oa[k] += c.oa
                oa_in[k] += c.oa
                sa[k] += c.sa
                ma[k] += c.ma
                flows["cpf_contrib"] += c.total
            take_home += net
        w.cash += take_home
        flows["income_net"] = take_home

        # 4. Purchase outflows dated this month
        if plan is not None:
            if m == plan.purchase_month:
                w.cpf_limit_left = plan.cpf_limit
                w.extra_left = plan.cpf_withdrawal_limit - plan.cpf_limit
                loan_balance = plan.loan
                loan_end = plan.key_month + d.tenure_years * 12
                property_value = plan.price
                events.append("purchase")
            for o in (o for o in plan.outflows if o.month == m):
                amount = o.amount
                if o.label == "downpayment_cpf_eligible":
                    # Grants are credited to each owner's OA and pay the price before anything else. They
                    # count as CPF used (refunded with accrued interest on sale) and against the CPF limit.
                    for k, g in plan.grant_by.items():
                        w.cpf_used[k] += g
                        w.cpf_limit_left = max(0.0, w.cpf_limit_left - g)
                        upfront["grant"] += g
                        flows["grant"] += g
                        amount -= g
                allowance = None
                if o.cpf_eligible:
                    allowance = {k: min(amount * d.share(k), cap_left[k]) for k in owners}
                    if o.label == "downpayment_cpf_eligible":
                        # HDB loan: OA above the retained amount must pay the price, whatever the CPF cap.
                        for k, req in plan.cpf_required_by.items():
                            allowance[k] = max(allowance[k], req)
                r = pay(amount, allowance, purpose="purchase")
                for k, used in r.cpf.items():
                    cap_left[k] -= used
                    upfront[f"cpf_{k}"] += used
                upfront["cash"] += r.cash_above_buffer + r.cash_below_buffer + r.overdraft
                upfront["etf"] += r.etf_sold - r.etf_fee
                if o.expensed:
                    flows["costs"] += o.amount
                if m == plan.purchase_month and r.breach:
                    short = r.cash_below_buffer + r.overdraft
                    reasons.append(f"{o.label}: needs S${short:,.0f} from below the cash buffer")

        # 5. Housing
        instalment = instalment_cpf = instalment_cash = running = 0.0
        instalment_cpf_by = {k: 0.0 for k in PEOPLE}
        moved_in = plan is not None and m >= plan.move_in_month
        if not moved_in:
            pay(rent_m)
            flows["rent"] = rent_m
        if plan is not None and m >= plan.key_month and loan_balance > 0:
            remaining = loan_end - m
            step = loan_step(loan_balance, rate_m, remaining)
            instalment = step.payment
            allowance = {k: instalment * d.share(k) for k in owners if d.cpf_for_monthly(k)}
            r = pay(instalment, allowance)
            instalment_cpf_by.update(r.cpf)
            instalment_cpf = sum(r.cpf.values())
            instalment_cash = instalment - instalment_cpf
            loan_balance = step.balance
            flows["loan_interest"] = step.interest
            vl, wl = plan.cpf_limit, plan.cpf_withdrawal_limit
            if w.cpf_limit_left <= 1e-6 and not vl_warned and vl > 0:
                if wl > vl + 0.5:
                    warnings.append(f"CPF Valuation Limit (S${vl:,.0f}) reached in month {m}. CPF can go on paying, "
                                    f"up to the Withdrawal Limit (S${wl:,.0f}), only from OA savings above the Basic "
                                    "Retirement Sum; cash pays the rest.")
                else:
                    warnings.append(f"CPF housing limit (Valuation Limit, S${vl:,.0f}) reached in month {m}; cash "
                                    "pays the rest. An HDB loan cannot use CPF beyond it.")
                events.append("vl_reached")
                vl_warned = True
            if wl > vl + 0.5 and w.cpf_limit_left <= 1e-6 and w.extra_left <= 1e-6 and not wl_warned:
                warnings.append(f"CPF Withdrawal Limit (S${wl:,.0f}) reached in month {m}; cash pays the rest.")
                events.append("wl_reached")
                wl_warned = True
        if moved_in:
            running = prop.monthly_scc + prop.monthly_hps + (prop.annual_property_tax + prop.annual_insurance) / 12
            pay(running)
            flows["running"] = running

        # 6. Living expenses and other debt
        debt = sum(hh.person(k).other_monthly_debt for k in PEOPLE)
        pay(expenses_m + debt)
        flows["expenses"], flows["debt"] = expenses_m, debt

        # 6b. Early repayment, after this month's bills: cash above the buffer, then ETFs; never CPF or the buffer
        pp = d.prepayment
        if pp is not None and plan is not None and loan_balance > 0:
            since = m - plan.key_month - pp.after_months
            if since == 0 or (pp.every_year and since > 0 and since % 12 == 0):
                locked = plan.loan_type == "bank" and m < plan.key_month + d.rate_fixed_years * 12
                penalty_pct = d.prepay_penalty_pct if locked else 0.0
                available = max(0.0, w.cash - w.buffer) + w.etf * (1 - w.sell_fee_pct)
                wanted = min(pp.amount, loan_balance)
                amount = min(wanted, available / (1 + penalty_pct))
                if amount < wanted - 0.5 and not prepay_short_warned:
                    warnings.append(f"Early repayment in month {m}: only S${amount:,.0f} of S${wanted:,.0f} "
                                    "available from cash above the buffer and ETFs.")
                    prepay_short_warned = True
                if amount > 0.5:
                    r = pay(amount * (1 + penalty_pct), purpose="prepay")
                    flows["prepay_cash"] = r.cash_above_buffer   # this month's savings
                    flows["prepay_etf"] = r.etf_sold - r.etf_fee  # what the ETF sale raised
                    flows["prepay_etf_fee"] = r.etf_fee
                    loan_balance -= amount
                    if loan_balance < 1e-6:
                        loan_balance = 0.0
                    elif pp.keep_instalment:
                        loan_end = m + 1 + months_for_instalment(loan_balance, rate_m, instalment)
                    flows["prepaid"] = amount
                    flows["prepay_penalty"] = amount * penalty_pct
                    flows["costs"] += amount * penalty_pct
                    events.append("prepayment")

        # Forced sale: after move-in, ETFs sold because this month's cash spending exceeded take-home pay
        # (not when ETFs only top up a larger buffer, and not during the rent + instalment overlap).
        settled = plan is None or m >= plan.move_in_month
        cash_spending = flows["rent"] + instalment_cash + running + expenses_m + debt
        if settled and etf_for_running[0] > 0 and take_home < cash_spending:
            events.append("forced_sale")

        # 7. Invest cash above the buffer
        surplus = w.cash - w.buffer
        if surplus > 0:
            w.cash -= surplus
            w.etf += surplus

        # 8. Returns and interest
        gain = w.etf * market.etf_returns[m]
        w.etf += gain
        flows["etf_gain"] += gain
        for k in PEOPLE:
            i_oa = monthly_interest(w.oa[k], cp.oa_rate)
            i_sa = monthly_interest(sa[k], cp.sa_rate)
            i_ma = monthly_interest(ma[k], cp.ma_rate)
            w.oa[k] += i_oa
            oa_interest[k] = i_oa
            sa[k] += i_sa
            ma[k] += i_ma
            flows["cpf_interest"] += i_oa + i_sa + i_ma
            accrued[k] += monthly_interest(w.cpf_used[k] + accrued[k], cp.accrued_interest_rate)

        # 9. Property value
        if property_value > 0:
            g = property_value * ((1 + prop.price_growth) ** (1 / 12) - 1)
            property_value += g
            flows["property_gain"] = g

        housing_cash_prev = (rent_m if not moved_in else 0.0) + instalment_cash + running
        cpf_total = sum(w.oa.values()) + sum(sa.values()) + sum(ma.values())
        rows.append(dict(
            month=m, cash=w.cash, etf=w.etf,
            **{f"oa_{k}": w.oa[k] for k in PEOPLE},
            **{f"sa_{k}": sa[k] for k in PEOPLE},
            **{f"ma_{k}": ma[k] for k in PEOPLE},
            **{f"cpf_used_{k}": w.cpf_used[k] for k in PEOPLE},
            **{f"accrued_{k}": accrued[k] for k in PEOPLE},
            **{f"oa_contrib_{k}": oa_in[k] for k in PEOPLE},
            **{f"oa_interest_{k}": oa_interest[k] for k in PEOPLE},
            loan_balance=loan_balance, rate=rate_m if plan is not None else 0.0,
            instalment=instalment, instalment_cpf=instalment_cpf, instalment_cash=instalment_cash,
            **{f"instalment_cpf_{k}": instalment_cpf_by[k] for k in PEOPLE},
            property_value=property_value, take_home=take_home, monthly_need=need, buffer=w.buffer,
            net_worth=w.cash + w.etf + cpf_total + property_value - loan_balance,
            liquid_net_worth=w.cash + w.etf,
            events=",".join(dict.fromkeys(events)),
            **flows,
        ))

    feasible = not reasons
    return SimResult(pd.DataFrame(rows), feasible, reasons, warnings, plan, upfront)
