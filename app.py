"""Streamlit UI. No rule logic here: it builds a Scenario, calls the engine, and draws the results."""

import math
import os
import re
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from engine.household import (
    PEOPLE, DEFAULT_RENOVATION, Decisions, Household, Person, Prepayment, Property, Scenario, load_household,
    save_household,
)
from engine.policy import DEFAULT_POLICY_PATH, load_policy
from engine.questions import (
    affordability_grid, costs, max_price, money_left, money_needed, ownership, prepayment_effect, when_to_buy,
    by_source, saving_plan, today_split, without_prepayment,
)
from engine.rating import cpf_breakdown
from engine.residency import grant_household
from engine.scenarios import run, shock_presets

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / "private_data" / "household.yaml"
EXAMPLE = ROOT / "examples" / "household.example.yaml"
# Starting rows for the itemised renovation table: rough placeholder estimates that add up to S$50,000.
DEFAULT_RENO_ITEMS = {
    "Hacking and masonry": 6_000,
    "Flooring": 5_000,
    "Carpentry": 13_000,
    "Kitchen and bathrooms": 9_000,
    "Electrical and plumbing": 4_000,
    "Painting": 2_000,
    "Furniture and appliances": 11_000,
}

st.set_page_config(page_title="SG HDB purchase simulator", layout="wide")
# A wider sidebar so the itemised renovation table fits; it can still be dragged wider. Only while open, so
# collapsing it frees the space.
st.markdown("<style>[data-testid='stSidebar'][data-collapsed='false'] {min-width: 420px;}</style>",
            unsafe_allow_html=True)


@st.cache_resource
def policy():
    return load_policy()


def money(x: float | None) -> str:
    return "—" if x is None or pd.isna(x) else f"S${x:,.0f}"


def gap(x: float | None) -> str:
    """A signed difference: '+S$12,000' or '−S$12,000'."""
    if x is None or pd.isna(x):
        return "—"
    return f"{'+' if x >= 0.5 else '−' if x <= -0.5 else ''}{money(abs(x))}"


def yearly(rate: float) -> str:
    """A yearly change, e.g. '+3%/yr' or '+6.5%/yr'."""
    return f"{round(rate * 100, 2):+g}%/yr"


def saving_status(saved: float, target: float) -> str:
    """Average monthly saving against the target, coloured: any shortfall is a deficit; up to S$100 over is on track."""
    over = saved - target
    if over < -0.5:
        return f":red[**deficit {money(-over)}**]"
    return f":green[**surplus {money(over)}**]" if over >= 100 else ":blue[**on track**]"


TODAY = date.today()


def when(month: int) -> str:
    """Simulated month index -> calendar month, e.g. 'Mar 2027' (month 0 is this month)."""
    years, m = divmod(TODAY.month - 1 + int(month), 12)
    return date(TODAY.year + years, m + 1, 1).strftime("%b %Y")


def table_height(rows: int) -> int:
    """Pixel height that shows `rows` data rows plus the header, so the table never scrolls."""
    return 35 * (rows + 1) + 3


def dated(text: str) -> str:
    """Engine messages count months from today ("in month 270"); show the date instead."""
    return re.sub(r"\bin month (\d+)", lambda m: f"in {when(int(m.group(1)))}", text)


# ---------------- Profile: who you are (saved to a file, so it survives restarts) ----------------
override = os.environ.get("HDB_HOUSEHOLD")
PROFILE = Path(override) if override else PRIVATE   # where "Save profile" writes
has_profile = PROFILE.exists()
source = PROFILE if has_profile else EXAMPLE
try:
    household = load_household(source)
except (ValueError, yaml.YAMLError, OSError) as e:
    st.error(f"Could not load {source}: {e}")
    st.stop()


def profile_form(start: Household) -> None:
    """Edit everything about the household that is not a what-if, and save it to PROFILE."""
    st.title("Your profile")
    st.caption(f"Saved to `{PROFILE.name if override else PROFILE.relative_to(ROOT)}` on this computer only "
               "(git-ignored). Gross amounts, before CPF and tax. The sidebar stays for what-ifs.")
    with st.form("profile"):
        people = {}
        for key, col in zip(("you", "partner"), st.columns(2)):
            p = start.person(key)
            with col:
                st.subheader("You" if key == "you" else "Partner")
                people[key] = dict(
                    residency=st.selectbox("Residency", list(RESIDENCY), index=list(RESIDENCY).index(p.residency),
                                           format_func=RESIDENCY.get, key=f"pf_{key}_residency"),
                    age=st.number_input("Age", 21, 100, int(p.age), key=f"pf_{key}_age"),
                    gross_monthly_income=st.number_input("Monthly salary (S$)", 0, 200_000,
                                                         int(p.gross_monthly_income), 500, key=f"pf_{key}_income"),
                    bonus_months=st.number_input("Bonus (months of salary a year)", 0.0, 24.0,
                                                 float(p.bonus_months), 0.5, key=f"pf_{key}_bonus"),
                    salary_growth=st.number_input("Pay rise per year (%)", -10.0, 20.0, p.salary_growth * 100,
                                                  0.5, key=f"pf_{key}_growth") / 100,
                    cpf_oa=st.number_input("CPF Ordinary Account (S$)", 0, 2_000_000, int(p.cpf_oa), 1_000,
                                           key=f"pf_{key}_oa"),
                    cpf_sa=st.number_input("CPF Special Account (S$)", 0, 2_000_000, int(p.cpf_sa), 1_000,
                                           key=f"pf_{key}_sa"),
                    cpf_ma=st.number_input("CPF MediSave (S$)", 0, 2_000_000, int(p.cpf_ma), 1_000,
                                           key=f"pf_{key}_ma"),
                    tax_reliefs_annual=st.number_input("Income tax reliefs per year (S$)", 0, 200_000,
                                                       int(p.tax_reliefs_annual), 500, key=f"pf_{key}_reliefs"),
                    other_monthly_debt=st.number_input("Other loan repayments per month (S$)", 0, 100_000,
                                                       int(p.other_monthly_debt), 100, key=f"pf_{key}_debt"),
                )
        st.subheader("Household")
        c = st.columns(3)
        money_in = dict(
            cash=c[0].number_input("Cash savings (S$)", 0, 10_000_000, int(start.cash), 1_000, key="pf_cash"),
            etf_value=c[1].number_input("Investments (S$)", 0, 10_000_000, int(start.etf_value), 1_000,
                                        key="pf_etf", help="ETFs, shares, funds: anything you could sell."),
            monthly_expenses=c[2].number_input("Living costs per month, excl. rent (S$)", 0, 100_000,
                                               int(start.monthly_expenses), 100, key="pf_expenses"),
            rent=c[0].number_input("Rent per month now (S$)", 0, 50_000, int(start.rent), 100, key="pf_rent"),
            buffer_months=c[1].number_input("Cash buffer to keep (months of spending)", 0.0, 36.0,
                                            float(start.buffer_months), 1.0, key="pf_buffer"),
            etf_return=c[2].number_input("Expected investment return (%/yr)", -10.0, 20.0, start.etf_return * 100,
                                         0.5, key="pf_etf_return") / 100,
        )
        saved = st.form_submit_button("Save profile", type="primary")
    if st.button("Cancel"):
        st.session_state["edit_profile"] = False
        st.rerun()
    if saved:
        try:
            new = start.model_copy(update={**money_in, **{k: Person(**v) for k, v in people.items()}})
            new = Household.model_validate(new.model_dump())
        except ValueError as e:
            st.error(f"Not saved: {e}")
            return
        save_household(new, PROFILE)
        st.session_state["edit_profile"] = False
        for k in ("residency_you", "residency_partner"):   # let the sidebar pick up the saved residency
            st.session_state.pop(k, None)
        st.rerun()


RESIDENCY = {"citizen": "Singapore citizen", "pr": "Singapore PR", "foreigner": "Foreigner"}
if st.session_state.get("edit_profile"):
    profile_form(household)
    st.stop()

# ---------------- Sidebar: inputs ----------------
sb = st.sidebar
if has_profile:
    sb.caption(f"Using your saved profile (`{PROFILE.name}`).")
else:
    st.info("You are looking at **made-up example numbers**. Set up your profile once (ages, pay, CPF, "
            "savings, rent) and the app will use it every time.")
    if st.button("Set up your profile", type="primary"):
        st.session_state["edit_profile"] = True
        st.rerun()
if sb.button("Edit your profile" if has_profile else "Set up your profile", key="edit_profile_button"):
    st.session_state["edit_profile"] = True
    st.rerun()

main_box = sb.container()   # always visible: what the four answers depend on most
whatif_box = sb.container()
flat_more = sb.expander("More: flat and renovation")
loan_more = sb.expander("More: buyers, loan and CPF")
stress_more = sb.expander("More: stress test")

main_box.header("Your plan")
price = main_box.number_input("Price today (S$)", 100_000, 2_000_000, 600_000, 1_000)
reno_mode = main_box.radio("Renovation cost", ["One total", "Itemised"], horizontal=True)
if reno_mode == "One total":
    reno = {"renovation_budget": main_box.number_input("Renovation + furnishing, today's prices (S$)",
                                                       0, 300_000, DEFAULT_RENOVATION, 5_000)}
else:
    rows = main_box.data_editor(
        pd.DataFrame({"item": list(DEFAULT_RENO_ITEMS), "cost": list(DEFAULT_RENO_ITEMS.values())}),
        num_rows="dynamic", hide_index=True, key="reno_items", use_container_width=True,
        column_config={"item": st.column_config.TextColumn("Item", width="medium"),
                       "cost": st.column_config.NumberColumn("S$", min_value=0, step=500, format="%d",
                                                             width="small")},
    )
    items: dict[str, float] = {}
    for name, cost in zip(rows["item"], rows["cost"]):
        if isinstance(name, str) and name.strip() and pd.notna(cost):
            items[name.strip()] = items.get(name.strip(), 0.0) + float(cost)
    main_box.markdown(f"**Renovation total:** {money(sum(items.values()))} (today's prices)")
    reno = {"renovation_items": items}

purchase_month = main_box.slider("Buy in how many months?", 0, 60, 0, help="0 = this month")
main_box.caption(f"Buying in **{when(purchase_month)}**; keys in {when(purchase_month + 1)}.")

whatif_box.header("What if")
starts = {}
for key, label in (("you", "You"), ("partner", "Partner")):
    starts[key] = whatif_box.number_input(
        f"{label}: starts working in how many months?", 0, 120, household.person(key).income_starts_month, 1,
        key=f"starts_{key}", help="0 = working now. Before then: no pay and no CPF contributions, and a bank or "
                                  "HDB assesses the loan and grants without this income. After that, the salary "
                                  "in your profile applies, with raises every 12 months from the first pay "
                                  "and a bonus in proportion to the months worked.")
    if starts[key]:
        whatif_box.caption(f"{label}: first pay in {when(starts[key])}.")
household = household.model_copy(update={
    k: household.person(k).model_copy(update={"income_starts_month": starts[k]}) for k in starts})
etf_return = whatif_box.number_input(
    "Investment return per year (%)", -10.0, 20.0, round(household.etf_return * 100, 2), 0.5, key="whatif_etf_return",
    help="Starts at your profile's value. A higher return makes waiting (and staying invested) look better."
) / 100
rent_growth = whatif_box.number_input(
    "Rent increase per year (%)", -10.0, 20.0, round(household.rent_growth * 100, 2), 0.5, key="whatif_rent_growth",
    help="Starts at your profile's value. Rent goes up every 12 months from today, until you move in. A higher "
         "increase makes waiting look worse."
) / 100
household = household.model_copy(update={"etf_return": etf_return, "rent_growth": rent_growth})
prepay_amount = whatif_box.number_input(
    "Pay off part of the loan early (S$, 0 = no)", 0, 2_000_000, 0, 5_000, key="prepay_amount",
    help="Paid from cash above your emergency buffer, then investments; never from CPF. Compared in the 'After "
         "buying' tab with keeping that money invested.")
prepayment = None
if prepay_amount:
    prepay_years = whatif_box.number_input("After how many years of the loan?", 0, 29, 3, 1, key="prepay_years",
                                           help="Counted from getting the keys. A bank loan usually charges about "
                                                "1.5% during the lock-in (taken as the fixed-rate period); an HDB "
                                                "loan charges nothing.")
    prepay_yearly = whatif_box.checkbox("Repeat every year until the loan is paid off", key="prepay_yearly")
    prepay_keep = whatif_box.radio("Then", ["Same instalment, shorter loan", "Lower instalment, same end date"],
                                   key="prepay_mode") == "Same instalment, shorter loan"
    prepayment = Prepayment(amount=prepay_amount, after_months=12 * prepay_years, every_year=prepay_yearly,
                            keep_instalment=prepay_keep)
    whatif_box.caption(f"First early repayment in {when(purchase_month + 1 + 12 * prepay_years)}.")

residency = {}
for key, label in (("you", "You"), ("partner", "Partner")):
    current = household.person(key).residency
    residency[key] = loan_more.selectbox(f"{label}: residency", list(RESIDENCY),
                                         index=list(RESIDENCY).index(current), format_func=RESIDENCY.get,
                                         key=f"residency_{key}")
household = household.model_copy(update={
    k: household.person(k).model_copy(update={"residency": residency[k]}) for k in residency})
loan_more.caption("Residency decides ABSD, the HDB loan and grants. A foreigner cannot own an HDB flat.")
owners = loan_more.radio("Owners", ["joint", "solo"], horizontal=True)
incomes = (household.you.gross_monthly_income, household.partner.gross_monthly_income)
income_split = round(100 * incomes[0] / sum(incomes)) if sum(incomes) else 50
split = 100
if owners == "joint":
    preset = loan_more.radio("Payment split", ["50/50", "By income", "Custom"], horizontal=True)
    if preset == "50/50":
        split = 50
    elif preset == "By income":
        split = income_split
    else:
        split = loan_more.slider("Your share (%)", 0, 100, 50)
# Inputs that only matter with a citizen owner are hidden otherwise: grants (flat size, proximity) need a citizen
# owner and a citizen or PR spouse; an HDB loan needs a citizen owner.
citizen_owner = any(residency[k] == "citizen" for k in (["you"] if owners == "solo" else PEOPLE))
grants_possible = grant_household(household, Decisions(owners=owners)) is not None

# No key: the widget's identity includes its default, so a new price resets the valuation to match it.
valuation = flat_more.number_input("Valuation today (S$)", 100_000, 2_000_000, int(price), 1_000,
                                   help="Resets to the price whenever the price changes.")
lease = flat_more.slider("Remaining lease (years)", 20, 99, 70)
flat_size = "2-4 room"
if grants_possible:
    flat_size = flat_more.radio("Flat size", ["2-4 room", "5-room or bigger"], horizontal=True,
                                help="Sets the Family Grant: smaller grant for 5-room or bigger.")
growth = flat_more.slider("Price growth per year (%)", -3.0, 6.0, 2.0, 0.5) / 100
reno_growth = flat_more.slider("Renovation cost rise per year (%)", 0.0, 8.0, 3.0, 0.5,
                               help="Applied until the purchase month, so buying later costs more.") / 100
contingency = flat_more.slider("Renovation contingency (%)", 0, 30, 10) / 100
reno_months = flat_more.slider("Months of renovation before moving in", 0, 6, 2)
agent = flat_more.slider("Buyer's agent fee (% of price, incl. GST)", 0.0, 5.0, 1.0, 0.25,
                         help="About 1% is common if you hire your own agent; set 0 if you buy without one. "
                              "Commission is negotiable; there is no legal cap.") / 100

LOAN_TYPES = {"bank": "Bank loan", "hdb": "HDB loan (needs a citizen owner)"}
loan_type = "bank"
if citizen_owner:
    loan_type = loan_more.radio("Loan", list(LOAN_TYPES), format_func=LOAN_TYPES.get, horizontal=True)
else:
    loan_more.caption("Bank loan only: an HDB loan needs a citizen owner.")
tenure = loan_more.slider("Tenure (years)", 5, 30, 25,
                          help="HDB loan: at most 25 years, 65 minus the owners' average age, and lease minus 20.")
PROXIMITY = {"none": "No", "near": "Within 4 km", "with": "Living with them"}
proximity = "none"
if grants_possible:
    proximity = loan_more.radio("Near parents or children? (Proximity Housing Grant)", list(PROXIMITY),
                                format_func=PROXIMITY.get, horizontal=True)
else:
    loan_more.caption("No housing grants: they need a citizen owner and a citizen or PR spouse.")
use_max = loan_more.checkbox("Borrow the maximum allowed", True)
loan_amount = "max" if use_max else loan_more.number_input("Loan amount (S$)", 0, 2_000_000, 500_000, 5_000)
cap_you = loan_more.number_input("Your CPF into downpayment, cap (S$, 0 = none, blank = max)", value=None,
                                 min_value=0)
cap_partner = loan_more.number_input("Partner CPF into downpayment, cap (S$)", value=None, min_value=0)
cpf_you = loan_more.checkbox("Use your CPF for monthly instalment", True)
cpf_partner = loan_more.checkbox("Use partner CPF for monthly instalment", True)
hdb = loan_type == "hdb"   # bank rate sliders stay (disabled) so their values survive switching loan type
rate_fixed = loan_more.slider("Bank: fixed rate (%)", 1.0, 5.0, 2.6, 0.05, disabled=hdb, key="rate_fixed") / 100
rate_years = loan_more.slider("Bank: fixed for (years)", 0, 5, 2, disabled=hdb, key="rate_years")
rate_float = loan_more.slider("Bank: rate after fixed period (%)", 1.0, 6.0, 3.0, 0.1, disabled=hdb,
                              key="rate_float") / 100
if hdb:
    loan_more.caption(f"HDB loan rate: {policy().hdb_loan.rate:.2%}, from the policy file (0.1% above the CPF OA "
                      f"rate). OA above S${policy().hdb_loan.oa_retain:,.0f} per owner must go into the price "
                      "first.")

shock_name = stress_more.selectbox(
    "Shock", ["No shock"] + [k for k in shock_presets() if k != "No shock"],
    help="Applies one bad event to every result, to see whether the plan survives it.")

try:
    scenario = Scenario(
        household=household,
        property=Property(price=price, valuation=valuation, remaining_lease_years=lease, price_growth=growth,
                          flat_size=flat_size, **reno, renovation_contingency_pct=contingency, reno_months=reno_months,
                          renovation_growth=reno_growth, agent_fee_pct=agent),
        decisions=Decisions(
            purchase_month=purchase_month, owners=owners, payment_split_pct=split, tenure_years=tenure,
            loan_amount=loan_amount, loan_type=loan_type, proximity=proximity,
            cpf_downpayment_you="max" if cap_you is None else cap_you,
            cpf_downpayment_partner="max" if cap_partner is None else cap_partner,
            cpf_for_monthly_you=cpf_you, cpf_for_monthly_partner=cpf_partner,
            rate_fixed=rate_fixed, rate_fixed_years=rate_years, rate_float=rate_float, prepayment=prepayment,
        ),
    )
    scenario = scenario.model_copy(update={"shocks": shock_presets()[shock_name]})
except ValueError as e:
    st.error(f"Invalid input: {e}")
    st.stop()

P = policy()
result, baseline, summary = run(scenario, P)
plain = run(without_prepayment(scenario), P)[0] if prepayment is not None else result   # no early repayment

END = when(scenario.horizon_months() - 1)   # last month simulated

st.title("Resale HDB purchase simulator")
st.caption("Amounts in future dollars unless marked as today's money. Planning estimates, not financial advice.")

# ---------------- The main answer: always visible, above the tabs ----------------
COLOUR = {"Comfortable": "green", "Acceptable": "blue", "Stretched": "orange", "Not feasible": "red"}


def rated(rating: str) -> str:
    return f":{COLOUR[rating]}[{rating}]"


st.markdown(f"### Buying in {when(purchase_month)}: {rated(summary.rating)}")
st.caption(f"**Comfortable**: at least {household.rating.comfortable_liquid_months:g} months of spending "
           "always in cash + investments, and cash pays at most "
           f"{household.rating.comfortable_instalment_share:.0%} of take-home pay towards the instalment.")
for r in summary.reasons:
    st.error(r)

# When to buy: the two headline answers; the table is in its own tab
months = [m for m in range(0, 61, 3) if m + 1 < scenario.horizon_months()]
worth_month = min(10 * 12 - 1, scenario.horizon_months() - 1)
timing = when_to_buy(scenario, P, months, worth_month)
best = timing[timing["rating"] == "Comfortable"]
if not best.empty:
    st.success(f"Earliest Comfortable time to buy: **{when(best['month'].min())}**")
else:
    st.warning(f"No Comfortable time to buy before {when(months[-1])} at this price and renovation; "
               "see the Price tab.")
feasible = timing[timing["rating"] != "Not feasible"]
# Net worth is only used to compare dates, in today's money; an infeasible date has nothing to compare
todays_money = (1 + household.expense_inflation) ** ((worth_month + 1) / 12)
reference = None if feasible.empty else feasible.iloc[0]
if len(feasible) > 1:
    top_row = feasible.loc[feasible["net_worth"].idxmax()]
    last_row = feasible.iloc[-1]
    if top_row["month"] == last_row["month"]:
        st.info(f"**Waiting pays off**: buying in {when(top_row['month'])} leaves you the most by "
                f"{when(worth_month)}.")
    else:
        st.info(f"**Buy now or wait?** Buying in {when(top_row['month'])} leaves you the most by "
                f"{when(worth_month)}: "
                f"{money((top_row['net_worth'] - last_row['net_worth']) / todays_money)} more than "
                f"waiting until {when(last_row['month'])}.")

if summary.warnings:
    with st.expander(f"Notes ({len(summary.warnings)})"):
        for w in summary.warnings:
            st.warning(dated(w))

NO_PLAN = "Nothing to show: this purchase isn't possible. See the reason at the top."
cost_tab, when_tab, price_tab, need_tab, after_tab, policy_tab = st.tabs(
    ["Cost", "When to buy", "Price", "Money needed", "After buying", "Policy"])

# ---------------- Cost: what the flat costs, and what pays for it ----------------
with cost_tab:
    need = money_needed(result, baseline, scenario)
    cost = costs(result, need)
    if cost is None:
        st.info(NO_PLAN)
    else:
        st.subheader("What you pay upfront")
        st.metric(f"Upfront, buying in {when(purchase_month)}", money(cost.upfront),
                  help="Everything the loan doesn't cover: downpayment, stamp duty, fees, renovation and moving.")
        c = st.columns(2)
        rows = {"Downpayment": cost.downpayment, **cost.items}
        due = [when(cost.due.get(k, purchase_month)) for k in rows]
        c[0].dataframe(pd.DataFrame({"Cost": [*rows, "Total"], "When": [*due, ""],
                                     "Amount": [money(v) for v in [*rows.values(), cost.upfront]]}),
                       hide_index=True, height=table_height(len(rows) + 1))
        paid = dict(cost.paid_by)
        paid.pop("Loan")
        ahead = saving_plan(baseline, scenario, need)
        cpf_owners = {"you": "Your CPF", "partner": "Partner's CPF"}
        cpf_in = {k: float(result.frame.loc[purchase_month, f"oa_contrib_{k}"]) for k in cpf_owners}   # that month
        if not ahead.months:
            # Buying now: this month's contributions can pay too, so show them apart from today's balance
            for k, name in cpf_owners.items():
                if k in ahead.cpf_by:
                    src = by_source(paid[f"{name} OA"], ahead.cpf_by[k], cpf_in[k])
                    paid[f"{name} OA"] = src.today
                    paid[f"{name}: this month's contribution"] = src.added
        else:
            # Buying later: split CPF and cash + investments into today's money, what is added before then, and growth
            for k, name in cpf_owners.items():
                amount = paid.pop(f"{name} OA")
                if k in ahead.cpf_by:
                    src = by_source(amount, ahead.cpf_by[k], cpf_in[k])
                    paid.update({f"{name}: today": src.today, f"{name}: new contributions": src.added,
                                 f"{name}: interest": src.growth})
            liquid = paid.pop("Cash") + paid.pop("Investments to sell")
            src = by_source(liquid, ahead.liquid)
            now = today_split(src.today, household.cash, household.etf_value, need.buffer)
            paid.update({"Bank cash": now.cash, "Investments to sell": now.etf, "Emergency buffer": now.buffer,
                         "New savings": src.added, "Investment growth": src.growth})
        paid = {k: v for k, v in paid.items() if v > 0.5}
        c[1].dataframe(pd.DataFrame({"Paid by": [*paid, "Total"],
                                     "Amount": [money(v) for v in [*paid.values(), cost.upfront]]}),
                       hide_index=True, height=table_height(len(paid) + 1))
        price_note = " (with price growth)" if purchase_month else ""
        notes = [f"Downpayment = flat price {money(cost.price)}{price_note} − loan {money(cost.loan)}."]
        if ahead.months:
            notes.append(f"'New' and growth/interest = from now until {when(purchase_month)}; they are used "
                         "first, then what you have today.")
        if cost.cov > 0.5:
            notes.append(f"The price includes {money(cost.cov)} cash over valuation (COV), which must be cash.")
        if result.plan.grants.total:
            g = result.plan.grants
            notes.append(f"Grants: Family {money(g.family)}, Enhanced {money(g.ehg)}, Proximity "
                         f"{money(g.phg)}.")
        if notes:
            st.caption(" ".join(notes))

        own = ownership(plain)
        if cost.loan > 0.5:
            # Monthly instalment: who pays it and where it goes, first month and over the whole loan
            st.subheader("Monthly instalment")
            parts_cpf = cpf_breakdown(plain, scenario)
            total_paid = float(plain.frame["instalment"].sum())
            st.metric(f"Monthly instalment over {tenure} years", money(summary.instalment),
                      help="Fixed-rate period first; a bank loan's instalment changes when the rate does.")
            span = "Whole loan" if own.owed < 0.5 else f"Until {when(own.until)}"

            def instalment_table(name: str, rows: dict[str, tuple[float, float]]) -> pd.DataFrame:
                rows = {k: v for k, v in rows.items() if max(v) > 0.5}
                return pd.DataFrame({
                    name: [*rows, "Total"],
                    "First month": [money(v[0]) for v in rows.values()] + [money(summary.instalment)],
                    span: [money(v[1]) for v in rows.values()] + [money(total_paid)],
                })
            c = st.columns(2)
            c[0].dataframe(instalment_table("Goes to", {
                "Loan interest": (own.interest_first, own.interest),
                "Paying back the loan": (summary.instalment - own.interest_first, total_paid - own.interest),
            }), hide_index=True)
            c[1].dataframe(instalment_table("Paid from", {
                "Your CPF OA": (parts_cpf["you"]["instalment_first_month"], parts_cpf["you"]["instalments_total"]),
                "Partner's CPF OA": (parts_cpf["partner"]["instalment_first_month"],
                                     parts_cpf["partner"]["instalments_total"]),
                "Cash": (summary.instalment - sum(p["instalment_first_month"] for p in parts_cpf.values()),
                         total_paid - sum(p["instalments_total"] for p in parts_cpf.values())),
            }), hide_index=True)
            st.caption("CPF pays until the OA runs dry or hits a CPF limit (see Notes); cash pays the rest.")

        # Everything paid for the flat, from the upfront payment to the last instalment
        st.subheader("Total cost of owning the flat")
        rows = {"Upfront (above)": cost.upfront, "Paying back the loan": own.loan_repaid,
                "Loan interest": own.interest, "Running costs": own.running}
        rows = {k: v for k, v in rows.items() if v > 0.5}
        total_own = sum(rows.values())
        st.metric(f"Total cost until {when(own.until)}", money(total_own),
                  help="Until the last instalment, or the end of the simulation if that comes first.")
        st.dataframe(pd.DataFrame({"Cost": [*rows, "Total"],
                                   "Amount": [money(v) for v in [*rows.values(), total_own]]}),
                     hide_index=True)
        st.caption("Running costs from move-in: town council fees, property tax and insurance, at today's prices. "
                   "Rent before you move in and living costs aren't included.")
        if own.owed > 0.5:
            st.caption(f"The simulation ends in {when(own.until)} with {money(own.owed)} of the loan still to pay, "
                       "so later instalments aren't counted.")
        if prepayment is not None:
            st.caption("Without early repayment (see the After buying tab).")

# ---------------- When to buy ----------------
with when_tab:
    st.subheader("When should you buy?")
    if reference is None:
        versus, compared = "Compared with buying now", ["—"] * len(timing)
    else:
        since = "now" if reference["month"] == 0 else f"in {when(reference['month'])}"
        versus = f"Compared with buying {since}"
        compared = ["—" if row.rating == "Not feasible" or row.month == reference["month"]
                    else gap((row.net_worth - reference["net_worth"]) / todays_money)
                    for row in timing.itertuples()]
    st.dataframe(pd.DataFrame({
        "Buy in": timing["month"].map(when),
        "Rating": timing["rating"],
        "Spare after buying": timing["spare_cash"].map(money),
        "Lowest savings": timing["lowest"].map(money),
        versus: compared,
    }), hide_index=True, height=table_height(len(timing)))
    st.caption("Cash + investments: spare excludes your emergency buffer, lowest includes it. Compared = by "
               f"{when(worth_month)}, in today's money.")

# ---------------- Price and renovation ----------------
with price_tab:
    st.subheader("Can you afford a pricier flat, or should you look cheaper?")
    reno_now = scenario.property.renovation_total
    top_price = max_price(scenario, P, renovation=reno_now)
    if top_price is None:
        st.warning(f"No price from S$100,000 is Comfortable in {when(purchase_month)} with "
                   f"{money(reno_now)} of renovation.")
    else:
        margin = top_price - price
        verdict = (f"{money(margin)} more than the price you entered" if margin >= 0
                   else f"look about {money(-margin)} cheaper than the price you entered")
        about = "at least" if top_price >= 2_000_000 else "about"
        st.success(f"With {money(reno_now)} of renovation, the most you can pay and stay Comfortable is "
                   f"{about} **{money(top_price)}** (today's price): {verdict}.")
    # Columns span your price and the edge of Comfortable, so the grid shows where the rating changes.
    edge = top_price if top_price is not None else 100_000
    lo, hi = max(min(price, edge) - 100_000, 100_000), min(max(price, edge) + 50_000, 2_000_000)
    prices = sorted({price, *(round(lo + i * (hi - lo) / 5, -4) for i in range(6))})
    renos = sorted({max(0, round(reno_now + d, -3)) for d in (-20_000, 0, 20_000, 40_000)})
    grid = affordability_grid(scenario, P, prices, renos)
    grid.index = pd.Index([money(r) for r in grid.index], name="Renovation ↓ / Price →")
    grid.columns = [money(p) for p in grid.columns]
    st.dataframe(grid, height=table_height(len(grid)))
    st.caption(f"Rating if you buy in {when(purchase_month)}: today's price (columns) by renovation budget "
               "(rows).")

# ---------------- Money needed by the purchase date ----------------
with need_tab:
    st.subheader(f"How much money do you need by {when(purchase_month)}?")
    if need is None:
        st.info(NO_PLAN)
    else:
        if need.spare_cash >= 0:
            st.success(f"You can spend up to **{money(need.spare_cash)}** of cash + investments before "
                       f"{when(purchase_month)} and still buy, buffer intact.")
        elif need.left_after_paying >= 0:
            st.warning(f"**{money(-need.spare_cash)}** short of keeping your full buffer in {when(purchase_month)}.")
        else:
            st.error(f"You can't pay for this in {when(purchase_month)}: **{money(-need.left_after_paying)}** short, "
                     "even after using your whole buffer.")
        have = [need.have_cash, need.have_etf, need.cpf_available]
        used = [need.cash_to_use, need.etf_to_sell, need.from_cpf]
        st.dataframe(pd.DataFrame({
            "": ["Cash", "Investments", "CPF OA (owners)"],
            f"You will have by {when(purchase_month)}": [money(v) for v in have],
            "Used for the purchase": [money(v) for v in used],
            "Left over": [money(h - u) for h, u in zip(have, used)],
        }), hide_index=True)
        if need.spare_cash < 0:
            sell = f"**Sell all {money(need.etf_to_sell)} of investments.** " if need.etf_to_sell > 0.5 else ""
            st.caption(f"{sell}That leaves about {money(max(0.0, need.left_after_paying))} of your "
                       f"{money(need.buffer)} buffer.")
        elif need.etf_to_sell > 0.5:
            st.caption(f"**Sell about {money(need.etf_to_sell)} of investments**; keep {money(need.buffer)} in cash as "
                       "your buffer.")
        else:
            st.caption(f"**No investments to sell**: cash above your {money(need.buffer)} buffer covers it.")

        st.markdown(f"**How you get there: saving and CPF from now until {when(purchase_month)}**")
        plan_ahead = ahead
        if plan_ahead.months == 0:
            st.caption("Buying now: nothing to save; it all comes from what you have today.")
        else:
            pots = {"Cash": (plan_ahead.cash, plan_ahead.cash_target),
                    "Investments": (plan_ahead.etf, plan_ahead.etf_target)}
            for k, pot in plan_ahead.cpf_by.items():
                pots[f"CPF OA: {'you' if k == 'you' else 'partner'}"] = (pot, plan_ahead.cpf_target_by[k])

            per_month = [money(b.added_per_month) for b, _ in pots.values()]
            for i, k in enumerate(plan_ahead.cpf_by, start=2):   # after Cash and Investments
                first = household.person(k).income_starts_month
                if first:
                    per_month[i] = (f"{per_month[i]} from {when(first)}" if first < purchase_month
                                    else f"None before {when(first)}")
            moved = {"Moved between cash and investments": [gap(b.moved) if abs(b.moved) > 0.5 else "—"
                                                     for b, _ in pots.values()]}
            st.dataframe(pd.DataFrame({
                "": list(pots),
                "Today": [money(b.today) for b, _ in pots.values()],
                "You add per month": per_month,
                f"Added by {when(purchase_month)}": [money(b.added) for b, _ in pots.values()],
                **(moved if abs(plan_ahead.etf.moved) > 0.5 else {}),
                "Growth and interest": [money(b.growth) for b, _ in pots.values()],
                f"By {when(purchase_month)}": [money(b.by_then) for b, _ in pots.values()],
                "The purchase needs": [money(t) for _, t in pots.values()],
            }), hide_index=True, height=table_height(len(pots)), column_config={
                "You add per month": st.column_config.TextColumn(
                    help="Take-home pay after rent and spending. It fills your cash buffer first; the rest is "
                         "invested. CPF OA: contributions, averaged over the months worked."),
                "The purchase needs": st.column_config.TextColumn(
                    help="Cash includes the emergency buffer you keep. Investments = how much to sell.")})
            lq = plan_ahead.liquid
            need_lq = lq.needed_per_month(plan_ahead.liquid_target)
            st.markdown(f"**Cash + investments:** target {money(need_lq)} a month "
                        f"({saving_status(lq.added_per_month, need_lq)})",
                        help=f"You'll save {money(lq.added_per_month)} a month on average until "
                             f"{when(purchase_month)}. The target pays for the flat and keeps your full buffer.")
            short = any(b.needed_per_month(plan_ahead.cpf_target_by[k]) > b.added_per_month + 0.5
                        for k, b in plan_ahead.cpf_by.items())
            st.markdown("**CPF:** " + (":orange[falls short; cash pays the rest]" if short else
                                       ":green[covers each owner's share]"))

        if purchase_month:
            hh = household
            rises = {hh.you.salary_growth, hh.partner.salary_growth}
            pay = (f"pay {yearly(hh.you.salary_growth)}" if len(rises) == 1 else
                   f"your pay {yearly(hh.you.salary_growth)}, partner's {yearly(hh.partner.salary_growth)}")
            starting = "".join(f", {'you' if k == 'you' else 'partner'} working from "
                               f"{when(hh.person(k).income_starts_month)}"
                               for k in PEOPLE if hh.person(k).income_starts_month)
            rent_rise = f" ({yearly(hh.rent_growth)})" if hh.rent_growth else ""
            st.caption(f"Assumes: rent {money(hh.rent)}{rent_rise}, spending {money(hh.monthly_expenses)}, {pay}, "
                       f"investments {yearly(hh.etf_return)}{starting}.")

# ---------------- After buying: what is left, without any early repayment (its own section below) ----------------
with after_tab:
    left = money_left(plain, need.have_liquid if need is not None else None)
    st.subheader("How much is left after buying?")
    if left is None:
        st.info(NO_PLAN)
    else:
        def balances(row) -> list[str]:
            cash, invested = float(row["cash"]), float(row["etf"])
            return [money(cash), money(invested), money(cash + invested), money(row["oa_you"] + row["oa_partner"])]

        hh = household
        before = (baseline.frame.loc[purchase_month - 1] if purchase_month else
                  {"cash": hh.cash, "etf": hh.etf_value, "oa_you": hh.you.cpf_oa, "oa_partner": hh.partner.cpf_oa})
        stages = {"Just before buying": [when(purchase_month), *balances(before)]}
        after = {"After moving in": left.move_in_month, "Lowest point": left.lowest_month,
                 "Back to pre-purchase": left.recovered_month}
        for label, m in sorted(after.items(), key=lambda x: math.inf if x[1] is None else x[1]):   # in date order
            stages[label] = ([f"Not by {END}", *["—"] * 4] if m is None else
                             [when(m), *balances(plain.frame.loc[m])])
        st.dataframe(pd.DataFrame([[k, *v] for k, v in stages.items()],
                                  columns=["", "When", "Cash", "Investments", "Cash + investments", "CPF OA"]),
                     hide_index=True, height=table_height(len(stages)))
        st.caption("Both of you together. Lowest and back to pre-purchase go by cash + investments; CPF OA can pay "
                   "the instalment, but not daily costs.")
        if prepayment is not None:
            st.caption("Without early repayment (see below).")

    # What if: paying off early, against keeping the money invested
    if prepayment is not None and result.plan is not None:
        st.subheader("What if you pay off early?")
        end_month = scenario.horizon_months() - 1
        effect = prepayment_effect(scenario, P, result, [worth_month, end_month], without=plain)
        if effect is None:
            st.warning("No early repayment made: no loan left, nothing above the buffer, or the date is past "
                       "the simulation.")
        else:
            def ends(m):
                return when(m) if m is not None else f"after {END}"
            c = st.columns(3)
            c[0].metric("Paid off early", money(effect.prepaid),
                        help=f"First in {when(effect.first_month)}." + (" Repeated every year." if
                                                                        prepayment.every_year else ""))
            c[1].metric("Interest saved", money(effect.interest_saved),
                        help=f"Up to {END}, when the simulation ends.")
            if prepayment.keep_instalment:
                c[2].metric("Loan paid off", ends(effect.last_payment),
                            f"instead of {ends(effect.last_payment_without)}", delta_color="off")
            else:
                c[2].metric("Instalment after", money(effect.instalment_after),
                            f"from {money(effect.instalment_before)}", delta_color="off")
            rows = {"Cash (that month's savings)": effect.from_cash,
                    "Investments sold": effect.from_etf + effect.etf_fees}
            uses = {"Paid off the loan": effect.prepaid, "Early-repayment penalty": effect.penalties,
                    "Investment selling fees": effect.etf_fees}
            c = st.columns(2)
            c[0].dataframe(pd.DataFrame({"Paid from": [*rows, "Total"],
                                         "Amount": [money(v) for v in [*rows.values(), sum(rows.values())]]}),
                           hide_index=True)
            uses = {k: v for k, v in uses.items() if v > 0.5}
            c[1].dataframe(pd.DataFrame({"Used for": [*uses, "Total"],
                                         "Amount": [money(v) for v in [*uses.values(), sum(uses.values())]]}),
                           hide_index=True)
            st.caption("Cash above your buffer goes first, then investments; the buffer is never used.")
            if effect.penalties > 0.5:
                st.caption(f"The {money(effect.penalties)} penalty is for repaying in a bank loan's lock-in "
                           "(the fixed-rate period); wait until it ends to avoid it.")
            gains = [(m, effect.net_worth_gain[m]) for m in dict.fromkeys([worth_month, end_month])]
            verdict = []
            for m, gain in gains:
                side = "paying off early" if gain >= 0 else "keeping the money invested"
                verdict.append(f"by {when(m)}, **{side}** leaves you {money(abs(gain))} better off")
            text = "; ".join(verdict)
            st.info(text[0].upper() + text[1:] + ".")
            st.caption(f"Against keeping that money invested at {household.etf_return:.1%} a year. Paying off "
                       "earns the loan rate, guaranteed; investments may earn more but can fall.")

# ---------------- Policy: the rules behind the answers ----------------
with policy_tab:
    st.write(f"Rules last checked: **{P.checked_on}**. Re-check against the sources before relying on results.")
    st.code(Path(DEFAULT_POLICY_PATH).read_text(), language="yaml")
