"""Streamlit UI. No rule logic here: it builds a Scenario, calls the engine, and draws the results."""

import os
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import yaml

from engine.household import (
    PEOPLE, DEFAULT_RENOVATION, Decisions, Household, Person, Property, Scenario, load_household, save_household,
)
from engine.montecarlo import run_monte_carlo
from engine.policy import DEFAULT_POLICY_PATH, load_policy
from engine.rating import cpf_breakdown, milestones
from engine.scenarios import earliest, run, shock_presets, shock_table, sweep, with_field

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
# A wider sidebar so the itemised renovation table fits; it can still be dragged wider.
st.markdown("<style>[data-testid='stSidebar'] {min-width: 420px;}</style>", unsafe_allow_html=True)


@st.cache_resource
def policy():
    return load_policy()


def money(x: float | None) -> str:
    return "—" if x is None or pd.isna(x) else f"S${x:,.0f}"


TODAY = date.today()


def when(month: int) -> str:
    """Simulated month index -> calendar month, e.g. 'Mar 2027' (month 0 is this month)."""
    years, m = divmod(TODAY.month - 1 + int(month), 12)
    return date(TODAY.year + years, m + 1, 1).strftime("%b %Y")


def calendar_year(months):
    return TODAY.year + (TODAY.month - 1 + months) / 12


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
            etf_value=c[1].number_input("ETF investments (S$)", 0, 10_000_000, int(start.etf_value), 1_000,
                                        key="pf_etf"),
            monthly_expenses=c[2].number_input("Living costs per month, excl. rent (S$)", 0, 100_000,
                                               int(start.monthly_expenses), 100, key="pf_expenses"),
            rent=c[0].number_input("Rent per month now (S$)", 0, 50_000, int(start.rent), 100, key="pf_rent"),
            buffer_months=c[1].number_input("Cash buffer to keep (months of spending)", 0.0, 36.0,
                                            float(start.buffer_months), 1.0, key="pf_buffer"),
            etf_return=c[2].number_input("Expected ETF return per year (%)", -10.0, 20.0, start.etf_return * 100,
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

sb.header("Buyers")
residency = {}
for key, label in (("you", "You"), ("partner", "Partner")):
    current = household.person(key).residency
    residency[key] = sb.selectbox(f"{label}: residency", list(RESIDENCY), index=list(RESIDENCY).index(current),
                                  format_func=RESIDENCY.get, key=f"residency_{key}")
household = household.model_copy(update={
    k: household.person(k).model_copy(update={"residency": residency[k]}) for k in residency})
sb.caption("Decides ABSD, the HDB loan and grants. A foreigner cannot own an HDB flat.")

sb.header("Flat")
price = sb.number_input("Price today (S$)", 100_000, 2_000_000, 600_000, 1_000)
valuation = sb.number_input("Valuation today (S$)", 100_000, 2_000_000, int(price), 1_000, key="valuation")
lease = sb.slider("Remaining lease (years)", 20, 99, 70)
flat_size = sb.radio("Flat size", ["2-4 room", "5-room or bigger"], horizontal=True,
                     help="Sets the Family Grant: smaller grant for 5-room or bigger.")
growth = sb.slider("Price growth per year (%)", -3.0, 6.0, 2.0, 0.5) / 100
reno_mode = sb.radio("Renovation cost", ["One total", "Itemised"], horizontal=True)
if reno_mode == "One total":
    reno = {"renovation_budget": sb.number_input("Renovation + furnishing, today's prices (S$)",
                                                 0, 300_000, DEFAULT_RENOVATION, 5_000)}
else:
    rows = sb.data_editor(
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
    sb.markdown(f"**Renovation total:** {money(sum(items.values()))} (today's prices)")
    reno = {"renovation_items": items}
reno_growth = sb.slider("Renovation cost rise per year (%)", 0.0, 8.0, 3.0, 0.5,
                        help="Applied until the purchase month, so buying later costs more.") / 100
contingency = sb.slider("Renovation contingency (%)", 0, 30, 10) / 100
reno_months = sb.slider("Months of renovation before moving in", 0, 6, 2)
agent = sb.slider("Buyer's agent fee (% of price, incl. GST)", 0.0, 5.0, 0.0, 0.25,
                  help="0 if you buy without an agent. Commission is negotiable; there is no legal cap.") / 100

sb.header("Decisions")
buy = sb.checkbox("Buy (untick to see the keep-renting baseline only)", True)
purchase_month = sb.slider("Buy in how many months?", 0, 60, 0, help="0 = this month") if buy else None
if purchase_month is not None:
    sb.caption(f"Buying in **{when(purchase_month)}**; keys in {when(purchase_month + 1)}.")
owners = sb.radio("Owners", ["joint", "solo"], horizontal=True)
incomes = (household.you.gross_monthly_income, household.partner.gross_monthly_income)
income_split = round(100 * incomes[0] / sum(incomes)) if sum(incomes) else 50
split = 100
if owners == "joint":
    preset = sb.radio("Payment split", ["50/50", "By income", "Custom"], horizontal=True)
    if preset == "50/50":
        split = 50
    elif preset == "By income":
        split = income_split
    else:
        split = sb.slider("Your share (%)", 0, 100, 50)
LOAN_TYPES = {"bank": "Bank loan", "hdb": "HDB loan (needs a citizen owner)"}
loan_type = sb.radio("Loan", list(LOAN_TYPES), format_func=LOAN_TYPES.get, horizontal=True)
tenure = sb.slider("Tenure (years)", 5, 30, 25,
                   help="HDB loan: at most 25 years, 65 minus the owners' average age, and lease minus 20.")
PROXIMITY = {"none": "No", "near": "Within 4 km", "with": "Living with them"}
proximity = sb.radio("Near parents or children? (Proximity Housing Grant)", list(PROXIMITY),
                     format_func=PROXIMITY.get, horizontal=True)
use_max = sb.checkbox("Borrow the maximum allowed", True)
loan_amount = "max" if use_max else sb.number_input("Loan amount (S$)", 0, 2_000_000, 500_000, 5_000)
cap_you = sb.number_input("Your CPF into downpayment, cap (S$, 0 = none, blank = max)", value=None, min_value=0)
cap_partner = sb.number_input("Partner CPF into downpayment, cap (S$)", value=None, min_value=0)
cpf_you = sb.checkbox("Use your CPF for monthly instalment", True)
cpf_partner = sb.checkbox("Use partner CPF for monthly instalment", True)
hdb = loan_type == "hdb"   # bank rate sliders stay (disabled) so their values survive switching loan type
rate_fixed = sb.slider("Bank: fixed rate (%)", 1.0, 5.0, 2.6, 0.05, disabled=hdb, key="rate_fixed") / 100
rate_years = sb.slider("Bank: fixed for (years)", 0, 5, 2, disabled=hdb, key="rate_years")
rate_float = sb.slider("Bank: rate after fixed period (%)", 1.0, 6.0, 3.0, 0.1, disabled=hdb,
                       key="rate_float") / 100
if hdb:
    sb.caption(f"HDB loan rate: {policy().hdb_loan.rate:.2%}, from the policy file (0.1% above the CPF OA rate). "
               f"OA above S${policy().hdb_loan.oa_retain:,.0f} per owner must go into the price first.")

sb.header("Stress")
shock_name = sb.selectbox("Shock", ["No shock"] + [k for k in shock_presets(Scenario(household=household)) if k != "No shock"])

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
            rate_fixed=rate_fixed, rate_fixed_years=rate_years, rate_float=rate_float,
        ),
    )
    scenario = scenario.model_copy(update={"shocks": shock_presets(scenario)[shock_name]})
except ValueError as e:
    st.error(f"Invalid input: {e}")
    st.stop()

P = policy()
result, baseline, summary = run(scenario, P)
# ---------------- Labels: dates and plain names instead of month numbers and field names ----------------
younger = "you turn" if household.you.age <= household.partner.age else "your partner turns"
END = when(scenario.horizon_months() - 1)
END_NOTE = f"The simulation runs to {END}, when {younger} 65."
COLUMNS = {
    "rating": "Rating", "loan": "Loan", "instalment": "Monthly instalment",
    "min_liquid_months": "Lowest savings (months of spending)", "total_interest": "Total interest",
    "net_worth_end": f"Net worth in {END}", "vs_rent_end": f"Better off than renting by, {END}",
    "upfront_etf": "ETFs sold upfront", "upfront_cash": "Cash paid upfront", "reasons": "Why not feasible",
    "shock": "Scenario", "forced_sales": "Months with forced ETF sales",
    "buffer_breaches": "Months below the cash buffer",
}
MONEY_COLUMNS = {"loan", "instalment", "total_interest", "net_worth_end", "vs_rent_end", "upfront_etf",
                 "upfront_cash"}


def friendly(df: pd.DataFrame) -> pd.DataFrame:
    """Format money and months, then rename columns to plain words."""
    df = df.copy()
    for c in df.columns:
        if c in MONEY_COLUMNS:
            df[c] = df[c].map(money)
        elif c == "min_liquid_months":
            df[c] = df[c].map(lambda v: f"{v:.1f}")
    return df.rename(columns=COLUMNS)


def milestone_names(s: Scenario) -> dict[str, str]:
    """Milestone key -> 'Dec 2031 (in 5 years)' or 'Mar 2049 (you turn 55)'."""
    names = {}
    for key, month in milestones(s).items():
        note = f"you turn {key[4:]}" if key.startswith("age_") else f"in {round((month + 1) / 12)} years"
        names[key] = f"{when(month)} ({note})"
    return names


f, b = result.frame, baseline.frame
f = f.assign(year=calendar_year(f["month"]))   # charts use calendar years; the data stays monthly
YEAR = {"year": "Year"}

st.title("Resale HDB purchase simulator")
st.caption("All amounts in nominal SGD. Planning estimates, not financial advice.")

tabs = st.tabs(["Summary", "Cash flow", "CPF", "Compare", "Risk", "Policy"])

# ---------------- Summary ----------------
with tabs[0]:
    colour = {"Comfortable": "green", "Acceptable": "blue", "Stretched": "orange", "Not feasible": "red"}
    st.markdown(f"### :{colour[summary.rating]}[{summary.rating}]")
    for r in summary.reasons:
        st.error(r)
    for w in summary.warnings:
        st.warning(w)
    if result.plan:
        c = st.columns(4)
        c[0].metric("Loan", money(summary.loan), f"max {money(summary.max_loan)} ({summary.binding_limit})",
                    delta_color="off")
        c[1].metric("Monthly instalment", money(summary.instalment))
        c[2].metric("Upfront total", money(sum(summary.upfront.values())))
        c[3].metric("Lowest savings after buying", f"{summary.min_liquid_months:.1f} months",
                    help="Cash + ETFs, as months of spending, at the lowest point from the purchase on.")
        g = result.plan.grants
        if g.total:
            st.caption(f"Grants: Family {money(g.family)}, EHG {money(g.ehg)}, Proximity {money(g.phg)}; "
                       f"{money(result.plan.grant_used)} used towards the price. Grants are refunded to CPF, "
                       "with accrued interest, if you sell.")
        st.subheader("Where the upfront money comes from")
        SOURCES = {"cash": "Cash", "etf": "ETFs sold", "cpf_you": "Your CPF", "cpf_partner": "Partner's CPF",
                   "grant": "Housing grants"}
        st.dataframe(pd.DataFrame({"Source": [SOURCES.get(k, k) for k in summary.upfront],
                                   "Amount": [money(v) for v in summary.upfront.values()]}), hide_index=True)
        cpf_parts = cpf_breakdown(result, scenario)
        st.subheader("First month's instalment")
        st.dataframe(pd.DataFrame({
            "": ["From CPF", "From cash"],
            "You": [money(cpf_parts["you"]["instalment_first_month"]),
                    money(cpf_parts["you"]["instalment_cash_first_month"])],
            "Partner": [money(cpf_parts["partner"]["instalment_first_month"]),
                        money(cpf_parts["partner"]["instalment_cash_first_month"])],
        }), hide_index=True)
    st.subheader("Net worth: buying vs keep renting")
    st.caption(f"{END_NOTE} Property value starts at the price paid (including any COV).")
    worth = pd.DataFrame({"If you buy": summary.net_worth, "Better off than renting by": summary.net_worth_vs_rent,
                          "Of which cash + ETFs": summary.liquid_net_worth})
    worth = worth.drop(index="end", errors="ignore").rename(index=milestone_names(scenario))
    st.dataframe(worth.map(money))
    year_end = f["month"] % 12 == 11   # one point per year: the balance at each year end
    chart = pd.DataFrame({"year": f.loc[year_end, "year"].round().astype(int),
                          "Buy": f.loc[year_end, "net_worth"], "Keep renting": b.loc[year_end, "net_worth"]})
    st.plotly_chart(px.line(chart, x="year", y=["Buy", "Keep renting"], markers=True,
                            labels={"value": "Net worth (S$)", "variable": "", **YEAR}))

# ---------------- Cash flow ----------------
with tabs[1]:
    flows = pd.DataFrame({"year": f["year"], "Rent": f["rent"], "Instalment (cash)": f["instalment_cash"],
                          "Instalment (CPF)": f["instalment_cpf"], "Running costs": f["running"],
                          "Living costs + other debt": f["expenses"] + f["debt"]})
    st.subheader("Monthly spending")
    st.plotly_chart(px.area(flows, x="year", y=flows.columns[1:],
                            labels={"value": "S$ per month", "variable": "", **YEAR}))
    st.subheader("Savings")
    savings = pd.DataFrame({"year": f["year"], "Cash": f["cash"], "ETFs": f["etf"]})
    st.plotly_chart(px.line(savings, x="year", y=["Cash", "ETFs"], labels={"value": "S$", "variable": "", **YEAR}))

# ---------------- CPF ----------------
with tabs[2]:
    if result.plan:
        parts = cpf_breakdown(result, scenario)
        rows = {
            "Upfront: downpayment, stamp duty, legal fees": "upfront",
            "Housing grants (paid into CPF, counted as CPF used)": "grant",
            "Monthly instalment, first month": "instalment_first_month",
            f"All instalments from CPF, to {END}": "instalments_total",
            f"All instalments from cash, to {END} (for comparison)": "instalments_cash_total",
        }
        st.subheader("What your CPF pays for")
        st.dataframe(pd.DataFrame({"": list(rows),
                                   "You": [money(parts["you"][v]) for v in rows.values()],
                                   "Partner": [money(parts["partner"][v]) for v in rows.values()]}),
                     hide_index=True)
        st.subheader("CPF used so far, by purpose")
        start = f["month"] >= result.plan.purchase_month
        by_purpose = pd.DataFrame({
            "year": f["year"],
            "Upfront (own CPF)": start * sum(parts[k]["upfront"] for k in PEOPLE),
            "Grants": start * sum(parts[k]["grant"] for k in PEOPLE),
            "Monthly instalments": (f["instalment_cpf_you"] + f["instalment_cpf_partner"]).cumsum(),
        })
        st.plotly_chart(px.area(by_purpose, x="year", y=list(by_purpose.columns[1:]),
                                labels={"value": "S$ (both of you)", "variable": "", **YEAR}))
    st.subheader("CPF Ordinary Account balance")
    oa = pd.DataFrame({"year": f["year"], "You": f["oa_you"], "Partner": f["oa_partner"]})
    st.plotly_chart(px.line(oa, x="year", y=["You", "Partner"], labels={"value": "S$", "variable": "", **YEAR}))
    st.subheader("CPF to pay back into your accounts if you sell")
    st.caption("CPF used for the flat (including grants) plus the interest it would have earned.")
    used = pd.DataFrame({"year": f["year"], "You": f["cpf_used_you"] + f["accrued_you"],
                         "Partner": f["cpf_used_partner"] + f["accrued_partner"]})
    st.plotly_chart(px.line(used, x="year", y=["You", "Partner"], labels={"value": "S$", "variable": "", **YEAR}))
    st.dataframe(pd.DataFrame({"If you sell in": [f"{when(y * 12 - 1)} (after {y} years)"
                                                  for y in summary.cpf_refund_on_sale],
                               "Paid back to CPF": [money(v) for v in summary.cpf_refund_on_sale.values()]}),
                 hide_index=True)

# ---------------- Compare ----------------
with tabs[3]:
    def show(title: str, path: str, values: list, label: str, fmt=str, extra: tuple[str, ...] = ()):
        df = sweep(scenario, path, values, P)
        st.subheader(title)
        table = df[["value", "rating", "loan", "instalment", "min_liquid_months", "total_interest",
                    "net_worth_end", "vs_rent_end", *extra]]
        table = friendly(table.assign(value=table["value"].map(fmt))).rename(columns={"value": label})
        st.dataframe(table, hide_index=True)
        return df

    st.caption(END_NOTE)

    if purchase_month is None:
        st.info("Tick 'Buy' to compare purchase options.")
    else:
        months = [m for m in range(0, 61, 6) if m + 1 < scenario.horizon_months()]
        if months:
            timing = show("When to buy", "decisions.purchase_month", months, "Buy in", fmt=when)
            e = earliest(timing)
            if e is not None:
                st.success(f"Earliest Comfortable time to buy: {when(e)}")
            else:
                st.warning(f"No Comfortable time to buy before {when(months[-1])}.")
        else:
            st.info("The simulation is too short to compare when to buy.")
        if result.plan is None:
            st.info("Set a feasible loan to compare loan amounts.")
        else:
            max_loan = result.plan.max_loan.amount
            show("How much to borrow (the rest comes from cash, CPF and ETFs)", "decisions.loan_amount",
                 [round(max_loan * x) for x in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)], "Loan requested", fmt=money,
                 extra=("upfront_etf", "upfront_cash"))
        own = []
        for label, o, sp in [("You alone", "solo", 100), ("Joint, you pay all", "joint", 100),
                             ("Joint, 50/50", "joint", 50), ("Joint, split by income", "joint", income_split)]:
            s2 = with_field(with_field(scenario, "decisions.owners", o), "decisions.payment_split_pct", sp)
            r2, _, sm = run(s2, P)
            absd_paid = sum(x.amount for x in r2.plan.outflows if x.label == "absd") if r2.plan else None
            own.append({"Who owns": label, "Your share (%)": sp, "Rating": sm.rating,
                        "Max loan": money(sm.max_loan), "ABSD": money(absd_paid),
                        "Grants used": money(sm.upfront["grant"]),
                        "Your cash instalment": money(sm.instalment_cash["you"]),
                        "Partner's cash instalment": money(sm.instalment_cash["partner"]),
                        "Your CPF upfront": money(sm.upfront["cpf_you"]),
                        "Partner's CPF upfront": money(sm.upfront["cpf_partner"])})
        st.subheader("Solo vs joint")
        st.dataframe(pd.DataFrame(own), hide_index=True)
        if any(residency[k] == "citizen" for k in scenario.decisions.owner_keys()):
            show("Bank vs HDB loan", "decisions.loan_type", ["bank", "hdb"], "Loan type",
                 fmt={"bank": "Bank", "hdb": "HDB"}.get, extra=("upfront_cash", "reasons"))
        show("Loan length", "decisions.tenure_years", [15, 20, 25, 30], "Tenure", fmt=lambda v: f"{v} years",
             extra=("reasons",))
        if loan_type == "bank":
            show("Interest rate after the fixed period", "decisions.rate_float",
                 [0.02, 0.025, 0.03, 0.035, 0.04, 0.045], "Rate", fmt=lambda v: f"{v:.1%}")
        else:
            st.info("The HDB loan rate is fixed in the policy file, so there is no rate comparison.")

# ---------------- Risk ----------------
with tabs[4]:
    if purchase_month is not None:
        st.subheader("Stress tests")
        st.caption(END_NOTE)
        st.dataframe(friendly(shock_table(scenario, P)[["shock", "rating", "min_liquid_months", "forced_sales",
                                                        "buffer_breaches", "vs_rent_end"]]), hide_index=True)
    st.subheader("Monte Carlo (ETF returns)")
    st.caption("ETF return is treated as the annualised compound (median) return; read as an average return it is "
               "about σ²/2 optimistic. With 'Buy' unticked this shows the keep-renting baseline.")
    n = st.number_input("Paths", 100, 5000, 2000, 100)

    @st.cache_data(show_spinner="Running paths (about 1 second per 100)...")
    def monte_carlo(scenario_json: str, paths: int):
        return run_monte_carlo(Scenario.model_validate_json(scenario_json), policy(), n=paths)

    key = (scenario.model_dump_json(), int(n))
    if st.button("Run Monte Carlo"):
        st.session_state["mc"] = {"key": key, "result": monte_carlo(*key)}
    saved = st.session_state.get("mc")
    if saved and saved["key"] == key:
        mc = saved["result"]
        st.metric("Chance of a buffer breach or forced sale", f"{mc.breach_probability:.0%}")
        st.metric("Chance of running out of money", f"{mc.insolvent_probability:.0%}")
        bands = {"p10": "Bad case (1 in 10 worse)", "p50": "Typical", "p90": "Good case (1 in 10 better)"}
        pct = mc.percentiles.assign(year=calendar_year(mc.percentiles["month"])).rename(columns=bands)
        st.plotly_chart(px.line(pct, x="year", y=list(bands.values()),
                                labels={"value": "Net worth (S$)", "variable": "", **YEAR}))

# ---------------- Policy ----------------
with tabs[5]:
    st.write(f"Rules last checked: **{P.checked_on}**. Re-check against the sources before relying on results.")
    st.code(Path(DEFAULT_POLICY_PATH).read_text(), language="yaml")
