"""Streamlit UI. No rule logic here: it builds a Scenario, calls the engine, and draws the results."""

import math
import os
import re
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import yaml

from engine.household import (
    PEOPLE, DEFAULT_RENOVATION, Decisions, Household, Person, Prepayment, Property, Scenario, load_household,
    save_household,
)
from engine.montecarlo import run_monte_carlo
from engine.policy import DEFAULT_POLICY_PATH, load_policy
from engine.questions import (
    affordability_grid, costs, max_price, money_left, money_needed, prepayment_effect, when_to_buy,
    by_source, saving_plan, today_split, without_prepayment,
)
from engine.rating import cpf_breakdown, milestones
from engine.residency import grant_household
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
# A wider sidebar so the itemised renovation table fits; it can still be dragged wider. Only while open, so
# collapsing it frees the space.
st.markdown("<style>[data-testid='stSidebar'][data-collapsed='false'] {min-width: 420px;}</style>",
            unsafe_allow_html=True)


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


def table_height(rows: int) -> int:
    """Pixel height that shows `rows` data rows plus the header, so the table never scrolls."""
    return 35 * (rows + 1) + 3


def dated(text: str) -> str:
    """Engine messages count months from today ("in month 270"); show the date instead."""
    return re.sub(r"\bin month (\d+)", lambda m: f"in {when(int(m.group(1)))}", text)


def calendar_year(months):
    """Month index -> the first day of that calendar month, so chart axes show whole years, not 2027.25."""
    total = TODAY.year * 12 + TODAY.month - 1 + pd.Series(months).to_numpy().astype(int)
    return pd.to_datetime(pd.DataFrame({"year": total // 12, "month": total % 12 + 1, "day": 1})).to_numpy()


def plot(fig, dates: bool = True):
    """Show a chart over the simulation with one tick every 1, 2, 5 or 10 whole years (a dozen ticks at most)."""
    step = next(s for s in (1, 2, 5, 10, 20) if len(f) / 12 / s <= 12)
    if dates:
        fig.update_xaxes(dtick=f"M{12 * step}", tickformat="%Y", hoverformat="%b %Y")
    else:
        fig.update_xaxes(dtick=step, tickformat="d")
    st.plotly_chart(fig)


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

buy = loan_more.checkbox("Buy (untick to see the keep-renting baseline only)", True)
purchase_month = main_box.slider("Buy in how many months?", 0, 60, 0, help="0 = this month") if buy else None
if purchase_month is not None:
    main_box.caption(f"Buying in **{when(purchase_month)}**; keys in {when(purchase_month + 1)}.")

whatif_box.header("What if")
starts = {}
for key, label in (("you", "You"), ("partner", "Partner")):
    starts[key] = whatif_box.number_input(
        f"{label}: starts working in how many months?", 0, 120, household.person(key).income_starts_month, 1,
        key=f"starts_{key}", help="0 = working now. Before then: no pay and no CPF contributions, and a bank or "
                                  "HDB assesses the loan and grants without this income. After that, the salary "
                                  "in your profile applies.")
    if starts[key]:
        whatif_box.caption(f"{label}: first pay in {when(starts[key])}.")
household = household.model_copy(update={
    k: household.person(k).model_copy(update={"income_starts_month": starts[k]}) for k in starts})
etf_return = whatif_box.number_input(
    "ETF return per year (%)", -10.0, 20.0, round(household.etf_return * 100, 2), 0.5, key="whatif_etf_return",
    help="Starts at your profile's value. A higher return makes waiting (and keeping ETFs invested) look better."
) / 100
household = household.model_copy(update={"etf_return": etf_return})
prepay_amount = whatif_box.number_input(
    "Pay off part of the loan early (S$, 0 = no)", 0, 2_000_000, 0, 5_000, key="prepay_amount",
    help="Paid from cash above your emergency buffer, then ETFs; never from CPF. Compared on the 'Your plan' "
         "page with keeping that money invested.")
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
    if purchase_month is not None:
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

top = st.tabs(["Your plan", "Details"])
with top[1]:
    st.caption("Everything behind the answers on the first tab.")
    tabs = st.tabs(["Purchase", "Cash flow", "CPF", "Compare", "Risk", "Policy"])

# ---------------- Your plan: the four questions ----------------
COLOUR = {"Comfortable": "green", "Acceptable": "blue", "Stretched": "orange", "Not feasible": "red"}


def rated(rating: str) -> str:
    return f":{COLOUR[rating]}[{rating}]"


with top[0]:
    if purchase_month is None:
        st.info("Tick 'Buy' under 'More: buyers, loan and CPF' to see your plan.")
    else:
        st.markdown(f"### Buying in {when(purchase_month)}: {rated(summary.rating)}")
        st.caption(f"**Comfortable**: at least {household.rating.comfortable_liquid_months:g} months of spending "
                   "always in cash + ETFs, and cash pays at most "
                   f"{household.rating.comfortable_instalment_share:.0%} of take-home pay towards the instalment.")
        for r in summary.reasons:
            st.error(r)
        if summary.warnings:
            st.caption(f"{len(summary.warnings)} note{'s' if len(summary.warnings) > 1 else ''} at the bottom of "
                       "this page.")

        # When to buy: the two headline answers go at the top; the table stays in question 1
        months = [m for m in range(0, 61, 6) if m + 1 < scenario.horizon_months()]
        worth_month = min(10 * 12 - 1, scenario.horizon_months() - 1)
        timing = when_to_buy(scenario, P, months, worth_month)
        best = timing[timing["rating"] == "Comfortable"]
        if not best.empty:
            st.success(f"Earliest Comfortable time to buy: **{when(best['month'].min())}**")
        else:
            st.warning(f"No Comfortable time to buy before {when(months[-1])} at this price and renovation; "
                       "see question 2.")
        feasible = timing[timing["rating"] != "Not feasible"]
        if len(feasible) > 1:
            top_row = feasible.loc[feasible["net_worth"].idxmax()]
            last_row = feasible.iloc[-1]
            if top_row["month"] == last_row["month"]:
                st.info(f"**Waiting pays off**: buying in {when(top_row['month'])} leaves you the most by "
                        f"{when(worth_month)}.")
            else:
                st.info(f"**Buy now or wait?** Buying in {when(top_row['month'])} leaves you the most by "
                        f"{when(worth_month)}: {money(top_row['net_worth'] - last_row['net_worth'])} more than "
                        f"waiting until {when(last_row['month'])}.")

        # What the flat costs, and what pays for it
        need = money_needed(result, baseline, scenario)
        cost = costs(result, need)
        if cost is not None:
            st.subheader("What the flat costs")
            st.metric(f"Total cost, buying in {when(purchase_month)}", money(cost.total),
                      help="Flat price plus stamp duty, fees, renovation and moving.")
            c = st.columns(2)
            price_note = " (with price growth)" if purchase_month else ""
            rows = {f"Flat price{price_note}": cost.price, **cost.items}
            c[0].dataframe(pd.DataFrame({"Cost": [*rows, "Total"],
                                         "Amount": [money(v) for v in [*rows.values(), cost.total]]}),
                           hide_index=True, height=table_height(len(rows) + 1))
            paid = dict(cost.paid_by)
            ahead = saving_plan(baseline, scenario, need)
            if ahead.months:
                # Buying later: split CPF and cash + ETFs into today's money, what is added before then, and growth
                cpf_pots = {"Your CPF": ahead.cpf_by.get("you"), "Partner's CPF": ahead.cpf_by.get("partner")}
                for name, pot in cpf_pots.items():
                    amount = paid.pop(f"{name} OA")
                    if pot is not None:
                        src = by_source(amount, pot)
                        paid.update({f"{name}: today": src.today, f"{name}: new contributions": src.added,
                                     f"{name}: interest": src.growth})
                liquid = paid.pop("Cash") + paid.pop("ETFs to sell")
                src = by_source(liquid, ahead.liquid)
                now = today_split(src.today, household.cash, household.etf_value, need.buffer)
                paid.update({"Bank cash": now.cash, "ETFs to sell": now.etf, "Emergency buffer": now.buffer,
                             "New savings": src.added, "ETF growth": src.growth})
            paid = {k: v for k, v in paid.items() if v > 0.5}
            c[1].dataframe(pd.DataFrame({"Paid by": [*paid, "Total"],
                                         "Amount": [money(v) for v in [*paid.values(), cost.total]]}),
                           hide_index=True, height=table_height(len(paid) + 1))
            notes = []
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

            # Monthly instalment: who pays it, first month and over the whole loan
            st.subheader("Monthly instalment")
            parts_cpf = cpf_breakdown(result, scenario)
            total_paid = float(result.frame["instalment"].sum())
            st.metric(f"Monthly instalment over {tenure} years", money(summary.instalment),
                      help="Fixed-rate period first; a bank loan's instalment changes when the rate does.")
            pay_rows = {
                "From your CPF OA": (parts_cpf["you"]["instalment_first_month"],
                                     parts_cpf["you"]["instalments_total"]),
                "From your partner's CPF OA": (parts_cpf["partner"]["instalment_first_month"],
                                               parts_cpf["partner"]["instalments_total"]),
                "From cash": (summary.instalment - sum(p["instalment_first_month"] for p in parts_cpf.values()),
                              total_paid - sum(p["instalments_total"] for p in parts_cpf.values())),
            }
            pay_rows = {k: v for k, v in pay_rows.items() if max(v) > 0.5}
            st.dataframe(pd.DataFrame({
                "": [*pay_rows, "Total"],
                "First month": [money(v[0]) for v in pay_rows.values()] + [money(summary.instalment)],
                "Whole loan": [money(v[1]) for v in pay_rows.values()] + [money(total_paid)],
            }), hide_index=True)
            st.caption("CPF pays until the OA runs dry or hits a CPF limit (see Notes); cash pays the rest. "
                       "'Whole loan' = every instalment added up.")

        # 1. When to buy
        st.subheader("1. When should you buy?")
        st.dataframe(pd.DataFrame({
            "Buy in": timing["month"].map(when),
            "Rating": timing["rating"],
            "Cash + ETFs to spare at that date": timing["spare_cash"].map(money),
            "Lowest cash + ETFs after buying": timing["lowest"].map(money),
            f"Net worth in {when(worth_month)}": timing["net_worth"].map(money),
        }), hide_index=True, height=table_height(len(timing)))
        st.caption(f"To spare = cash + ETFs left after buying, buffer kept. Net worth = flat + cash + ETFs + CPF − "
                   f"loan. Waiting: ETFs grow {household.etf_return:.1%} a year, but you pay rent. Buying: no rent, "
                   f"but loan interest; the flat grows {growth:.1%} a year.")

        # 2. Price and renovation
        st.subheader("2. Can you afford a pricier flat, or should you look cheaper?")
        reno_now = scenario.property.renovation_total
        top_price = max_price(scenario, P, renovation=reno_now)
        if top_price is None:
            st.warning(f"No price from S$100,000 is Comfortable in {when(purchase_month)} with "
                       f"{money(reno_now)} of renovation.")
        else:
            gap = top_price - price
            verdict = (f"{money(gap)} more than the price you entered" if gap >= 0
                       else f"look about {money(-gap)} cheaper than the price you entered")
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

        # 3. Money needed by the purchase date
        st.subheader(f"3. How much money do you need by {when(purchase_month)}?")
        if need is not None:
            if need.spare_cash >= 0:
                st.success(f"You can spend up to **{money(need.spare_cash)}** of cash + ETFs before "
                           f"{when(purchase_month)} and still buy, buffer intact.")
            else:
                st.error(f"You are **{money(-need.spare_cash)}** short of cash + ETFs by {when(purchase_month)}.")
            cash_for_cpf_part = need.cpf_payable - need.from_cpf
            have = [need.have_cash, need.have_etf, need.have_cpf]
            used = [need.cash_to_use, need.etf_to_sell, need.from_cpf]
            st.dataframe(pd.DataFrame({
                "": ["Cash", "ETFs", "CPF OA (owners)"],
                f"You will have by {when(purchase_month)}": [money(v) for v in have],
                "Used for the purchase": [money(v) for v in used],
                "Left over": [money(h - u) for h, u in zip(have, used)],
            }), hide_index=True)
            if need.etf_to_sell > 0.5:
                st.caption(f"**Sell about {money(need.etf_to_sell)} of ETFs** (plus fees), after using cash above "
                           f"your {money(need.buffer)} buffer.")
            else:
                st.caption(f"**No ETFs to sell**: cash above your {money(need.buffer)} buffer covers it.")
            parts = [f"{money(need.cash_only)} cash-only (5% downpayment, fees, renovation, moving)"]
            if cash_for_cpf_part > 0.5:
                parts.append(f"{money(cash_for_cpf_part)} CPF cannot cover")
            parts.append(f"{money(need.buffer)} buffer ({household.buffer_months:g} months of spending)")
            grant_note = f" Grants pay {money(need.grants)}." if need.grants else ""
            st.caption("Needed = " + " + ".join(parts) + "." + grant_note)

            st.markdown(f"**How you get there: saving and CPF from now until {when(purchase_month)}**")
            plan_ahead = ahead
            if plan_ahead.months == 0:
                st.caption("Buying now: nothing to save; it all comes from what you have today.")
            else:
                who = {"you": "You", "partner": "Partner"}
                pots = {"Cash + ETFs": (plan_ahead.liquid, plan_ahead.liquid_target)}
                for k, pot in plan_ahead.cpf_by.items():
                    pots[f"CPF OA: {'you' if k == 'you' else 'partner'}"] = (pot, plan_ahead.cpf_target_by[k])

                def per_month(b, target):
                    n = b.needed_per_month(target)
                    return "Not working before then" if math.isinf(n) else money(n)

                st.dataframe(pd.DataFrame({
                    "": list(pots),
                    "Today": [money(b.today) for b, _ in pots.values()],
                    "You add per month": [money(b.added_per_month) for b, _ in pots.values()],
                    f"Added by {when(purchase_month)}": [money(b.added) for b, _ in pots.values()],
                    "Growth and interest": [money(b.growth) for b, _ in pots.values()],
                    f"By {when(purchase_month)}": [money(b.by_then) for b, _ in pots.values()],
                    "The purchase needs": [money(t) for _, t in pots.values()],
                    "Needed per month": [per_month(b, t) for b, t in pots.values()],
                }), hide_index=True)
                lq = plan_ahead.liquid
                need_lq = lq.needed_per_month(plan_ahead.liquid_target)
                lines = [f"Save at least **{money(need_lq)} a month** (on track: {money(lq.added_per_month)})."
                         if need_lq > 0 else
                         f"Cash + ETFs: already enough (on track to save {money(lq.added_per_month)} a month)."]
                short = [who[k] for k, b in plan_ahead.cpf_by.items()
                         if b.needed_per_month(plan_ahead.cpf_target_by[k]) > b.added_per_month + 0.5]
                lines.append(f"CPF short for {' and '.join(short)}: cash pays the rest."
                             if short else "CPF covers each owner's share.")
                for k, pot in plan_ahead.cpf_by.items():
                    start = household.person(k).income_starts_month
                    if start:
                        lines.append(f"{who[k]} starts working in {when(start)}: averaged over {pot.months} "
                                     "months worked.")
                cpf_rules = P.cpf
                st.caption(" ".join(lines) + f" OA gets {cpf_rules.age_bands[0].oa:.0%} of pay up to "
                           f"S${cpf_rules.ow_ceiling_monthly:,.0f} a month (age {cpf_rules.age_bands[0].max_age:g} "
                           "and below; less when older). Savings = take-home pay after rent and spending.")

            if purchase_month:
                hh = household
                rises = {hh.you.salary_growth, hh.partner.salary_growth}
                pay = (f"pay +{hh.you.salary_growth:.1%}/yr" if len(rises) == 1 else
                       f"your pay +{hh.you.salary_growth:.1%}/yr, partner's +{hh.partner.salary_growth:.1%}/yr")
                st.caption(f"**Assumes** until {when(purchase_month)}: you keep renting at {money(hh.rent)} a month "
                           f"(+{hh.rent_growth:.1%}/yr) and spending {money(hh.monthly_expenses)} "
                           f"(+{hh.expense_inflation:.1%}/yr); {pay}; ETFs return {hh.etf_return:.1%}/yr; CPF OA "
                           f"earns {P.cpf.oa_rate:.1%}; no other big spending. Change them in your profile or under "
                           "'What if'.")

        # 4. Money left after buying: without any early repayment, which has its own section below
        plain = run(without_prepayment(scenario), P)[0] if prepayment is not None else result
        left = money_left(plain, need.have_liquid if need is not None else None)
        st.subheader("4. How much is left after buying?")
        if left is not None:
            c = st.columns(3)
            c[0].metric(f"After moving in ({when(left.move_in_month)})", money(left.after_move_in),
                        help="Cash + ETFs.")
            c[0].caption(f"CPF OA: {money(left.after_move_in_cpf)}")
            c[1].metric(f"Lowest point ({when(left.lowest_month)})", money(left.lowest), help="Cash + ETFs.")
            if left.before is not None:
                c[2].metric(f"Back to {money(left.before)}",
                            when(left.recovered_month) if left.recovered_month is not None else f"Not by {END}",
                            help="When cash + ETFs are back to what you had just before buying.")
            st.caption("Cash + ETFs and CPF OA, both of you." +
                       (" Without early repayment (see below)." if prepayment is not None else ""))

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
                        "ETFs sold": effect.from_etf + effect.etf_fees}
                uses = {"Paid off the loan": effect.prepaid, "Early-repayment penalty": effect.penalties,
                        "ETF selling fees": effect.etf_fees}
                c = st.columns(2)
                c[0].dataframe(pd.DataFrame({"Paid from": [*rows, "Total"],
                                             "Amount": [money(v) for v in [*rows.values(), sum(rows.values())]]}),
                               hide_index=True)
                uses = {k: v for k, v in uses.items() if v > 0.5}
                c[1].dataframe(pd.DataFrame({"Used for": [*uses, "Total"],
                                             "Amount": [money(v) for v in [*uses.values(), sum(uses.values())]]}),
                               hide_index=True)
                st.caption("Cash above your buffer goes first, then ETFs; the buffer is never used.")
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
                st.caption(f"Against keeping that money in ETFs at {household.etf_return:.1%} a year. Paying off "
                           "earns the loan rate, guaranteed; ETFs may earn more but can fall.")

        if summary.warnings:
            st.subheader("Notes")
            for w in summary.warnings:
                st.warning(dated(w))

# ---------------- Details: purchase ----------------
with tabs[0]:
    st.markdown(f"### {rated(summary.rating)}")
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
    chart = pd.DataFrame({"year": f.loc[year_end, "year"].dt.year,
                          "Buy": f.loc[year_end, "net_worth"], "Keep renting": b.loc[year_end, "net_worth"]})
    plot(px.line(chart, x="year", y=["Buy", "Keep renting"], markers=True,
                 labels={"value": "Net worth (S$)", "variable": "", **YEAR}), dates=False)

# ---------------- Cash flow ----------------
with tabs[1]:
    flows = pd.DataFrame({"year": f["year"], "Rent": f["rent"], "Instalment (cash)": f["instalment_cash"],
                          "Instalment (CPF)": f["instalment_cpf"], "Running costs": f["running"],
                          "Living costs + other debt": f["expenses"] + f["debt"]})
    st.subheader("Monthly spending")
    plot(px.area(flows, x="year", y=flows.columns[1:],
                 labels={"value": "S$ per month", "variable": "", **YEAR}))
    st.subheader("Savings")
    savings = pd.DataFrame({"year": f["year"], "Cash": f["cash"], "ETFs": f["etf"]})
    plot(px.line(savings, x="year", y=["Cash", "ETFs"], labels={"value": "S$", "variable": "", **YEAR}))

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
        plot(px.area(by_purpose, x="year", y=list(by_purpose.columns[1:]),
                     labels={"value": "S$ (both of you)", "variable": "", **YEAR}))
    st.subheader("CPF Ordinary Account balance")
    oa = pd.DataFrame({"year": f["year"], "You": f["oa_you"], "Partner": f["oa_partner"]})
    plot(px.line(oa, x="year", y=["You", "Partner"], labels={"value": "S$", "variable": "", **YEAR}))
    st.subheader("CPF to pay back into your accounts if you sell")
    st.caption("CPF used for the flat (including grants) plus the interest it would have earned.")
    used = pd.DataFrame({"year": f["year"], "You": f["cpf_used_you"] + f["accrued_you"],
                         "Partner": f["cpf_used_partner"] + f["accrued_partner"]})
    plot(px.line(used, x="year", y=["You", "Partner"], labels={"value": "S$", "variable": "", **YEAR}))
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
        plot(px.line(pct, x="year", y=list(bands.values()),
                     labels={"value": "Net worth (S$)", "variable": "", **YEAR}))

# ---------------- Policy ----------------
with tabs[5]:
    st.write(f"Rules last checked: **{P.checked_on}**. Re-check against the sources before relying on results.")
    st.code(Path(DEFAULT_POLICY_PATH).read_text(), language="yaml")
