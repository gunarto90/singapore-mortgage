"""Streamlit UI. No rule logic here: it builds a Scenario, calls the engine, and draws the results."""

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import yaml

from engine.household import DEFAULT_RENOVATION, Decisions, Property, Scenario, load_household
from engine.montecarlo import run_monte_carlo
from engine.policy import DEFAULT_POLICY_PATH, load_policy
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


@st.cache_resource
def policy():
    return load_policy()


def money(x: float) -> str:
    return f"S${x:,.0f}"


# ---------------- Sidebar: inputs ----------------
sb = st.sidebar
override = os.environ.get("HDB_HOUSEHOLD")
source = Path(override) if override else (PRIVATE if PRIVATE.exists() else EXAMPLE)
sb.caption(f"Household: `{source.name if override else source.relative_to(ROOT)}`"
           + ("" if source != EXAMPLE else " (synthetic example)"))
try:
    household = load_household(source)
except (ValueError, yaml.YAMLError, OSError) as e:
    st.error(f"Could not load {source}: {e}")
    st.stop()

sb.header("Buyers")
RESIDENCY = {"citizen": "Singapore citizen", "pr": "Singapore PR", "foreigner": "Foreigner"}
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
        num_rows="dynamic", hide_index=True, key="reno_items",
        column_config={"cost": st.column_config.NumberColumn("cost (S$, today's prices)", min_value=0, step=500)},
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
agent = sb.slider("Agent fee (% of price)", 0.0, 2.0, 0.0, 0.25) / 100

sb.header("Decisions")
buy = sb.checkbox("Buy (untick to see the keep-renting baseline only)", True)
purchase_month = sb.slider("Purchase month (from today)", 0, 60, 0) if buy else None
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
f, b = result.frame, baseline.frame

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
        c[3].metric("Min liquid savings (cash + ETF)", f"{summary.min_liquid_months:.1f} months")
        g = result.plan.grants
        if g.total:
            st.caption(f"Grants: Family {money(g.family)}, EHG {money(g.ehg)}, Proximity {money(g.phg)}; "
                       f"{money(result.plan.grant_used)} used towards the price. Grants are refunded to CPF, "
                       "with accrued interest, if you sell.")
        st.subheader("Upfront paid by")
        st.dataframe(pd.DataFrame({"source": list(summary.upfront), "amount": list(summary.upfront.values())}),
                     hide_index=True)
        st.subheader("Instalment paid in cash (first month)")
        st.write({k: money(v) for k, v in summary.instalment_cash.items()})
    st.subheader("Net worth vs keep renting")
    st.caption("Property value starts at the price paid (including any COV).")
    st.dataframe(pd.DataFrame({"buy": summary.net_worth, "buy minus rent": summary.net_worth_vs_rent,
                               "liquid (cash + ETF)": summary.liquid_net_worth}).map(money))
    chart = pd.DataFrame({"month": f["month"], "buy": f["net_worth"], "rent": b["net_worth"]})
    st.plotly_chart(px.line(chart, x="month", y=["buy", "rent"], labels={"value": "Net worth (S$)"}))

# ---------------- Cash flow ----------------
with tabs[1]:
    flows = pd.DataFrame({"month": f["month"], "rent": f["rent"], "instalment (cash)": f["instalment_cash"],
                          "instalment (CPF)": f["instalment_cpf"], "running costs": f["running"],
                          "living + debt": f["expenses"] + f["debt"]})
    st.plotly_chart(px.area(flows, x="month", y=flows.columns[1:], labels={"value": "S$ per month"}))
    st.plotly_chart(px.line(f, x="month", y=["cash", "etf"], labels={"value": "S$"}))

# ---------------- CPF ----------------
with tabs[2]:
    st.plotly_chart(px.line(f, x="month", y=["oa_you", "oa_partner"], labels={"value": "OA balance (S$)"}))
    used = pd.DataFrame({"month": f["month"],
                         "you: used + accrued": f["cpf_used_you"] + f["accrued_you"],
                         "partner: used + accrued": f["cpf_used_partner"] + f["accrued_partner"]})
    st.plotly_chart(px.line(used, x="month", y=used.columns[1:], labels={"value": "Refund owed on sale (S$)"}))
    st.write({f"Year {y}": money(v) for y, v in summary.cpf_refund_on_sale.items()})

# ---------------- Compare ----------------
with tabs[3]:
    def show(title: str, path: str, values: list, extra: tuple[str, ...] = ()):
        df = sweep(scenario, path, values, P)
        st.subheader(title)
        st.dataframe(df[["value", "rating", "loan", "instalment", "min_liquid_months", "total_interest",
                         "net_worth_end", "vs_rent_end", *extra]], hide_index=True)
        return df

    if purchase_month is None:
        st.info("Tick 'Buy' to compare purchase options.")
    else:
        months = [m for m in range(0, 61, 6) if m + 1 < scenario.horizon_months()]
        if months:
            timing = show("When to buy", "decisions.purchase_month", months)
            e = earliest(timing)
            if e is not None:
                st.success(f"Earliest Comfortable purchase month: {e}")
            else:
                st.warning(f"No Comfortable purchase month within {months[-1]} months.")
        else:
            st.info("The horizon is too short to compare purchase months.")
        if result.plan is None:
            st.info("Set a feasible loan to compare loan amounts.")
        else:
            max_loan = result.plan.max_loan.amount
            show("How much to borrow (rest comes from cash, CPF and ETFs)", "decisions.loan_amount",
                 [round(max_loan * x) for x in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)],
                 extra=("upfront_etf", "upfront_cash"))
        own = []
        for label, o, sp in [("solo", "solo", 100), ("joint 100/0", "joint", 100), ("joint 50/50", "joint", 50),
                             ("joint by income", "joint", income_split)]:
            s2 = with_field(with_field(scenario, "decisions.owners", o), "decisions.payment_split_pct", sp)
            r2, _, sm = run(s2, P)
            absd_paid = sum(o.amount for o in r2.plan.outflows if o.label == "absd") if r2.plan else None
            own.append({"setup": label, "your share %": sp, "rating": sm.rating, "max loan": sm.max_loan,
                        "ABSD": absd_paid, "grants": sm.upfront["grant"],
                        "cash instalment you": sm.instalment_cash["you"],
                        "cash instalment partner": sm.instalment_cash["partner"],
                        "CPF used you": sm.upfront["cpf_you"], "CPF used partner": sm.upfront["cpf_partner"]})
        st.subheader("Solo vs joint")
        st.dataframe(pd.DataFrame(own), hide_index=True)
        if any(residency[k] == "citizen" for k in scenario.decisions.owner_keys()):
            show("Bank vs HDB loan", "decisions.loan_type", ["bank", "hdb"], extra=("upfront_cash", "reasons"))
        show("Tenure", "decisions.tenure_years", [15, 20, 25, 30], extra=("reasons",))
        if loan_type == "bank":
            show("Rate after fixed period", "decisions.rate_float", [0.02, 0.025, 0.03, 0.035, 0.04, 0.045])
        else:
            st.info("The HDB loan rate is fixed in the policy file, so there is no rate comparison.")

# ---------------- Risk ----------------
with tabs[4]:
    if purchase_month is not None:
        st.subheader("Stress tests")
        st.dataframe(shock_table(scenario, P)[["shock", "rating", "min_liquid_months", "forced_sales",
                                               "buffer_breaches", "vs_rent_end"]], hide_index=True)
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
        st.plotly_chart(px.line(mc.percentiles, x="month", y=["p10", "p50", "p90"],
                                labels={"value": "Net worth (S$)"}))

# ---------------- Policy ----------------
with tabs[5]:
    st.write(f"Rules last checked: **{P.checked_on}**. Re-check against the sources before relying on results.")
    st.code(Path(DEFAULT_POLICY_PATH).read_text(), language="yaml")
