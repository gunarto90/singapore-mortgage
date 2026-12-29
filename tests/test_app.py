import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from engine.household import load_household

APP = str(Path(__file__).resolve().parent.parent / "app.py")
EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "household.example.yaml"


@pytest.fixture(autouse=True)
def example_profile(tmp_path, monkeypatch):
    """Every app test runs on a copy of the synthetic example, never on a profile saved in private_data/."""
    profile = tmp_path / "example_profile.yaml"
    profile.write_text(EXAMPLE.read_text())
    monkeypatch.setenv("HDB_HOUSEHOLD", str(profile))


def test_app_renders_with_example_household():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Resale HDB purchase simulator"


def _fresh() -> AppTest:
    return AppTest.from_file(APP, default_timeout=120).run()


def _by_label(widgets, label):
    return next(w for w in widgets if w.label == label)


def test_itemised_renovation_mode_shows_items_and_total():
    at = _fresh()
    total = next(m.value for m in at.metric if m.label.startswith("Upfront"))
    _by_label(at.sidebar.radio, "Renovation cost").set_value("Itemised").run()
    assert not at.exception
    assert any("Renovation total:** S$50,000" in m.value for m in at.sidebar.markdown)
    # the default items add up to S$50,000, the same as the default total
    assert next(m.value for m in at.metric if m.label.startswith("Upfront")) == total


def _low_income_household(tmp_path, monkeypatch):
    low = tmp_path / "household.yaml"
    text = (EXAMPLE.read_text().replace("gross_monthly_income: 9000", "gross_monthly_income: 4000")
            .replace("gross_monthly_income: 7000", "gross_monthly_income: 2000"))
    low.write_text(text)
    monkeypatch.setenv("HDB_HOUSEHOLD", str(low))


def test_citizen_couple_with_hdb_loan_shows_grants(tmp_path, monkeypatch):
    _low_income_household(tmp_path, monkeypatch)
    at = _fresh()
    _by_label(at.sidebar.selectbox, "You: residency").set_value("citizen")
    _by_label(at.sidebar.selectbox, "Partner: residency").set_value("citizen")
    _by_label(at.sidebar.radio, "Loan").set_value("hdb").run()
    assert not at.exception
    assert not at.error
    assert any("Grants: Family S$80,000" in c.value for c in at.caption)


def test_bank_rate_survives_switching_to_hdb_loan_and_back():
    at = _fresh()
    _by_label(at.sidebar.slider, "Bank: rate after fixed period (%)").set_value(4.5).run()
    _by_label(at.sidebar.radio, "Loan").set_value("hdb").run()
    _by_label(at.sidebar.radio, "Loan").set_value("bank").run()
    assert not at.exception
    assert _by_label(at.sidebar.slider, "Bank: rate after fixed period (%)").value == 4.5


def test_foreign_partner_as_joint_owner_is_not_feasible():
    at = _fresh()
    _by_label(at.sidebar.selectbox, "Partner: residency").set_value("foreigner").run()
    assert not at.exception
    assert any("foreigner cannot own" in e.value for e in at.error)


def test_first_run_offers_profile_setup_and_save_is_used_next_time(tmp_path, monkeypatch):
    profile = tmp_path / "private_data" / "household.yaml"   # nothing saved yet
    monkeypatch.setenv("HDB_HOUSEHOLD", str(profile))
    at = _fresh()
    assert any("made-up example numbers" in i.value for i in at.info)
    _by_label(at.button, "Set up your profile").click().run()
    assert at.title[0].value == "Your profile"
    at.number_input(key="pf_you_age").set_value(40)
    at.number_input(key="pf_cash").set_value(55_555)
    at.selectbox(key="pf_partner_residency").set_value("pr")
    _by_label(at.button, "Save profile").click().run()
    assert not at.exception
    saved = load_household(profile)
    assert (saved.you.age, saved.cash, saved.partner.residency) == (40, 55_555, "pr")
    assert saved.partner.gross_monthly_income == 7000            # untouched fields keep the example values
    assert at.title[0].value == "Resale HDB purchase simulator"  # back to the simulator
    assert _by_label(at.sidebar.selectbox, "Partner: residency").value == "pr"
    # a new session (restart) loads the saved profile, with no first-run banner
    again = _fresh()
    assert not any("made-up example numbers" in i.value for i in again.info)
    assert any("saved profile" in c.value for c in again.sidebar.caption)


def test_profile_cancel_returns_without_saving(tmp_path, monkeypatch):
    profile = tmp_path / "household.yaml"
    monkeypatch.setenv("HDB_HOUSEHOLD", str(profile))
    at = _fresh()
    _by_label(at.sidebar.button, "Set up your profile").click().run()
    _by_label(at.button, "Cancel").click().run()
    assert not at.exception
    assert not profile.exists()
    assert at.title[0].value == "Resale HDB purchase simulator"


def test_bad_household_yaml_shows_error_not_traceback(tmp_path, monkeypatch):
    bad = tmp_path / "household.yaml"
    bad.write_text(EXAMPLE.read_text().replace("age: 32", "agee: 32"))
    monkeypatch.setenv("HDB_HOUSEHOLD", str(bad))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "Could not load" in at.error[0].value


def test_plan_page_survives_short_horizon(tmp_path, monkeypatch):
    short = tmp_path / "household.yaml"
    short.write_text(EXAMPLE.read_text().replace("age: 32", "age: 64").replace("age: 31", "age: 64"))
    monkeypatch.setenv("HDB_HOUSEHOLD", str(short))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception


def test_plan_page_answers_the_four_questions():
    at = _fresh()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Cost", "When to buy", "Price", "Money needed", "After buying", "Policy"]
    assert "checked_on" in at.code[0].value
    heads = [s.value for s in at.subheader]
    assert heads[:7] == ["What you pay upfront",
                         "Monthly instalment",
                         "Total cost of owning the flat",
                         "When should you buy?",
                         "Can you afford a pricier flat, or should you look cheaper?",
                         f"How much money do you need by {heads[5].split('by ', 1)[1]}",
                         "How much is left after buying?"]
    pays = next(d.value for d in at.dataframe if "Paid from" in d.value.columns).set_index("Paid from")
    assert list(pays.index) == ["Your CPF OA", "Partner's CPF OA", "Cash", "Total"]
    assert pays.loc["Your CPF OA", "First month"] == pays.loc["Partner's CPF OA", "First month"]
    goes = next(d.value for d in at.dataframe if "Goes to" in d.value.columns).set_index("Goes to")
    assert list(goes.index) == ["Loan interest", "Paying back the loan", "Total"]
    assert goes.loc["Paying back the loan", "Whole loan"] == "S$450,000"
    assert list(goes.loc["Total"]) == list(pays.loc["Total"])
    have = next(d.value for d in at.dataframe if "Used for the purchase" in d.value.columns).set_index("")
    assert list(have.index) == ["Cash", "Investments", "CPF OA (owners)"]
    assert any("Sell about S$10,200 of investments" in c.value for c in at.caption)   # incl. the 1% agent fee default
    assert any("in cash as your buffer" in c.value for c in at.caption)
    assert any("Buy now or wait?" in i.value for i in at.info)
    cost, owning = [d.value.set_index("Cost") for d in at.dataframe if "Cost" in d.value.columns]
    assert cost.loc["Downpayment", "Amount"] == "S$150,000"
    assert owning.loc["Upfront (above)", "Amount"] == cost.loc["Total", "Amount"]
    assert owning.loc["Loan interest", "Amount"] == goes.loc["Loan interest", "Whole loan"]
    assert cost.loc["Buyer's stamp duty", "Amount"] == "S$12,600"
    paid = next(d.value for d in at.dataframe if "Paid by" in d.value.columns).set_index("Paid by")
    assert paid.loc["Total", "Amount"] == cost.loc["Total", "Amount"]
    assert "Loan" not in paid.index
    when_table = next(d.value for d in at.dataframe if "Spare after buying" in d.value.columns)
    assert len(when_table) == 21                                      # every 3 months up to 5 years
    versus = when_table["Compared with buying now"]
    assert versus.iloc[0] == "—" and all(v[0] in "+−" for v in versus.iloc[1:])
    assert not any(c.startswith("Net worth") for c in when_table.columns)
    grid = next(d.value for d in at.dataframe if d.value.index.name == "Renovation ↓ / Price →")
    assert "S$50,000" in grid.index and "S$600,000" in grid.columns
    left = _money_left(at)
    assert list(left.index) == ["Just before buying", "Lowest point", "After moving in", "Back to pre-purchase"]
    assert list(left.loc["Just before buying"])[1:] == ["S$120,000", "S$200,000", "S$320,000", "S$160,000"]

    def total(stage):
        return int(left.loc[stage, "Cash + investments"].replace("S$", "").replace(",", ""))
    assert total("Lowest point") <= total("After moving in") < total("Just before buying")
    assert total("Back to pre-purchase") >= total("Just before buying")
    assert any("the most you can pay and stay Comfortable" in s.value for s in at.success)


def test_cost_tab_says_when_the_loan_outlasts_the_simulation(tmp_path, monkeypatch):
    older = tmp_path / "household.yaml"
    older.write_text(EXAMPLE.read_text().replace("age: 32", "age: 50").replace("age: 31", "age: 50"))
    monkeypatch.setenv("HDB_HOUSEHOLD", str(older))
    at = _fresh()
    assert not at.exception
    assert any("of the loan still to pay" in c.value for c in at.caption)
    goes = next(d.value for d in at.dataframe if "Goes to" in d.value.columns)
    assert goes.columns[2].startswith("Until ")


def test_grant_and_hdb_loan_inputs_only_show_with_a_citizen_owner():
    at = _fresh()
    labels = {w.label for w in at.sidebar.radio}
    assert {"Flat size", "Loan", "Near parents or children? (Proximity Housing Grant)"} <= labels
    _by_label(at.sidebar.selectbox, "You: residency").set_value("pr")
    _by_label(at.sidebar.selectbox, "Partner: residency").set_value("pr").run()
    assert not at.exception
    labels = {w.label for w in at.sidebar.radio}
    assert not labels & {"Flat size", "Loan", "Near parents or children? (Proximity Housing Grant)"}
    assert any("an HDB loan needs a citizen owner" in c.value for c in at.sidebar.caption)


def test_partner_starting_work_after_the_purchase_warns():
    at = _fresh()
    assert not any("starts working" in w.value for w in at.warning)
    at.number_input(key="starts_partner").set_value(12).run()
    assert not at.exception
    assert any("Your partner starts working 12 months after the purchase" in w.value for w in at.warning)
    assert any(c.value.startswith("Partner: first pay in ") for c in at.sidebar.caption)


def _money_left(at: AppTest):
    return next(d.value for d in at.dataframe if "CPF OA" in d.value.columns).set_index("")


def test_money_left_after_buying_ignores_the_early_repayment():
    at = _fresh()
    before = _money_left(at)
    at.number_input(key="prepay_amount").set_value(50_000).run()
    at.number_input(key="prepay_years").set_value(1).run()   # inside the 5 years shown
    assert not at.exception
    assert _money_left(at).equals(before)
    assert any("Without early repayment" in c.value for c in at.caption)


def test_early_repayment_what_if_compares_with_keeping_the_money():
    at = _fresh()
    assert not any(h.value == "What if you pay off early?" for h in at.subheader)
    at.number_input(key="prepay_amount").set_value(50_000).run()
    assert not at.exception
    assert any(h.value == "What if you pay off early?" for h in at.subheader)
    assert any(m.label == "Interest saved" for m in at.metric)
    sources = next(d.value for d in at.dataframe if list(d.value.columns) == ["Paid from", "Amount"])
    assert list(sources["Paid from"]) == ["Cash (that month's savings)", "Investments sold", "Total"]
    assert any("keeping the money invested" in i.value or "paying off early" in i.value for i in at.info)
    assert any(c.value.startswith("First early repayment in ") for c in at.sidebar.caption)


def test_notes_are_folded_away_with_dates_not_month_numbers():
    at = _fresh()
    notes = next(e for e in at.expander if e.label.startswith("Notes ("))
    assert len(notes.warning) == int(notes.label[7:-1])
    assert not any("at the bottom of this page" in c.value for c in at.caption)
    limit = [w.value for w in at.warning if "usual limit for this flat" in w.value]
    assert limit and not any(re.search(r"\bin month \d", v) for v in limit)
    assert re.search(r"\) in [A-Z][a-z]{2} \d{4}", limit[0])


def test_question_3_states_its_assumptions_and_question_4_when_savings_recover():
    at = _fresh()
    assert not any("Without early repayment" in c.value for c in at.caption)
    assert _money_left(at).loc["Back to pre-purchase", "When"] != "—"
    assert not any("years later" in m.label for m in at.metric)
    assert not any(c.value.startswith("Assumes:") for c in at.caption)   # buying now: nothing to assume
    _by_label(at.sidebar.slider, "Buy in how many months?").set_value(12).run()
    assert not at.exception
    assert "Assumes: rent S$3,000, spending S$3,200, pay +3%/yr, investments +6.5%/yr." in [c.value for c in at.caption]


def test_paid_by_shows_bank_cash_and_etfs_to_sell_when_todays_money_is_needed():
    at = _fresh()
    _by_label(at.sidebar.slider, "Buy in how many months?").set_value(6).run()
    _by_label(at.sidebar.number_input, "Price today (S$)").set_value(900_000).run()
    assert not at.exception
    paid = next(d.value for d in at.dataframe if "Paid by" in d.value.columns).set_index("Paid by")["Amount"]
    assert {"Bank cash", "Investments to sell", "New savings"} <= set(paid.index)
    assert "Cash" not in paid.index


def test_plan_page_shows_monthly_saving_and_cpf_until_the_purchase():
    at = _fresh()
    assert any("Buying now: nothing to save" in c.value for c in at.caption)
    _by_label(at.sidebar.slider, "Buy in how many months?").set_value(12).run()
    assert not at.exception
    table = next(d.value for d in at.dataframe if "You add per month" in d.value.columns)
    assert list(table[""]) == ["Cash", "Investments", "CPF OA: you", "CPF OA: partner"]
    assert {"Today", "Growth and interest", "The purchase needs"} <= set(table.columns)
    assert "Needed per month" not in table.columns
    lines = [m.value for m in at.markdown]                                      # cash and CPF on their own lines
    assert "**CPF:** :green[covers each owner's share]" in lines
    assert any(v.startswith("**Cash + investments:** target S$") and ":green[**surplus S$" in v for v in lines)
    paid = next(d.value for d in at.dataframe if "Paid by" in d.value.columns).set_index("Paid by")["Amount"]
    # the example's new savings cover all the cash part: no bank cash or investments from today
    assert {"Your CPF: today", "Your CPF: new contributions", "Your CPF: interest", "New savings"} <= set(paid.index)
    assert "Investments to sell" not in paid.index and "Your CPF OA" not in paid.index
    assert any("from now until" in c.value for c in at.caption)
    amounts = [float(v.replace("S$", "").replace(",", "")) for v in paid]
    assert sum(amounts[:-1]) == pytest.approx(amounts[-1], abs=len(amounts))   # rows add up to the total
    at.number_input(key="starts_partner").set_value(8).run()
    assert not at.exception
    assert any(c.value.startswith("Assumes: ") and ", partner working from " in c.value for c in at.caption)
    table = next(d.value for d in at.dataframe if "You add per month" in d.value.columns).set_index("")
    assert " from " in table.loc["CPF OA: partner", "You add per month"]
    at.number_input(key="starts_partner").set_value(20).run()
    table = next(d.value for d in at.dataframe if "You add per month" in d.value.columns).set_index("")
    assert table.loc["CPF OA: partner", "You add per month"].startswith("None before ")


def test_partner_cpf_today_is_the_balance_in_the_profile(tmp_path, monkeypatch):
    low = tmp_path / "household.yaml"
    low.write_text(EXAMPLE.read_text().replace("cpf_oa: 70000", "cpf_oa: 1000"))
    monkeypatch.setenv("HDB_HOUSEHOLD", str(low))

    def paid(at):
        assert not at.exception
        return next(d.value for d in at.dataframe if "Paid by" in d.value.columns).set_index("Paid by")["Amount"]
    at = _fresh()
    assert paid(at)["Partner's CPF OA"] == "S$1,000"
    assert "Partner's CPF: this month's contribution" in paid(at).index
    _by_label(at.sidebar.slider, "Buy in how many months?").set_value(12).run()
    assert paid(at)["Partner's CPF: today"] == "S$1,000"


def test_rent_increase_makes_waiting_look_worse():
    def table(at, column):
        assert not at.exception
        return next(d.value for d in at.dataframe if column in d.value.columns)

    def amount(text):
        return float(re.sub(r"[^0-9]", "", text)) * (-1 if text[0] in "−-" else 1)
    at = _fresh()
    _by_label(at.sidebar.slider, "Buy in how many months?").set_value(24).run()
    before = table(at, "Compared with buying now")["Compared with buying now"].iloc[-1]
    assert any("Assumes: rent S$3,000, " in c.value for c in at.caption)
    at.number_input(key="whatif_rent_growth").set_value(5.0).run()
    after = table(at, "Compared with buying now")["Compared with buying now"].iloc[-1]
    assert amount(after) < amount(before)
    assert any("Assumes: rent S$3,000 (+5%/yr), " in c.value for c in at.caption)


def test_valuation_follows_a_new_price():
    at = _fresh()
    _by_label(at.number_input, "Price today (S$)").set_value(700_000)
    at.run()
    assert not at.exception
    assert _by_label(at.number_input, "Valuation today (S$)").value == 700_000


def test_when_to_buy_compares_with_the_first_feasible_date(tmp_path, monkeypatch):
    # too little money to buy today, enough later: the comparison starts at the first date that works
    poor = tmp_path / "household.yaml"
    poor.write_text(EXAMPLE.read_text().replace("cash: 120000", "cash: 30000")
                    .replace("etf_value: 200000", "etf_value: 0"))
    monkeypatch.setenv("HDB_HOUSEHOLD", str(poor))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    table = next(d.value for d in at.dataframe if "Spare after buying" in d.value.columns)
    versus = table[next(c for c in table.columns if c.startswith("Compared with buying in "))]
    blocked = table["Rating"] == "Not feasible"
    assert blocked.iloc[0] and not blocked.all()
    assert (versus[blocked] == "—").all()
    first = table.index[~blocked][0]
    assert versus[first] == "—" and versus.name == f"Compared with buying in {table.loc[first, 'Buy in']}"


@pytest.mark.parametrize("cash, etf, runs_out", [(90_000, 20_000, False), (10_000, 5_000, True)])
def test_short_of_the_buffer_is_not_the_same_as_unable_to_pay(tmp_path, monkeypatch, cash, etf, runs_out):
    poor = tmp_path / "household.yaml"
    poor.write_text(EXAMPLE.read_text().replace("cash: 120000", f"cash: {cash}")
                    .replace("etf_value: 200000", f"etf_value: {etf}"))
    monkeypatch.setenv("HDB_HOUSEHOLD", str(poor))
    at = _fresh()
    assert not at.exception
    assert any("short of keeping your full buffer" in w.value for w in at.warning) != runs_out
    assert any("You can't pay for this" in e.value for e in at.error) == runs_out
    line = next(c.value for c in at.caption if "of investments" in c.value)
    assert line.startswith(f"**Sell all S${etf:,} of investments.** That leaves about S$")
    assert ("about S$0 of" in line) == runs_out


def test_every_tab_says_something_when_the_purchase_is_not_possible():
    at = _fresh()
    _by_label(at.sidebar.selectbox, "Partner: residency").set_value("foreigner").run()   # a foreigner cannot own
    assert not at.exception
    for tab in at.tabs:
        assert tab.info or tab.dataframe or tab.code, tab.label


def test_main_answer_stays_above_the_tabs():
    at = _fresh()
    inside = [e.value for tab in at.tabs for e in [*tab.success, *tab.info]]
    headline = [e.value for e in [*at.success, *at.info]
                if "Earliest Comfortable" in e.value or "Buy now or wait?" in e.value]
    assert len(headline) == 2 and not set(headline) & set(inside)


def test_saving_below_the_target_is_a_red_deficit():
    at = _fresh()
    _by_label(at.sidebar.number_input, "Price today (S$)").set_value(1_800_000)
    _by_label(at.sidebar.slider, "Buy in how many months?").set_value(12).run()
    assert not at.exception
    line = next(m.value for m in at.markdown if m.value.startswith("**Cash + investments:** target S$"))
    assert ":red[**deficit S$" in line
    assert "**CPF:** :orange[falls short; cash pays the rest]" in [m.value for m in at.markdown]
