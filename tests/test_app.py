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


def test_app_renders_baseline_only():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.checkbox[0].uncheck().run()
    assert not at.exception


def _fresh() -> AppTest:
    return AppTest.from_file(APP, default_timeout=120).run()


def _by_label(widgets, label):
    return next(w for w in widgets if w.label == label)


def _run_mc(at: AppTest) -> AppTest:
    _by_label(at.number_input, "Paths").set_value(100)
    _by_label(at.button, "Run Monte Carlo").click()
    return at.run()


def test_solo_vs_joint_by_income_differs_from_50_50():
    at = _fresh()
    assert not at.exception
    own = next(d.value for d in at.dataframe if "Who owns" in d.value.columns).set_index("Who owns")
    assert len(own) == 4
    # incomes 9,000 vs 7,000 -> 56/44; the sidebar is on the default 50/50 preset
    assert own.loc["Joint, 50/50", "Your share (%)"] == 50
    assert own.loc["Joint, split by income", "Your share (%)"] == 56


def test_monte_carlo_result_survives_rerun():
    at = _run_mc(_fresh())
    assert not at.exception
    assert any(m.label == "Chance of a buffer breach or forced sale" for m in at.metric)
    at.run()
    assert not at.exception
    assert any(m.label == "Chance of a buffer breach or forced sale" for m in at.metric)


def test_monte_carlo_hidden_when_inputs_change():
    at = _run_mc(_fresh())
    _by_label(at.number_input, "Paths").set_value(200)
    at.run()
    assert not at.exception
    assert not any(m.label == "Chance of a buffer breach or forced sale" for m in at.metric)


def test_monte_carlo_runs_with_buy_unticked():
    at = _fresh()
    at.sidebar.checkbox[0].uncheck().run()
    assert not at.exception
    at = _run_mc(at)
    assert not at.exception
    assert any(m.label == "Chance of a buffer breach or forced sale" for m in at.metric)


def test_itemised_renovation_mode_shows_items_and_total():
    at = _fresh()
    upfront_total = _by_label(at.metric, "Upfront total").value
    _by_label(at.sidebar.radio, "Renovation cost").set_value("Itemised").run()
    assert not at.exception
    assert any("Renovation total:** S$50,000" in m.value for m in at.sidebar.markdown)
    assert _by_label(at.metric, "Upfront total").value == upfront_total  # default items add up to S$50,000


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
    assert any(s.value == "Bank vs HDB loan" for s in at.subheader)


def test_net_worth_rows_are_labelled_in_years_from_today():
    at = _fresh()
    worth = next(d.value for d in at.dataframe if "Better off than renting by" in d.value.columns)
    # rows are calendar months with a plain note; no unexplained "end" row
    notes = [row.split(" (", 1)[1] for row in worth.index]
    assert notes == ["in 5 years)", "in 10 years)", "in 20 years)", "you turn 55)", "you turn 65)"]
    assert all(row[:3].isalpha() and row[4:8].isdigit() for row in worth.index)   # e.g. "Nov 2031 (...)"
    timing = next(d.value for d in at.dataframe if "Buy in" in d.value.columns and "Loan" in d.value.columns)
    assert any(c.startswith("Net worth in ") for c in timing.columns)
    assert not any("_" in c for c in timing.columns)   # no raw field names


def test_cpf_split_between_upfront_and_monthly_instalments():
    at = _fresh()
    assert not at.exception
    first = next(d.value for d in at.dataframe if list(d.value.get("", [])) == ["From CPF", "From cash"])
    assert first["You"].iloc[0].startswith("S$")
    pays = next(d.value for d in at.dataframe
                if "" in d.value.columns and any("Upfront" in str(r) for r in d.value[""])).set_index("")
    assert pays.loc["Upfront: downpayment, stamp duty, legal fees", "You"] != "S$0"   # example: CPF pays upfront
    assert pays.loc["Monthly instalment, first month", "You"] != "S$0"
    assert any(s.value == "CPF used so far, by purpose" for s in at.subheader)


def test_bank_rate_survives_switching_to_hdb_loan_and_back():
    at = _fresh()
    _by_label(at.sidebar.slider, "Bank: rate after fixed period (%)").set_value(4.5).run()
    _by_label(at.sidebar.radio, "Loan").set_value("hdb").run()
    _by_label(at.sidebar.radio, "Loan").set_value("bank").run()
    assert not at.exception
    assert _by_label(at.sidebar.slider, "Bank: rate after fixed period (%)").value == 4.5


def test_hdb_comparison_hidden_when_no_owner_is_a_citizen():
    at = _fresh()
    _by_label(at.sidebar.selectbox, "You: residency").set_value("pr")
    _by_label(at.sidebar.radio, "Owners").set_value("solo").run()   # PR owns alone, citizen spouse occupies
    assert not at.exception
    assert not any(s.value == "Bank vs HDB loan" for s in at.subheader)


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


def test_compare_tab_survives_short_horizon(tmp_path, monkeypatch):
    short = tmp_path / "household.yaml"
    short.write_text(EXAMPLE.read_text().replace("age: 32", "age: 64").replace("age: 31", "age: 64"))
    monkeypatch.setenv("HDB_HOUSEHOLD", str(short))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception


def test_plan_page_answers_the_four_questions():
    at = _fresh()
    assert not at.exception
    assert [t.label for t in at.tabs][:2] == ["Your plan", "Details"]
    heads = [s.value for s in at.subheader]
    assert heads[:6] == ["What the flat costs",
                         "Monthly instalment",
                         "1. When should you buy?",
                         "2. Can you afford a pricier flat, or should you look cheaper?",
                         f"3. How much money do you need by {heads[4].split('by ', 1)[1]}",
                         "4. How much is left after buying?"]
    pays = next(d.value for d in at.dataframe if "Whole loan" in d.value.columns).set_index("")
    assert list(pays.index) == ["From your CPF OA", "From your partner's CPF OA", "From cash", "Total"]
    assert pays.loc["From your CPF OA", "First month"] == pays.loc["From your partner's CPF OA", "First month"]
    have = next(d.value for d in at.dataframe if "Used for the purchase" in d.value.columns).set_index("")
    assert list(have.index) == ["Cash", "ETFs", "CPF OA (owners)"]
    assert any("Sell about S$10,200 of ETFs" in c.value for c in at.caption)   # incl. the 1% agent fee default
    assert any("Buy now or wait?" in i.value for i in at.info)
    cost = next(d.value for d in at.dataframe if "Cost" in d.value.columns).set_index("Cost")
    assert cost.loc["Flat price", "Amount"] == "S$600,000"
    assert cost.loc["Buyer's stamp duty", "Amount"] == "S$12,600"
    paid = next(d.value for d in at.dataframe if "Paid by" in d.value.columns).set_index("Paid by")
    assert paid.loc["Total", "Amount"] == cost.loc["Total", "Amount"]
    assert paid.loc["Loan", "Amount"] == "S$450,000"
    when_table = next(d.value for d in at.dataframe if "Cash + ETFs to spare at that date" in d.value.columns)
    assert len(when_table) == 11                                      # every 6 months up to 5 years
    grid = next(d.value for d in at.dataframe if d.value.index.name == "Renovation ↓ / Price →")
    assert "S$50,000" in grid.index and "S$600,000" in grid.columns
    assert any(m.label.startswith("After moving in") for m in at.metric)
    assert any("the most you can pay and stay Comfortable" in s.value for s in at.success)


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


def test_plan_page_without_a_purchase_asks_to_tick_buy():
    at = _fresh()
    _by_label(at.sidebar.checkbox, "Buy (untick to see the keep-renting baseline only)").uncheck().run()
    assert not at.exception
    assert any("Tick 'Buy'" in i.value for i in at.info)


def test_partner_starting_work_after_the_purchase_warns():
    at = _fresh()
    assert not any("starts working" in w.value for w in at.warning)
    at.number_input(key="starts_partner").set_value(12).run()
    assert not at.exception
    assert any("Your partner starts working 12 months after the purchase" in w.value for w in at.warning)
    assert any(c.value.startswith("Partner: first pay in ") for c in at.sidebar.caption)


def _money_left(at: AppTest) -> list[str]:
    return [m.value for m in at.metric if m.label.startswith(("After moving in", "Lowest point", "Back to "))]


def test_money_left_after_buying_ignores_the_early_repayment():
    at = _fresh()
    before = _money_left(at)
    at.number_input(key="prepay_amount").set_value(50_000).run()
    at.number_input(key="prepay_years").set_value(1).run()   # inside the 5 years shown
    assert not at.exception
    assert _money_left(at) == before and len(before) == 3
    assert any("Without early repayment" in c.value for c in at.caption)


def test_early_repayment_what_if_compares_with_keeping_the_money():
    at = _fresh()
    assert not any(h.value == "What if you pay off early?" for h in at.subheader)
    at.number_input(key="prepay_amount").set_value(50_000).run()
    assert not at.exception
    assert any(h.value == "What if you pay off early?" for h in at.subheader)
    assert any(m.label == "Interest saved" for m in at.metric)
    sources = next(d.value for d in at.dataframe if "Paid from" in d.value.columns)
    assert list(sources["Paid from"]) == ["Cash (that month's savings)", "ETFs sold", "Total"]
    assert any("keeping the money invested" in i.value or "paying off early" in i.value for i in at.info)
    assert any(c.value.startswith("First early repayment in ") for c in at.sidebar.caption)


def test_notes_are_at_the_bottom_with_dates_not_month_numbers():
    at = _fresh()
    assert any(h.value == "Notes" for h in at.subheader)
    assert any("at the bottom of this page" in c.value for c in at.caption)
    limit = [w.value for w in at.warning if "Valuation Limit" in w.value]
    assert limit and not any(re.search(r"\bin month \d", v) for v in limit)
    assert re.search(r"reached in [A-Z][a-z]{2} \d{4}", limit[0])


def test_question_3_states_its_assumptions_and_question_4_when_savings_recover():
    at = _fresh()
    assert any(m.label.startswith("Back to S$") for m in at.metric)
    assert not any("years later" in m.label for m in at.metric)
    assert not any(c.value.startswith("**Assumes**") for c in at.caption)   # buying now: nothing to assume
    _by_label(at.sidebar.slider, "Buy in how many months?").set_value(12).run()
    assert not at.exception
    assert any(c.value.startswith("**Assumes** until ") and "keep renting at" in c.value for c in at.caption)


def test_paid_by_shows_bank_cash_and_etfs_to_sell_when_todays_money_is_needed():
    at = _fresh()
    _by_label(at.sidebar.slider, "Buy in how many months?").set_value(6).run()
    _by_label(at.sidebar.number_input, "Price today (S$)").set_value(900_000).run()
    assert not at.exception
    paid = next(d.value for d in at.dataframe if "Paid by" in d.value.columns).set_index("Paid by")["Amount"]
    assert {"Bank cash", "ETFs to sell", "New savings"} <= set(paid.index)
    assert "Cash" not in paid.index


def test_plan_page_shows_monthly_saving_and_cpf_until_the_purchase():
    at = _fresh()
    assert any("Buying now: nothing to save" in c.value for c in at.caption)
    _by_label(at.sidebar.slider, "Buy in how many months?").set_value(12).run()
    assert not at.exception
    table = next(d.value for d in at.dataframe if "You add per month" in d.value.columns)
    assert list(table[""]) == ["Cash + ETFs", "CPF OA: you", "CPF OA: partner"]
    assert {"Today", "Growth and interest", "The purchase needs", "Needed per month"} <= set(table.columns)
    assert any("CPF covers each owner's share" in c.value for c in at.caption)
    paid = next(d.value for d in at.dataframe if "Paid by" in d.value.columns).set_index("Paid by")["Amount"]
    # the example's new savings cover all the cash part: no bank cash or ETFs from today
    assert {"Your CPF: today", "Your CPF: new contributions", "Your CPF: interest", "New savings"} <= set(paid.index)
    assert "ETFs to sell" not in paid.index and "Your CPF OA" not in paid.index
    assert any("from now until" in c.value for c in at.caption)
    amounts = [float(v.replace("S$", "").replace(",", "")) for v in paid]
    assert sum(amounts[:-1]) == pytest.approx(amounts[-1], abs=len(amounts))   # rows add up to the total
    at.number_input(key="starts_partner").set_value(8).run()
    assert not at.exception
    assert any("Partner starts working in" in c.value and "averaged over 4 months worked" in c.value for c in at.caption)


def test_valuation_follows_a_new_price():
    at = _fresh()
    _by_label(at.number_input, "Price today (S$)").set_value(700_000)
    at.run()
    assert not at.exception
    assert _by_label(at.number_input, "Valuation today (S$)").value == 700_000
