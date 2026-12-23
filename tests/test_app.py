from pathlib import Path

from streamlit.testing.v1 import AppTest

from engine.household import load_household

APP = str(Path(__file__).resolve().parent.parent / "app.py")
EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "household.example.yaml"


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
    timing = next(d.value for d in at.dataframe if "Buy in" in d.value.columns)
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
