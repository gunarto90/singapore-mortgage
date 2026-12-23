from pathlib import Path

from streamlit.testing.v1 import AppTest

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
    own = next(d.value for d in at.dataframe if "setup" in d.value.columns).set_index("setup")
    assert len(own) == 4
    # incomes 9,000 vs 7,000 -> 56/44; the sidebar is on the default 50/50 preset
    assert own.loc["joint 50/50", "your share %"] == 50
    assert own.loc["joint by income", "your share %"] == 56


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
