import pytest

from engine.funding import Wallet, fund


def wallet(**kw):
    base = dict(
        cash=50_000, etf=100_000, oa={"you": 30_000, "partner": 20_000},
        cpf_used={"you": 0.0, "partner": 0.0}, cpf_limit_left=1e12, buffer=20_000, sell_fee_pct=0.0,
    )
    base.update(kw)
    return Wallet(**base)


def test_cash_only_never_touches_cpf():
    w = wallet()
    r = fund(w, 10_000)
    assert r.cpf == {}
    assert w.oa == {"you": 30_000, "partner": 20_000}
    assert w.cash == 40_000


def test_order_cpf_then_cash_above_buffer_then_etf():
    w = wallet()
    r = fund(w, 100_000, {"you": 25_000, "partner": 25_000})
    assert r.cpf == {"you": 25_000, "partner": 20_000}  # partner limited by balance
    assert r.cash_above_buffer == 30_000
    assert r.etf_sold == pytest.approx(25_000)
    assert not r.breach
    assert w.cash == 20_000
    assert w.cpf_used == {"you": 25_000, "partner": 20_000}


def test_cpf_limit_caps_total_cpf():
    w = wallet(cpf_limit_left=10_000)
    r = fund(w, 40_000, {"you": 40_000})
    assert r.cpf == {"you": 10_000}
    assert w.cpf_limit_left == 0


def test_beyond_the_valuation_limit_only_oa_above_the_floor_pays():
    w = wallet(cpf_limit_left=5_000, extra_left=100_000, oa_floor={"you": 22_000, "partner": 0.0})
    r = fund(w, 40_000, {"you": 40_000})
    # 5,000 within the Valuation Limit, then only 30,000 - 5,000 - 22,000 = 3,000 above the floor
    assert r.cpf == {"you": pytest.approx(8_000)}
    assert w.oa["you"] == pytest.approx(22_000)
    assert w.extra_left == pytest.approx(97_000) and w.cpf_used["you"] == pytest.approx(8_000)


def test_extra_room_caps_cpf_beyond_the_valuation_limit():
    w = wallet(cpf_limit_left=0.0, extra_left=1_000)
    r = fund(w, 10_000, {"you": 10_000})
    assert r.cpf == {"you": pytest.approx(1_000)} and w.extra_left == 0


def test_etf_sale_grossed_up_for_fee():
    w = wallet(cash=20_000, sell_fee_pct=0.01)
    r = fund(w, 9_900)
    assert r.etf_sold == pytest.approx(10_000)
    assert r.etf_fee == pytest.approx(100)
    assert w.etf == pytest.approx(90_000)


def test_buffer_breach_then_insolvent():
    w = wallet(cash=30_000, etf=5_000)
    r = fund(w, 50_000)
    assert r.cash_above_buffer == 10_000
    assert r.etf_sold == 5_000
    assert r.cash_below_buffer == 20_000
    assert r.overdraft == 15_000
    assert r.breach and r.insolvent
    assert w.cash == -15_000


def test_non_owner_not_in_allowance_is_untouched():
    w = wallet()
    fund(w, 60_000, {"you": 60_000})
    assert w.oa["partner"] == 20_000
