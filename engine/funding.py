"""The only place money leaves the household. Order: CPF OA (if allowed), cash above the buffer,
ETF sale, cash below the buffer (breach), overdraft (insolvent).
CPF first uses the Valuation Limit, then the extra room up to the Withdrawal Limit."""

from dataclasses import dataclass, field

EPS = 1e-9


@dataclass
class Wallet:
    cash: float
    etf: float
    oa: dict[str, float]
    cpf_used: dict[str, float]
    cpf_limit_left: float
    buffer: float
    sell_fee_pct: float
    # Beyond the Valuation Limit (cpf_limit_left used up): room left up to the Withdrawal Limit, usable only from OA
    # above each person's floor (the Basic Retirement Sum not covered by their SA).
    extra_left: float = 0.0
    oa_floor: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Funded:
    cpf: dict[str, float] = field(default_factory=dict)
    cash_above_buffer: float = 0.0
    etf_sold: float = 0.0   # ETF value sold, including the fee
    etf_fee: float = 0.0
    cash_below_buffer: float = 0.0
    overdraft: float = 0.0

    @property
    def breach(self) -> bool:
        return self.cash_below_buffer > EPS or self.overdraft > EPS

    @property
    def insolvent(self) -> bool:
        return self.overdraft > EPS


def fund(w: Wallet, amount: float, cpf_allowance: dict[str, float] | None = None) -> Funded:
    """Pay `amount`. `cpf_allowance` maps person -> most that person's OA may pay (None = cash only)."""
    remaining = max(0.0, amount)
    cpf: dict[str, float] = {}
    for key, allow in (cpf_allowance or {}).items():
        take = max(0.0, min(allow, w.oa[key], w.cpf_limit_left, remaining))
        w.oa[key] -= take
        w.cpf_used[key] += take
        w.cpf_limit_left -= take
        remaining -= take
        above_floor = w.oa[key] - w.oa_floor.get(key, 0.0)
        extra = max(0.0, min(allow - take, above_floor, w.extra_left, remaining))
        w.oa[key] -= extra
        w.cpf_used[key] += extra
        w.extra_left -= extra
        remaining -= extra
        cpf[key] = take + extra

    above = min(remaining, max(0.0, w.cash - w.buffer))
    w.cash -= above
    remaining -= above

    etf_sold = etf_fee = 0.0
    if remaining > EPS and w.etf > EPS:
        etf_sold = min(w.etf, remaining / (1 - w.sell_fee_pct))
        net = etf_sold * (1 - w.sell_fee_pct)
        etf_fee = etf_sold - net
        w.etf -= etf_sold
        remaining -= net

    below = min(max(0.0, remaining), max(0.0, w.cash))
    w.cash -= below
    remaining -= below

    overdraft = remaining if remaining > EPS else 0.0
    w.cash -= overdraft
    return Funded(cpf, above, etf_sold, etf_fee, below, overdraft)
