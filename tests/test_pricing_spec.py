from __future__ import annotations

from pathlib import Path

import pytest

try:
    import QuantLib as ql
except Exception:  # pragma: no cover
    ql = None  # type: ignore[assignment]

from hedge.market_loader import MarketEnvironment
from hedge.pricing_engine import price_positions
from hedge.replication import compute_hedge_schedule
from hedge.schemas import ReplicationParams


pytestmark = pytest.mark.skipif(ql is None, reason="QuantLib not installed")


def _env() -> MarketEnvironment:
    yaml_text = Path("samples/market_data.yaml").read_text(encoding="utf-8")
    return MarketEnvironment.from_yaml(yaml_text)


def test_european_call_matches_black_scholes_closed_form_to_4dp():
    env = _env()

    underlying = "SPX"
    spot = float(env.spots[underlying].value())
    strike = 5500.0
    expiry = "2026-05-15"

    pos = {
        "instrument_id": "TEST_CALL",
        "type": "call",
        "underlying": underlying,
        "strike": strike,
        "expiry": expiry,
        "quantity": 1,
        "multiplier": 1,
        "cost_basis": 0,
        "exercise_type": "european",
    }

    res = price_positions(env, [pos])[0]
    assert res.pricing_error is None

    dc = env.day_count
    t = float(dc.yearFraction(env.valuation_date, ql.Date(15, 5, 2026)))
    rf = env.discount_curve(underlying)
    div = env.dividend_yield(underlying)
    r = float(rf.zeroRate(ql.Date(15, 5, 2026), dc, ql.Continuous).rate())
    q = float(div.zeroRate(ql.Date(15, 5, 2026), dc, ql.Continuous).rate())

    vol = env.vol_surface(underlying).blackVol(ql.Date(15, 5, 2026), strike)

    payoff = ql.PlainVanillaPayoff(ql.Option.Call, strike)
    exercise = ql.EuropeanExercise(ql.Date(15, 5, 2026))
    option = ql.VanillaOption(payoff, exercise)

    process = ql.BlackScholesMertonProcess(
        env.spot(underlying),
        env.dividend_yield(underlying),
        env.discount_curve(underlying),
        env.vol_surface(underlying),
    )
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    bs_price = float(option.NPV())

    assert round(res.unit_price, 4) == round(bs_price, 4)


def test_delta_sanity_deep_itm_call_and_deep_otm_put():
    env = _env()

    expiry = "2026-05-15"

    deep_itm_call = {
        "instrument_id": "ITM_CALL",
        "type": "call",
        "underlying": "SPX",
        "strike": 1000.0,
        "expiry": expiry,
        "quantity": 1,
        "multiplier": 1,
        "cost_basis": 0,
        "exercise_type": "european",
    }

    deep_otm_put = {
        "instrument_id": "OTM_PUT",
        "type": "put",
        "underlying": "SPX",
        "strike": 100.0,
        "expiry": expiry,
        "quantity": 1,
        "multiplier": 1,
        "cost_basis": 0,
        "exercise_type": "european",
    }

    r_call, r_put = price_positions(env, [deep_itm_call, deep_otm_put])

    assert r_call.pricing_error is None
    assert r_call.delta > 0.90

    assert r_put.pricing_error is None
    assert abs(r_put.delta) < 0.10


def test_barrier_option_price_is_less_than_equivalent_vanilla():
    env = _env()

    expiry = "2026-05-15"
    strike = 5500.0

    vanilla = {
        "instrument_id": "VANILLA_CALL",
        "type": "call",
        "underlying": "SPX",
        "strike": strike,
        "expiry": expiry,
        "quantity": 1,
        "multiplier": 1,
        "cost_basis": 0,
        "exercise_type": "european",
    }

    barrier = {
        "instrument_id": "BARRIER_CALL",
        "type": "barrier",
        "underlying": "SPX",
        "strike": strike,
        "barrier": 4800.0,
        "barrier_type": "down-and-out",
        "expiry": expiry,
        "quantity": 1,
        "multiplier": 1,
        "cost_basis": 0,
        "exercise_type": "european",
        "mc_paths": 50000,
    }

    r_vanilla, r_barrier = price_positions(env, [vanilla, barrier])
    assert r_vanilla.pricing_error is None
    assert r_barrier.pricing_error is None

    assert r_barrier.unit_price < r_vanilla.unit_price


def test_hedge_schedule_contracts_multiplier_approximately_offsets_net_delta():
    env = _env()

    # Use sample portfolio, scale it up to avoid no-trade band rounding to zero.
    sample_positions = Path("samples/portfolio.json").read_text(encoding="utf-8")
    import json

    positions = json.loads(sample_positions)
    for p in positions:
        p["quantity"] = float(p["quantity"]) * 20.0

    results = price_positions(env, positions)
    schedule = compute_hedge_schedule(results, env, ReplicationParams(futures_multiplier=50.0))

    assert schedule
    entry = schedule[0]

    # net_delta + hedge_delta == residual_delta by construction, so check that residual is within tolerance
    assert abs(entry.residual_delta) / (abs(entry.net_position_delta) + 1e-12) <= 0.25
