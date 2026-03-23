from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Any

from pydantic import ValidationError

from .market_loader import MarketDataValidationError, MarketEnvironment
from .schemas import Position, PositionResult

try:
    import QuantLib as ql
except Exception as e:  # pragma: no cover
    ql = None  # type: ignore[assignment]
    _QUANTLIB_IMPORT_ERROR = e
else:
    _QUANTLIB_IMPORT_ERROR = None


def _require_quantlib() -> None:
    if ql is None:
        raise RuntimeError("QuantLib import failed; install QuantLib") from _QUANTLIB_IMPORT_ERROR


@dataclass(frozen=True)
class BumpSizes:
    spot_pct: float = 0.01
    vol_abs: float = 0.01
    rate_bp: float = 1.0
    theta_days: int = 1


def _as_ql_date(d) -> "ql.Date":
    _require_quantlib()
    if isinstance(d, ql.Date):
        return d
    raise TypeError("Expected ql.Date")


def _year_fraction(dc: "ql.DayCounter", d0: "ql.Date", d1: "ql.Date") -> float:
    return float(dc.yearFraction(d0, d1))


def _implied_vol_from_surface(
    vol_ts: "ql.BlackVolTermStructureHandle",
    expiry: "ql.Date",
    strike: float,
) -> float | None:
    try:
        t = vol_ts.blackVol(expiry, strike)
        return float(t)
    except Exception:
        return None


def _make_vol_handle(
    env: MarketEnvironment,
    underlying: str,
    position: Position,
) -> "ql.BlackVolTermStructureHandle":
    if position.vol_surface is not None:
        return env.vol_surfaces[position.vol_surface]

    return env.vol_surface(underlying)


def _make_discount_curve(env: MarketEnvironment, underlying: str, position: Position) -> "ql.YieldTermStructureHandle":
    if position.discount_curve is not None:
        return env.curves[position.discount_curve]
    return env.discount_curve(underlying)


def _make_process(
    env: MarketEnvironment,
    underlying: str,
    position: Position,
    *,
    spot_handle: "ql.QuoteHandle" | None = None,
    vol_handle: "ql.BlackVolTermStructureHandle" | None = None,
    discount_curve: "ql.YieldTermStructureHandle" | None = None,
) -> "ql.BlackScholesMertonProcess":
    _require_quantlib()

    spot = spot_handle or env.spot(underlying)
    div_yield = env.dividend_yield(underlying)
    rf = discount_curve or _make_discount_curve(env, underlying, position)
    vol = vol_handle or _make_vol_handle(env, underlying, position)

    return ql.BlackScholesMertonProcess(spot, div_yield, rf, vol)


def _bumped_rate_curve(
    base_curve: "ql.YieldTermStructureHandle", bump_bp: float
) -> "ql.YieldTermStructureHandle":
    _require_quantlib()

    spread = ql.SimpleQuote(bump_bp / 10000.0)
    spread_handle = ql.QuoteHandle(spread)

    bumped = ql.ZeroSpreadedTermStructure(base_curve, spread_handle)
    out = ql.RelinkableYieldTermStructureHandle()
    out.linkTo(bumped)
    return out


def _price_instrument(
    env: MarketEnvironment, position: Position, bump_sizes: BumpSizes
) -> tuple[float, float | None, str]:
    _require_quantlib()

    underlying = position.underlying
    expiry = ql.Date(position.expiry.day, position.expiry.month, position.expiry.year)

    if expiry <= env.valuation_date:
        raise MarketDataValidationError(
            "Expiry date before valuation date",
            errors=[{"loc": ["positions", position.instrument_id, "expiry"], "msg": "invalid expiry"}],
        )

    vol_ts = _make_vol_handle(env, underlying, position)
    implied_vol = None
    if position.strike is not None:
        implied_vol = _implied_vol_from_surface(vol_ts, expiry, float(position.strike))

    if position.type == "future":
        rf = _make_discount_curve(env, underlying, position)
        div = env.dividend_yield(underlying)
        dc = env.day_count
        t = _year_fraction(dc, env.valuation_date, expiry)

        r = float(rf.zeroRate(expiry, dc, ql.Continuous).rate())
        q = float(div.zeroRate(expiry, dc, ql.Continuous).rate())
        b = float(env.borrow_rates.get(underlying, 0.0))

        spot = float(env.spots[underlying].value())
        fwd = spot * exp((r - q - b) * t)
        return float(fwd), implied_vol, "forward"

    if position.type in {"call", "put", "american"}:
        if position.strike is None:
            raise MarketDataValidationError(
                "Missing strike",
                errors=[{"loc": ["positions", position.instrument_id, "strike"], "msg": "required"}],
            )

        option_type = ql.Option.Call if position.type == "call" else ql.Option.Put
        payoff = ql.PlainVanillaPayoff(option_type, float(position.strike))

        if position.exercise_type == "american" or position.type == "american":
            exercise = ql.AmericanExercise(env.valuation_date, expiry)
            engine = ql.BinomialVanillaEngine(
                _make_process(env, underlying, position), "crr", 200
            )
            model = "binomial_crr"
        else:
            exercise = ql.EuropeanExercise(expiry)
            engine = ql.AnalyticEuropeanEngine(_make_process(env, underlying, position))
            model = "analytic_european"

        instrument = ql.VanillaOption(payoff, exercise)
        instrument.setPricingEngine(engine)
        return float(instrument.NPV()), implied_vol, model

    if position.type == "barrier":
        if position.strike is None or position.barrier is None or position.barrier_type is None:
            raise MarketDataValidationError(
                "Barrier option missing strike/barrier/barrier_type",
                errors=[{"loc": ["positions", position.instrument_id], "msg": "invalid barrier option"}],
            )

        barrier_map: dict[str, int] = {
            "down-and-out": ql.Barrier.DownOut,
            "down-and-in": ql.Barrier.DownIn,
            "up-and-out": ql.Barrier.UpOut,
            "up-and-in": ql.Barrier.UpIn,
        }

        barrier_type = barrier_map[position.barrier_type]
        payoff = ql.PlainVanillaPayoff(ql.Option.Call, float(position.strike))
        exercise = ql.EuropeanExercise(expiry)

        inst = ql.BarrierOption(barrier_type, float(position.barrier), 0.0, payoff, exercise)

        engine = ql.MCBarrierEngine(
            _make_process(env, underlying, position),
            "pseudorandom",
            timeStepsPerYear=365,
            requiredSamples=int(position.mc_paths),
        )
        inst.setPricingEngine(engine)
        return float(inst.NPV()), implied_vol, "mc_barrier"

    if position.type == "asian":
        if position.strike is None or position.averaging_type is None:
            raise MarketDataValidationError(
                "Asian option missing strike/averaging_type",
                errors=[{"loc": ["positions", position.instrument_id], "msg": "invalid asian option"}],
            )

        option_type = ql.Option.Call
        payoff = ql.PlainVanillaPayoff(option_type, float(position.strike))
        exercise = ql.EuropeanExercise(expiry)

        # Minimal discrete schedule: monthly from valuation to expiry
        fixing_dates = []
        d = env.calendar.advance(env.valuation_date, ql.Period("1M"))
        while d < expiry:
            fixing_dates.append(d)
            d = env.calendar.advance(d, ql.Period("1M"))
        if not fixing_dates:
            fixing_dates = [expiry]

        avg_type = (
            ql.Average.Arithmetic
            if position.averaging_type == "arithmetic"
            else ql.Average.Geometric
        )

        inst = ql.DiscreteAveragingAsianOption(
            avg_type,
            0.0,
            0,
            fixing_dates,
            payoff,
            exercise,
        )

        if position.averaging_type == "geometric":
            engine = ql.AnalyticDiscreteGeometricAveragePriceAsianEngine(
                _make_process(env, underlying, position)
            )
            model = "analytic_geometric_asian"
        else:
            engine = ql.MCDiscreteArithmeticAPEngine(
                _make_process(env, underlying, position),
                "pseudorandom",
                requiredSamples=int(position.mc_paths),
            )
            model = "mc_arithmetic_asian"

        inst.setPricingEngine(engine)
        return float(inst.NPV()), implied_vol, model

    if position.type == "lookback":
        if position.strike is None:
            raise MarketDataValidationError(
                "Lookback option missing strike",
                errors=[{"loc": ["positions", position.instrument_id, "strike"], "msg": "required"}],
            )

        payoff = ql.PlainVanillaPayoff(ql.Option.Call, float(position.strike))
        exercise = ql.EuropeanExercise(expiry)
        inst = ql.ContinuousFixedLookbackOption(payoff, exercise)

        engine = ql.MCLookbackEngine(
            _make_process(env, underlying, position),
            "pseudorandom",
            requiredSamples=int(position.mc_paths),
        )
        inst.setPricingEngine(engine)
        return float(inst.NPV()), implied_vol, "mc_lookback"

    raise MarketDataValidationError(
        "Unsupported instrument type",
        errors=[{"loc": ["positions", position.instrument_id, "type"], "msg": position.type}],
    )


def compute_greeks(
    env: MarketEnvironment,
    position: Position,
    *,
    bump_sizes: BumpSizes = BumpSizes(),
) -> tuple[float, float, float, float, float]:
    _require_quantlib()

    base_npv, _, _ = _price_instrument(env, position, bump_sizes)

    # Delta / Gamma via spot bump
    underlying = position.underlying
    base_spot_quote = env.spots[underlying]
    s0 = float(base_spot_quote.value())

    up_spot = ql.SimpleQuote(s0 * (1.0 + bump_sizes.spot_pct))
    dn_spot = ql.SimpleQuote(s0 * (1.0 - bump_sizes.spot_pct))

    up_env_spot = ql.QuoteHandle(up_spot)
    dn_env_spot = ql.QuoteHandle(dn_spot)

    vol_ts = _make_vol_handle(env, underlying, position)
    rf = _make_discount_curve(env, underlying, position)

    def npv_with(spot_handle: "ql.QuoteHandle" | None = None, vol_handle=None, rf_handle=None) -> float:
        # Reprice by cloning position with overrides through process
        # (implemented by passing handles into process)
        expiry = ql.Date(position.expiry.day, position.expiry.month, position.expiry.year)

        if position.type in {"call", "put", "american"}:
            option_type = ql.Option.Call if position.type == "call" else ql.Option.Put
            payoff = ql.PlainVanillaPayoff(option_type, float(position.strike))

            if position.exercise_type == "american" or position.type == "american":
                exercise = ql.AmericanExercise(env.valuation_date, expiry)
                engine = ql.BinomialVanillaEngine(
                    _make_process(
                        env,
                        underlying,
                        position,
                        spot_handle=spot_handle,
                        vol_handle=vol_handle,
                        discount_curve=rf_handle,
                    ),
                    "crr",
                    200,
                )
            else:
                exercise = ql.EuropeanExercise(expiry)
                engine = ql.AnalyticEuropeanEngine(
                    _make_process(
                        env,
                        underlying,
                        position,
                        spot_handle=spot_handle,
                        vol_handle=vol_handle,
                        discount_curve=rf_handle,
                    )
                )

            inst = ql.VanillaOption(payoff, exercise)
            inst.setPricingEngine(engine)
            return float(inst.NPV())

        # For exotic instruments, fall back to full pricing (no bumps supported yet)
        # to avoid incorrect greeks.
        return float(_price_instrument(env, position, bump_sizes)[0])

    npv_up = npv_with(spot_handle=up_env_spot, vol_handle=vol_ts, rf_handle=rf)
    npv_dn = npv_with(spot_handle=dn_env_spot, vol_handle=vol_ts, rf_handle=rf)

    delta = (npv_up - npv_dn) / (s0 * 2.0 * bump_sizes.spot_pct)
    gamma = (npv_up - 2.0 * base_npv + npv_dn) / ((s0 * bump_sizes.spot_pct) ** 2)

    # Vega via constant vol bump (approx)
    vega = 0.0
    if position.strike is not None:
        expiry = ql.Date(position.expiry.day, position.expiry.month, position.expiry.year)
        dc = env.day_count
        imp = _implied_vol_from_surface(vol_ts, expiry, float(position.strike))
        if imp is not None:
            bumped_vol = ql.BlackConstantVol(
                env.valuation_date, env.calendar, imp + bump_sizes.vol_abs, dc
            )
            bumped_vol_handle = ql.BlackVolTermStructureHandle(bumped_vol)
            npv_bumped_vol = npv_with(
                spot_handle=env.spot(underlying), vol_handle=bumped_vol_handle, rf_handle=rf
            )
            vega = (npv_bumped_vol - base_npv) / bump_sizes.vol_abs

    # Theta via eval date bump
    theta = 0.0
    try:
        old = ql.Settings.instance().evaluationDate
        new_date = env.calendar.advance(old, ql.Period(bump_sizes.theta_days, ql.Days))
        ql.Settings.instance().evaluationDate = new_date
        npv_theta = float(_price_instrument(env, position, bump_sizes)[0])
        theta = npv_theta - base_npv
    finally:
        ql.Settings.instance().evaluationDate = env.valuation_date

    # Rho via +1bp spreaded curve
    rho = 0.0
    try:
        bumped_rf = _bumped_rate_curve(rf, bump_sizes.rate_bp)
        npv_bumped_rf = npv_with(
            spot_handle=env.spot(underlying), vol_handle=vol_ts, rf_handle=bumped_rf
        )
        rho = (npv_bumped_rf - base_npv) / (bump_sizes.rate_bp / 10000.0)
    except Exception:
        rho = 0.0

    return float(delta), float(gamma), float(vega), float(theta), float(rho)


def price_positions(
    env: MarketEnvironment,
    positions: list[dict[str, Any]],
    *,
    bump_sizes: BumpSizes = BumpSizes(),
) -> list[PositionResult]:
    _require_quantlib()

    out: list[PositionResult] = []

    for raw in positions:
        try:
            pos = Position.model_validate(raw)
        except ValidationError as e:
            try:
                err_detail = e.errors(include_url=False)
            except Exception:
                err_detail = str(e)

            out.append(
                PositionResult(
                    instrument_id=str(raw.get("instrument_id", "")),
                    underlying=str(raw.get("underlying")) if raw.get("underlying") is not None else None,
                    strategy_id=str(raw.get("strategy_id")) if raw.get("strategy_id") is not None else None,
                    expiry=raw.get("expiry"),
                    unit_price=0.0,
                    position_value=0.0,
                    delta=0.0,
                    gamma=0.0,
                    vega=0.0,
                    theta=0.0,
                    rho=0.0,
                    pos_delta=0.0,
                    pos_gamma=0.0,
                    pos_vega=0.0,
                    pos_theta=0.0,
                    pos_rho=0.0,
                    implied_vol=None,
                    model="invalid",
                    pricing_error=f"position validation failed: {err_detail}",
                )
            )
            continue

        try:
            unit_price, implied_vol, model = _price_instrument(env, pos, bump_sizes)
            delta, gamma, vega, theta, rho = compute_greeks(
                env, pos, bump_sizes=bump_sizes
            )

            position_value = unit_price * pos.quantity * pos.multiplier

            out.append(
                PositionResult(
                    instrument_id=pos.instrument_id,
                    underlying=pos.underlying,
                    strategy_id=pos.strategy_id,
                    expiry=pos.expiry,
                    unit_price=float(unit_price),
                    position_value=float(position_value),
                    delta=float(delta),
                    gamma=float(gamma),
                    vega=float(vega),
                    theta=float(theta),
                    rho=float(rho),
                    pos_delta=float(delta * pos.quantity * pos.multiplier),
                    pos_gamma=float(gamma * pos.quantity * pos.multiplier),
                    pos_vega=float(vega * pos.quantity * pos.multiplier),
                    pos_theta=float(theta * pos.quantity * pos.multiplier),
                    pos_rho=float(rho * pos.quantity * pos.multiplier),
                    implied_vol=implied_vol,
                    model=model,
                    pricing_error=None,
                )
            )
        except Exception as e:
            out.append(
                PositionResult(
                    instrument_id=pos.instrument_id,
                    underlying=pos.underlying,
                    strategy_id=pos.strategy_id,
                    expiry=pos.expiry,
                    unit_price=0.0,
                    position_value=0.0,
                    delta=0.0,
                    gamma=0.0,
                    vega=0.0,
                    theta=0.0,
                    rho=0.0,
                    pos_delta=0.0,
                    pos_gamma=0.0,
                    pos_vega=0.0,
                    pos_theta=0.0,
                    pos_rho=0.0,
                    implied_vol=None,
                    model="error",
                    pricing_error=str(e),
                )
            )

    return out
