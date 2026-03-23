from __future__ import annotations

from dataclasses import dataclass
from math import exp, sqrt
from typing import Any

import numpy as np

from .market_loader import MarketEnvironment
from .schemas import (
    HedgeScheduleEntry,
    HedgeSimulationParams,
    HedgeSimulationResponse,
    HedgeSimulationRow,
    Position,
    PositionResult,
    ReplicationParams,
)

try:
    import QuantLib as ql
except Exception:  # pragma: no cover
    ql = None  # type: ignore[assignment]


@dataclass(frozen=True)
class DeltaPathSimulation:
    spots: list[float]
    deltas: list[float]
    hedge_contracts: list[int]
    rebalance_indices: list[int]


def _require_quantlib() -> None:
    if ql is None:
        raise RuntimeError("QuantLib import failed; install QuantLib")


def _year_fraction(dc: "ql.DayCounter", d0: "ql.Date", d1: "ql.Date") -> float:
    return float(dc.yearFraction(d0, d1))


def _discount_factor(curve: "ql.YieldTermStructureHandle", d: "ql.Date") -> float:
    _require_quantlib()
    return float(curve.discount(d))


def _forward_rate_continuous(
    curve: "ql.YieldTermStructureHandle", dc: "ql.DayCounter", d0: "ql.Date", d1: "ql.Date"
) -> float:
    _require_quantlib()
    if d1 <= d0:
        return 0.0
    t = _year_fraction(dc, d0, d1)
    df0 = _discount_factor(curve, d0)
    df1 = _discount_factor(curve, d1)
    return float(-np.log(df1 / df0) / max(t, 1e-12))


def _remaining_implied_vol(
    vol_ts: "ql.BlackVolTermStructureHandle",
    dc: "ql.DayCounter",
    strike: float,
    d_now: "ql.Date",
    d_exp: "ql.Date",
) -> float:
    _require_quantlib()
    if d_exp <= d_now:
        return 0.0

    var_T = float(vol_ts.blackVariance(d_exp, strike))
    var_t = float(vol_ts.blackVariance(d_now, strike))
    rem_var = max(0.0, var_T - var_t)
    tau = _year_fraction(dc, d_now, d_exp)
    if tau <= 0.0:
        return 0.0
    return float(sqrt(rem_var / tau))


def _bs_price_delta(
    *,
    spot: float,
    strike: float,
    tau: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
) -> tuple[float, float]:
    """Black-Scholes with continuous rates. Returns (price, delta) for 1 unit notional."""
    if tau <= 0.0:
        if option_type == "call":
            price = max(spot - strike, 0.0)
            delta = 1.0 if spot > strike else 0.0
        else:
            price = max(strike - spot, 0.0)
            delta = -1.0 if spot < strike else 0.0
        return float(price), float(delta)


def _bs_price_greeks(
    *,
    spot: float,
    strike: float,
    tau: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
) -> tuple[float, float, float, float, float]:
    """Black-Scholes with continuous rates. Returns (price, delta, gamma, vega, theta) for 1 unit notional.

    Theta is per-year (dPV/dt with t in years).
    """
    if tau <= 0.0:
        if option_type == "call":
            price = max(spot - strike, 0.0)
            delta = 1.0 if spot > strike else 0.0
        else:
            price = max(strike - spot, 0.0)
            delta = -1.0 if spot < strike else 0.0
        return float(price), float(delta), 0.0, 0.0, 0.0

    if sigma <= 0.0:
        # Degenerate: treat as forward intrinsic; higher order greeks ~0.
        fwd = spot * exp((r - q) * tau)
        df = exp(-r * tau)
        if option_type == "call":
            price = df * max(fwd - strike, 0.0)
            delta = exp(-q * tau) * (1.0 if fwd > strike else 0.0)
        else:
            price = df * max(strike - fwd, 0.0)
            delta = -exp(-q * tau) * (1.0 if fwd < strike else 0.0)
        return float(price), float(delta), 0.0, 0.0, 0.0

    _require_quantlib()
    std = sigma * sqrt(tau)
    d1 = (np.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * tau) / std
    d2 = d1 - std

    n_cdf = ql.CumulativeNormalDistribution()
    n_pdf = ql.NormalDistribution()
    Nd1 = float(n_cdf(d1))
    Nd2 = float(n_cdf(d2))
    phi = float(n_pdf(d1))

    df_r = exp(-r * tau)
    df_q = exp(-q * tau)

    if option_type == "call":
        price = spot * df_q * Nd1 - strike * df_r * Nd2
        delta = df_q * Nd1
        theta = (
            -spot * df_q * phi * sigma / (2.0 * sqrt(tau))
            - r * strike * df_r * Nd2
            + q * spot * df_q * Nd1
        )
    else:
        Nmd1 = float(n_cdf(-d1))
        Nmd2 = float(n_cdf(-d2))
        price = strike * df_r * Nmd2 - spot * df_q * Nmd1
        delta = -df_q * Nmd1
        theta = (
            -spot * df_q * phi * sigma / (2.0 * sqrt(tau))
            + r * strike * df_r * Nmd2
            - q * spot * df_q * Nmd1
        )

    gamma = df_q * phi / (spot * sigma * sqrt(tau))
    vega = spot * df_q * phi * sqrt(tau)
    return float(price), float(delta), float(gamma), float(vega), float(theta)


def _select_futures_code(
    env: MarketEnvironment,
    underlying: str,
    current_date: "ql.Date",
    *,
    roll_days_before_expiry: int,
) -> str:
    _require_quantlib()
    strip = env.futures.get(underlying, {})
    expiries = env._futures_expiries.get(underlying, {})
    if not strip:
        raise KeyError(f"No futures strip found for underlying {underlying}")
    if not expiries:
        return next(iter(strip.keys()))

    roll_cutoff = env.calendar.advance(current_date, ql.Period(int(roll_days_before_expiry), ql.Days))
    valid = [c for c, dt in expiries.items() if dt >= roll_cutoff]
    if not valid:
        return max(expiries.keys(), key=lambda c: expiries[c])
    return min(valid, key=lambda c: expiries[c])


def _futures_forward_price(
    env: MarketEnvironment,
    underlying: str,
    spot: float,
    current_date: "ql.Date",
    fut_expiry: "ql.Date",
) -> float:
    _require_quantlib()
    dc = env.day_count
    if fut_expiry <= current_date:
        return float(spot)

    rf = env.discount_curve(underlying)
    div = env.dividend_yield(underlying)
    b = float(env.borrow_rates.get(underlying, 0.0))

    r = _forward_rate_continuous(rf, dc, current_date, fut_expiry)
    q = _forward_rate_continuous(div, dc, current_date, fut_expiry)
    tau = _year_fraction(dc, current_date, fut_expiry)
    return float(spot * exp((r - q - b) * tau))


def simulate_hedge(
    *,
    env: MarketEnvironment,
    positions: list[Position],
    replication_params: ReplicationParams,
    simulation_params: HedgeSimulationParams,
) -> HedgeSimulationResponse:
    _require_quantlib()

    if not positions:
        return HedgeSimulationResponse(
            valuation_date=str(env.valuation_date.ISO()),
            t0_portfolio_value=0.0,
            rows=[],
        )

    # For now we simulate until the last expiry in the portfolio.
    last_expiry = max(
        ql.Date(p.expiry.day, p.expiry.month, p.expiry.year) for p in positions
    )

    if last_expiry <= env.valuation_date:
        return HedgeSimulationResponse(
            valuation_date=str(env.valuation_date.ISO()),
            t0_portfolio_value=0.0,
            rows=[],
        )

    horizon = last_expiry
    if simulation_params.run_until == "horizon_days":
        if simulation_params.horizon_days is None:
            raise ValueError("horizon_days is required when run_until=horizon_days")
        horizon = env.calendar.advance(
            env.valuation_date,
            ql.Period(int(simulation_params.horizon_days), ql.Days),
            ql.Following,
        )
    elif simulation_params.run_until == "end_date":
        if simulation_params.end_date is None:
            raise ValueError("end_date is required when run_until=end_date")
        horizon = ql.Date(
            int(simulation_params.end_date.day),
            int(simulation_params.end_date.month),
            int(simulation_params.end_date.year),
        )
        if horizon <= env.valuation_date:
            horizon = env.valuation_date

    if horizon > last_expiry:
        horizon = last_expiry

    dc = env.day_count
    step = max(1, int(simulation_params.step_days))

    # Assume single underlying portfolio (consistent with current app focus).
    underlyings = sorted({p.underlying for p in positions})
    if len(underlyings) != 1:
        raise ValueError("simulate_hedge currently supports a single underlying")
    underlying = underlyings[0]

    spot0 = float(env.spots[underlying].value())
    rf_curve = env.discount_curve(underlying)
    div_curve = env.dividend_yield(underlying)
    b = float(env.borrow_rates.get(underlying, 0.0))
    vol_ts = env.vol_surface(underlying)

    def portfolio_value_greeks(
        *,
        spot: float,
        d_now: "ql.Date",
    ) -> tuple[float, float, float, float, float, float]:
        pv = 0.0
        pd = 0.0
        pg = 0.0
        pvga = 0.0
        pth = 0.0
        vega_sigma_w = 0.0
        vega_w = 0.0
        for p in positions:
            exp_date = ql.Date(p.expiry.day, p.expiry.month, p.expiry.year)
            if exp_date < d_now:
                continue

            # On expiry date, settle to intrinsic payoff.
            # This avoids option PV collapsing to 0 at expiry, which would make
            # option_pnl identical across paths at the end.
            if exp_date == d_now:
                if p.type not in {"call", "put"}:
                    raise ValueError(
                        "simulate_hedge currently supports only vanilla call/put positions"
                    )
                if p.strike is None:
                    raise ValueError("Missing strike")

                strike = float(p.strike)
                if p.type == "call":
                    unit_payoff = max(float(spot) - strike, 0.0)
                else:
                    unit_payoff = max(strike - float(spot), 0.0)

                mult = float(p.multiplier)
                qty = float(p.quantity)
                pv += unit_payoff * qty * mult
                # Delta at expiry is discontinuous; set to 0 for stability.
                continue

            if p.type not in {"call", "put"}:
                raise ValueError(
                    "simulate_hedge currently supports only vanilla call/put positions"
                )
            if p.strike is None:
                raise ValueError("Missing strike")

            r = _forward_rate_continuous(rf_curve, dc, d_now, exp_date)
            q = _forward_rate_continuous(div_curve, dc, d_now, exp_date)
            tau = _year_fraction(dc, d_now, exp_date)
            sigma = _remaining_implied_vol(vol_ts, dc, float(p.strike), d_now, exp_date)

            unit_price, unit_delta, unit_gamma, unit_vega, unit_theta = _bs_price_greeks(
                spot=spot,
                strike=float(p.strike),
                tau=float(tau),
                r=float(r),
                q=float(q),
                sigma=float(sigma),
                option_type=p.type,
            )

            mult = float(p.multiplier)
            qty = float(p.quantity)
            pv += unit_price * qty * mult
            pd += unit_delta * qty * mult

            pg += unit_gamma * qty * mult
            pvga += unit_vega * qty * mult
            pth += unit_theta * qty * mult

            if unit_vega != 0.0:
                vega_sigma_w += abs(unit_vega * qty * mult) * float(sigma)
                vega_w += abs(unit_vega * qty * mult)

        avg_sigma = float(vega_sigma_w / vega_w) if vega_w > 0 else 0.0
        return float(pv), float(pd), float(pg), float(pvga), float(pth), float(avg_sigma)

    t0_pv, t0_delta, t0_gamma, t0_vega, t0_theta, t0_avg_sigma = portfolio_value_greeks(
        spot=spot0, d_now=env.valuation_date
    )

    n_paths = 1 if simulation_params.mode == "forward" else max(1, int(simulation_params.n_paths))
    rng = np.random.default_rng(simulation_params.seed)

    rows: list[HedgeSimulationRow] = []

    for path in range(n_paths):
        current_date = env.valuation_date
        spot = float(spot0)

        hedge_instrument = simulation_params.hedge_instrument
        if hedge_instrument == "futures":
            futures_code = _select_futures_code(
                env,
                underlying,
                current_date,
                roll_days_before_expiry=int(simulation_params.roll_days_before_expiry),
            )
            fut_exp = env._futures_expiries.get(underlying, {}).get(futures_code)
            if fut_exp is None:
                fut_exp = horizon
            futures_price = _futures_forward_price(env, underlying, spot, current_date, fut_exp)
            hedge_unit_price = float(futures_price)
        else:
            futures_code = "STOCK"
            fut_exp = None
            futures_price = float(spot)
            hedge_unit_price = float(spot)

        pv, net_delta, net_gamma, net_vega, net_theta, avg_sigma = (
            t0_pv,
            t0_delta,
            t0_gamma,
            t0_vega,
            t0_theta,
            t0_avg_sigma,
        )
        if hedge_instrument == "futures":
            desired_contracts = int(
                round(-net_delta / float(replication_params.futures_multiplier))
            )
        else:
            # Stock hedge: interpret "contracts" fields as shares.
            desired_contracts = int(round(-net_delta))
        hedge_contracts = desired_contracts

        margin_fraction = max(0.0, float(simulation_params.futures_margin_fraction))
        if hedge_instrument == "futures":
            margin_required = (
                margin_fraction
                * abs(float(hedge_contracts))
                * float(replication_params.futures_multiplier)
                * float(hedge_unit_price)
            )
        else:
            margin_required = 0.0

        # Initial trade cost
        trade_contracts = hedge_contracts
        transaction_cost = abs(trade_contracts) * float(replication_params.transaction_cost_per_contract)
        hedge_pnl = 0.0

        # Cash account: start with the premium received/paid and fund hedging from it.
        # Positive cash means funds available to invest at risk-free.
        cash_balance = float(-t0_pv)
        cash_balance -= float(transaction_cost)
        margin_posted = 0.0

        # Fund the hedge instrument.
        if hedge_instrument == "futures":
            # Post initial margin from cash.
            margin_posted = float(margin_required)
            cash_balance -= float(margin_posted)
        else:
            # Buy/sell stock hedge using cash (shares can be short).
            cash_balance -= float(hedge_contracts) * float(spot)
        cumulative_cash_interest = 0.0

        option_pnl = pv - t0_pv
        option_pnl_step = 0.0
        option_attrib_delta = 0.0
        option_attrib_gamma = 0.0
        option_attrib_theta = 0.0
        option_attrib_vega = 0.0
        option_attrib_residual = 0.0
        total_pnl = option_pnl + hedge_pnl - transaction_cost + cumulative_cash_interest

        rows.append(
            HedgeSimulationRow(
                path=int(path),
                date=str(current_date.ISO()),
                spot=float(spot),
                hedge_instrument=hedge_instrument,
                futures_code=str(futures_code),
                futures_price=float(futures_price),
                hedge_unit_price=float(hedge_unit_price),
                portfolio_value=float(pv),
                portfolio_delta=float(net_delta),
                portfolio_gamma=float(net_gamma),
                portfolio_vega=float(net_vega),
                portfolio_theta=float(net_theta),
                hedge_contracts=int(hedge_contracts),
                trade_contracts=int(trade_contracts),
                transaction_cost=float(transaction_cost),
                hedge_pnl=float(hedge_pnl),
                margin_required=float(margin_required),
                cash_balance=float(cash_balance),
                cash_interest_pnl=float(cumulative_cash_interest),
                option_pnl_step=float(option_pnl_step),
                option_attrib_delta=float(option_attrib_delta),
                option_attrib_gamma=float(option_attrib_gamma),
                option_attrib_theta=float(option_attrib_theta),
                option_attrib_vega=float(option_attrib_vega),
                option_attrib_residual=float(option_attrib_residual),
                option_pnl=float(option_pnl),
                total_pnl=float(total_pnl),
            )
        )

        prev_futures_price = float(futures_price)
        cumulative_cost = float(transaction_cost)
        cumulative_hedge_pnl = 0.0

        prev_pv = float(pv)
        prev_delta = float(net_delta)
        prev_gamma = float(net_gamma)
        prev_vega = float(net_vega)
        prev_theta = float(net_theta)
        prev_avg_sigma = float(avg_sigma)

        while current_date < horizon:
            prev_spot = float(spot)
            # Use serial-day stepping then adjust forward to the next business day.
            # This avoids edge cases where advancing from a non-business day can move backwards.
            raw_next = ql.Date(int(current_date.serialNumber() + step))
            next_date = env.calendar.adjust(raw_next, ql.Following)
            if next_date <= current_date:
                next_date = env.calendar.advance(current_date, ql.Period(1, ql.Days), ql.Following)
            if next_date > horizon:
                next_date = horizon

            dt = max(0.0, _year_fraction(dc, current_date, next_date))

            if simulation_params.mode == "forward":
                r_step = _forward_rate_continuous(rf_curve, dc, current_date, next_date)
                q_step = _forward_rate_continuous(div_curve, dc, current_date, next_date)
                spot = float(spot * exp((r_step - q_step - b) * dt))
            else:
                # Risk-neutral step using local forward drift and local ATM-ish vol
                r_step = _forward_rate_continuous(rf_curve, dc, current_date, next_date)
                q_step = _forward_rate_continuous(div_curve, dc, current_date, next_date)
                # Use surface at strike=spot as an approximation
                sigma_step = _remaining_implied_vol(vol_ts, dc, float(spot), current_date, next_date)
                z = float(rng.standard_normal())
                spot = float(
                    spot
                    * exp(
                        (r_step - q_step - b - 0.5 * sigma_step * sigma_step) * dt
                        + sigma_step * sqrt(max(dt, 0.0)) * z
                    )
                )

            # Accrue interest on cash balance over the step using the risk-free curve.
            # Use continuous compounding consistent with other forward-rate helpers.
            if dt > 0:
                cash_grow = exp(float(r_step) * float(dt))
                interest_base = float(cash_balance + margin_posted)
                interest = float(interest_base) * float(cash_grow - 1.0)
                cash_balance = float(cash_balance + interest)
                cumulative_cash_interest = float(cumulative_cash_interest + interest)

            current_date = next_date

            # Hedge instrument pricing and hedge PnL from yesterday to today
            rolled = False
            if hedge_instrument == "futures":
                new_code = _select_futures_code(
                    env,
                    underlying,
                    current_date,
                    roll_days_before_expiry=int(simulation_params.roll_days_before_expiry),
                )
                rolled = new_code != futures_code
                futures_code = new_code
                fut_exp = env._futures_expiries.get(underlying, {}).get(futures_code)
                if fut_exp is None:
                    fut_exp = horizon
                futures_price = _futures_forward_price(env, underlying, spot, current_date, fut_exp)
                hedge_unit_price = float(futures_price)

                day_hedge_pnl = float(hedge_contracts) * float(
                    replication_params.futures_multiplier
                ) * (float(futures_price) - float(prev_futures_price))
            else:
                futures_code = "STOCK"
                futures_price = float(spot)
                hedge_unit_price = float(spot)
                day_hedge_pnl = float(hedge_contracts) * (
                    float(spot) - float(prev_futures_price)
                )
            cumulative_hedge_pnl += day_hedge_pnl
            prev_futures_price = float(futures_price)

            # Realize hedge PnL into cash.
            cash_balance = float(cash_balance + day_hedge_pnl)

            # Stock carry (dividends and borrow) over the period just elapsed.
            if hedge_instrument == "stock" and dt > 0:
                # Dividend yield approximated via q_step; pays/receives with sign of shares.
                div_cash = float(hedge_contracts) * float(prev_spot) * float(q_step) * float(dt)
                cash_balance = float(cash_balance + div_cash)

                # Borrow cost on short stock.
                short_shares = max(0.0, -float(hedge_contracts))
                borrow_cash = float(short_shares) * float(prev_spot) * float(b) * float(dt)
                cash_balance = float(cash_balance - borrow_cash)

            # Option PV / delta today
            pv, net_delta, net_gamma, net_vega, net_theta, avg_sigma = portfolio_value_greeks(
                spot=spot, d_now=current_date
            )

            dS = float(spot) - float(prev_spot)
            dSigma = float(avg_sigma) - float(prev_avg_sigma)
            option_pnl_step = float(pv) - float(prev_pv)

            option_attrib_delta = float(prev_delta) * float(dS)
            option_attrib_gamma = 0.5 * float(prev_gamma) * float(dS) * float(dS)
            option_attrib_theta = float(prev_theta) * float(dt)
            option_attrib_vega = float(prev_vega) * float(dSigma)
            option_attrib_residual = float(
                option_pnl_step
                - (
                    option_attrib_delta
                    + option_attrib_gamma
                    + option_attrib_theta
                    + option_attrib_vega
                )
            )

            prev_pv = float(pv)
            prev_delta = float(net_delta)
            prev_gamma = float(net_gamma)
            prev_vega = float(net_vega)
            prev_theta = float(net_theta)
            prev_avg_sigma = float(avg_sigma)

            # Desired hedge contracts (rounded)
            if hedge_instrument == "futures":
                desired_contracts = int(
                    round(-net_delta / float(replication_params.futures_multiplier))
                )
            else:
                desired_contracts = int(round(-net_delta))

            # Apply tolerance band + force rebalance on roll
            rebalance = False
            if rolled:
                rebalance = True
            else:
                if hedge_instrument == "futures":
                    resid = net_delta + float(hedge_contracts) * float(
                        replication_params.futures_multiplier
                    )
                else:
                    resid = net_delta + float(hedge_contracts)
                rebalance = abs(resid) / (abs(net_delta) + 1e-12) > float(
                    replication_params.tolerance
                )

            trade_contracts = 0
            transaction_cost = 0.0
            if rebalance:
                trade_contracts = int(desired_contracts - hedge_contracts)
                hedge_contracts = int(desired_contracts)
                transaction_cost = abs(trade_contracts) * float(
                    replication_params.transaction_cost_per_contract
                )
                cumulative_cost += float(transaction_cost)
                cash_balance = float(cash_balance - transaction_cost)

                if hedge_instrument == "stock":
                    # Pay/receive cash for shares traded at current spot.
                    cash_balance = float(cash_balance - float(trade_contracts) * float(spot))

            if hedge_instrument == "futures":
                margin_required = (
                    margin_fraction
                    * abs(float(hedge_contracts))
                    * float(replication_params.futures_multiplier)
                    * float(hedge_unit_price)
                )
                # Maintain margin: move cash into/out of posted collateral.
                delta_margin = float(margin_required) - float(margin_posted)
                cash_balance = float(cash_balance - delta_margin)
                margin_posted = float(margin_required)
            else:
                margin_required = 0.0
                margin_posted = 0.0

            option_pnl = pv - t0_pv
            total_pnl = option_pnl + cumulative_hedge_pnl - cumulative_cost + cumulative_cash_interest

            rows.append(
                HedgeSimulationRow(
                    path=int(path),
                    date=str(current_date.ISO()),
                    spot=float(spot),
                    hedge_instrument=hedge_instrument,
                    futures_code=str(futures_code),
                    futures_price=float(futures_price),
                    hedge_unit_price=float(hedge_unit_price),
                    portfolio_value=float(pv),
                    portfolio_delta=float(net_delta),
                    portfolio_gamma=float(net_gamma),
                    portfolio_vega=float(net_vega),
                    portfolio_theta=float(net_theta),
                    hedge_contracts=int(hedge_contracts),
                    trade_contracts=int(trade_contracts),
                    transaction_cost=float(transaction_cost),
                    hedge_pnl=float(day_hedge_pnl),
                    margin_required=float(margin_required),
                    cash_balance=float(cash_balance),
                    cash_interest_pnl=float(cumulative_cash_interest),
                    option_pnl_step=float(option_pnl_step),
                    option_attrib_delta=float(option_attrib_delta),
                    option_attrib_gamma=float(option_attrib_gamma),
                    option_attrib_theta=float(option_attrib_theta),
                    option_attrib_vega=float(option_attrib_vega),
                    option_attrib_residual=float(option_attrib_residual),
                    option_pnl=float(option_pnl),
                    total_pnl=float(total_pnl),
                )
            )

    return HedgeSimulationResponse(
        valuation_date=str(env.valuation_date.ISO()),
        t0_portfolio_value=float(t0_pv),
        rows=rows,
    )


def compute_hedge_schedule(
    results: list[PositionResult],
    env: MarketEnvironment,
    params: ReplicationParams,
) -> list[HedgeScheduleEntry]:
    by_underlying: dict[str, float] = {}

    for r in results:
        if r.underlying is None:
            continue
        by_underlying[r.underlying] = by_underlying.get(r.underlying, 0.0) + float(r.pos_delta)

    schedule: list[HedgeScheduleEntry] = []

    for underlying, net_delta in by_underlying.items():
        if abs(net_delta) < 1e-12:
            continue

        strip = env.futures.get(underlying, {})
        expiries = env._futures_expiries.get(underlying, {})

        if not strip:
            continue

        # Choose the nearest listed future (earliest expiry after valuation date)
        if expiries:
            code = min(
                expiries.keys(),
                key=lambda c: expiries[c],
            )
        else:
            code = next(iter(strip.keys()))

        quote = strip[code]
        futures_price = float(quote.value())

        # Futures delta per contract is approximately +multiplier in underlying units.
        # Choose contracts so that net_delta + contracts*multiplier ~= 0.
        contracts_exact = -net_delta / float(params.futures_multiplier)
        if abs(contracts_exact) < 0.5:
            contracts_rounded = 0
        else:
            contracts_rounded = int(round(contracts_exact))

        hedge_delta = contracts_rounded * float(params.futures_multiplier)
        residual_delta = net_delta + hedge_delta

        delta_coverage_pct = 0.0
        if net_delta != 0.0:
            delta_coverage_pct = 1.0 - abs(residual_delta) / abs(net_delta)
            delta_coverage_pct = max(0.0, min(1.0, delta_coverage_pct))

        if contracts_rounded == 0:
            rebalance_required = False
        else:
            rebalance_required = abs(residual_delta) / (abs(net_delta) + 1e-12) > float(params.tolerance)

        transaction_cost = abs(contracts_rounded) * float(params.transaction_cost_per_contract)

        if contracts_rounded == 0:
            action = "NO TRADE"
        else:
            action_side = "BUY" if contracts_rounded > 0 else "SELL"
            action = f"{action_side} {abs(contracts_rounded)} {code} @ {futures_price:.2f}"

        schedule.append(
            HedgeScheduleEntry(
                underlying=underlying,
                futures_code=code,
                futures_price=futures_price,
                net_position_delta=float(net_delta),
                contracts_exact=float(contracts_exact),
                contracts_rounded=int(contracts_rounded),
                effective_delta=float(hedge_delta),
                residual_delta=float(residual_delta),
                delta_coverage_pct=float(delta_coverage_pct),
                transaction_cost=float(transaction_cost),
                rebalance_required=bool(rebalance_required),
                action=action,
            )
        )

    return schedule


def simulate_delta_path(
    position: Position,
    env: MarketEnvironment,
    horizon_days: int = 60,
    n_steps: int = 120,
    rebalance_tolerance: float = 0.05,
    seed: int | None = None,
) -> DeltaPathSimulation:
    # Legacy demo helper. Prefer simulate_hedge for portfolio simulation.
    rng = np.random.default_rng(seed)

    underlying = position.underlying
    s0 = float(env.spots[underlying].value())

    # Use implied vol if available, else fallback
    imp = None
    if position.strike is not None:
        try:
            expiry = env.calendar.advance(env.valuation_date, 0)
            imp = float(env.vol_surface(underlying).blackVol(expiry, float(position.strike)))
        except Exception:
            imp = None

    sigma = float(imp) if imp is not None else 0.20

    dt = float(horizon_days) / 252.0 / float(n_steps)
    drift = 0.0

    spots: list[float] = [s0]
    deltas: list[float] = []
    hedge_contracts: list[int] = []
    rebalance_indices: list[int] = []

    current_contracts = 0

    for i in range(n_steps):
        z = float(rng.standard_normal())
        s_prev = spots[-1]
        s_next = s_prev * exp((drift - 0.5 * sigma * sigma) * dt + sigma * sqrt(dt) * z)
        spots.append(float(s_next))

        # Temporarily bump env spot for delta recompute
        base_spot = env.spots[underlying].value()
        env.spots[underlying].setValue(float(s_next))

        try:
            delta, *_ = compute_greeks(env, position, bump_sizes=BumpSizes())
        except Exception:
            delta = 0.0
        finally:
            env.spots[underlying].setValue(float(base_spot))

        deltas.append(float(delta))

        desired_contracts = int(round(-delta / 1.0))
        # Rebalance when drift beyond tolerance
        if i == 0:
            current_contracts = desired_contracts
            rebalance_indices.append(i)
        else:
            if abs(desired_contracts - current_contracts) / (abs(current_contracts) + 1e-12) > float(
                rebalance_tolerance
            ):
                current_contracts = desired_contracts
                rebalance_indices.append(i)

        hedge_contracts.append(int(current_contracts))

    return DeltaPathSimulation(
        spots=spots,
        deltas=deltas,
        hedge_contracts=hedge_contracts,
        rebalance_indices=rebalance_indices,
    )
