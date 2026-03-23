from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any

import numpy as np
import pandas as pd

from .market_loader import MarketEnvironment
from .pricing_engine import price_positions
from .schemas import (
    AggregatedGreeks,
    PayoffPoint,
    PayoffSeries,
    Position,
    PositionResult,
    ScenarioCell,
    ScenarioGrid,
)


def aggregate_by_underlying(results: list[PositionResult]) -> dict[str, AggregatedGreeks]:
    out: dict[str, AggregatedGreeks] = {}

    for r in results:
        underlying = getattr(r, "underlying", None)
        if underlying is None:
            continue

        agg = out.get(underlying)
        if agg is None:
            agg = AggregatedGreeks(underlying=underlying)
            out[underlying] = agg

        agg.position_value += float(r.position_value)
        agg.pos_delta += float(r.pos_delta)
        agg.pos_gamma += float(r.pos_gamma)
        agg.pos_vega += float(r.pos_vega)
        agg.pos_theta += float(r.pos_theta)
        if hasattr(r, "pos_rho"):
            agg.pos_rho += float(getattr(r, "pos_rho"))

    return out


def _position_payoff_at_expiry(pos: Position, spot_at_expiry: float) -> float:
    t = pos.type

    if t == "future":
        return (spot_at_expiry - float(pos.cost_basis))

    if t in {"call", "american", "asian", "barrier", "lookback"}:
        if pos.strike is None:
            return 0.0
        return max(spot_at_expiry - float(pos.strike), 0.0) - float(pos.cost_basis)

    if t == "put":
        if pos.strike is None:
            return 0.0
        return max(float(pos.strike) - spot_at_expiry, 0.0) - float(pos.cost_basis)

    return 0.0


def compute_payoff_grid(
    positions: list[Position],
    env: MarketEnvironment,
    spot_range_pct: float = 0.30,
    n_points: int = 100,
) -> dict[str, PayoffSeries]:
    by_underlying: dict[str, list[Position]] = {}
    for p in positions:
        by_underlying.setdefault(p.underlying, []).append(p)

    out: dict[str, PayoffSeries] = {}

    for underlying, ups in by_underlying.items():
        spot0 = float(env.spots[underlying].value())
        lo = spot0 * (1.0 - float(spot_range_pct))
        hi = spot0 * (1.0 + float(spot_range_pct))
        xs = np.linspace(lo, hi, int(n_points))

        points: list[PayoffPoint] = []
        for s in xs:
            payoff = 0.0
            for p in ups:
                payoff += (
                    _position_payoff_at_expiry(p, float(s))
                    * float(p.quantity)
                    * float(p.multiplier)
                )
            points.append(PayoffPoint(spot=float(s), payoff=float(payoff)))

        out[underlying] = PayoffSeries(underlying=underlying, points=points)

    return out


def compute_scenario_grid(
    positions: list[Position],
    env: MarketEnvironment,
    spot_shocks: list[float],
    vol_shocks: list[float],
) -> ScenarioGrid:
    base_results = price_positions(env, [p.model_dump(mode="json") for p in positions])

    base_by_id: dict[str, PositionResult] = {r.instrument_id: r for r in base_results}

    cells: list[ScenarioCell] = []

    for s_shock in spot_shocks:
        for v_shock in vol_shocks:
            pnl = 0.0
            for p in positions:
                r = base_by_id.get(p.instrument_id)
                if r is None or r.pricing_error is not None:
                    continue

                spot0 = float(env.spots[p.underlying].value())
                d_spot = spot0 * float(s_shock)

                dv = float(v_shock)

                pnl += float(r.pos_delta) * d_spot
                pnl += float(r.pos_vega) * dv

            cells.append(
                ScenarioCell(spot_shock=float(s_shock), vol_shock=float(v_shock), pnl=float(pnl))
            )

    return ScenarioGrid(cells=cells)


def compute_realized_vol(
    history: pd.DataFrame,
    windows: list[int] = [21, 63, 252],
) -> dict[str, float]:
    if "close" not in history.columns:
        raise ValueError("history must include 'close'")

    close = history["close"].astype(float)
    rets = close.pct_change().dropna()

    out: dict[str, float] = {}
    for w in windows:
        if len(rets) < w:
            out[str(w)] = float("nan")
            continue
        out[str(w)] = float(rets.tail(w).std() * sqrt(252.0))

    return out


def var_historical(
    history: pd.DataFrame,
    confidence: float = 0.99,
    horizon_days: int = 1,
) -> float:
    if "close" not in history.columns:
        raise ValueError("history must include 'close'")

    close = history["close"].astype(float)
    rets = close.pct_change().dropna()

    if horizon_days != 1:
        rets = (1.0 + rets).rolling(int(horizon_days)).apply(np.prod, raw=True) - 1.0
        rets = rets.dropna()

    if rets.empty:
        return float("nan")

    alpha = 1.0 - float(confidence)
    q = float(np.quantile(rets.values, alpha))
    return float(-q)
