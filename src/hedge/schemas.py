from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field


class ReplicationParams(BaseModel):
    tolerance: float = 0.05
    futures_multiplier: float = 50.0
    transaction_cost_per_contract: float = 2.50


class PriceRequest(BaseModel):
    market_yaml: str
    positions: Any | None = None
    strategies: Any | None = None
    replication_params: ReplicationParams | None = None


class PositionResult(BaseModel):
    instrument_id: str
    underlying: str | None = None
    strategy_id: str | None = None
    expiry: date | None = None
    unit_price: float
    position_value: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    pos_delta: float
    pos_gamma: float
    pos_vega: float
    pos_theta: float
    pos_rho: float = 0.0
    implied_vol: float | None = None
    model: str
    pricing_error: str | None = None


class AggregatedGreeks(BaseModel):
    underlying: str
    position_value: float = 0.0
    pos_delta: float = 0.0
    pos_gamma: float = 0.0
    pos_vega: float = 0.0
    pos_theta: float = 0.0
    pos_rho: float = 0.0


class HedgeScheduleEntry(BaseModel):
    underlying: str
    futures_code: str
    futures_price: float
    net_position_delta: float
    contracts_exact: float
    contracts_rounded: int
    effective_delta: float
    residual_delta: float
    delta_coverage_pct: float
    transaction_cost: float
    rebalance_required: bool
    action: str


class PayoffPoint(BaseModel):
    spot: float
    payoff: float


class PayoffSeries(BaseModel):
    underlying: str
    expiry: date | None = None
    points: list[PayoffPoint] = Field(default_factory=list)


class ScenarioCell(BaseModel):
    spot_shock: float
    vol_shock: float
    pnl: float


class ScenarioGrid(BaseModel):
    cells: list[ScenarioCell] = Field(default_factory=list)


class Position(BaseModel):
    instrument_id: str
    type: Literal["call", "put", "future", "barrier", "asian", "american", "lookback"]
    underlying: str
    expiry: date
    quantity: float

    strategy_id: str | None = None

    strike: float | None = None
    multiplier: float = 100.0
    cost_basis: float = 0.0

    barrier: float | None = None
    barrier_type: Literal[
        "down-and-out", "down-and-in", "up-and-out", "up-and-in"
    ] | None = None

    averaging_type: Literal["arithmetic", "geometric"] | None = None
    exercise_type: Literal["european", "american", "bermudan"] = "european"

    vol_surface: str | None = None
    discount_curve: str | None = None

    pricing_method: Literal["analytic", "mc", "pde", "binomial", "auto"] = "auto"
    mc_paths: int = 100000


class PriceResponse(BaseModel):
    valuation_date: str
    positions: list[PositionResult]
    aggregated: dict[str, AggregatedGreeks]
    hedge_schedule: list[HedgeScheduleEntry]
    payoff_grid: dict[str, PayoffSeries]
    errors: list[str]


class ValidateMarketRequest(BaseModel):
    market_yaml: str


class ValidateMarketResponse(BaseModel):
    valid: bool
    underlyings: list[str]
    curves: list[str]
    vol_surfaces: list[str]
    futures_contracts: int
    errors: list[str]
    warnings: list[str]


class Strategy(BaseModel):
    strategy_id: str
    strategy_type: str | None = None
    legs: list[Position]


class HedgeSimulationParams(BaseModel):
    mode: Literal["forward", "mc"] = "forward"
    hedge_instrument: Literal["futures", "stock"] = "futures"
    futures_margin_fraction: float = 0.10
    step_days: int = 1
    n_paths: int = 50
    seed: int | None = None
    roll_days_before_expiry: int = 3
    run_until: Literal["expiration", "horizon_days", "end_date"] = "expiration"
    horizon_days: int | None = None
    end_date: date | None = None


class HedgeSimulationRow(BaseModel):
    path: int
    date: str
    spot: float
    hedge_instrument: Literal["futures", "stock"]
    futures_code: str
    futures_price: float
    hedge_unit_price: float
    portfolio_value: float
    portfolio_delta: float
    portfolio_gamma: float
    portfolio_vega: float
    portfolio_theta: float
    hedge_contracts: int
    trade_contracts: int
    transaction_cost: float
    hedge_pnl: float
    margin_required: float
    cash_balance: float
    cash_interest_pnl: float
    option_pnl_step: float
    option_attrib_delta: float
    option_attrib_gamma: float
    option_attrib_theta: float
    option_attrib_vega: float
    option_attrib_residual: float
    option_pnl: float
    total_pnl: float


class HedgeSimulationResponse(BaseModel):
    valuation_date: str
    t0_portfolio_value: float
    rows: list[HedgeSimulationRow]


class SimulateHedgeRequest(BaseModel):
    market_yaml: str
    positions: Any | None = None
    strategies: Any | None = None
    replication_params: ReplicationParams | None = None
    simulation_params: HedgeSimulationParams | None = None
