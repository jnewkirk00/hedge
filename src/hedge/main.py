from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError

try:
    import QuantLib as ql
except Exception:  # pragma: no cover
    ql = None  # type: ignore[assignment]

from .analytics import compute_payoff_grid, compute_scenario_grid
from .market_loader import MarketDataValidationError, MarketEnvironment
from .pricing_engine import price_positions
from .replication import compute_hedge_schedule, simulate_hedge
from .schemas import (
    AggregatedGreeks,
    HedgeSimulationParams,
    HedgeSimulationResponse,
    PriceRequest,
    PriceResponse,
    Position,
    ReplicationParams,
    SimulateHedgeRequest,
    Strategy,
    ValidateMarketRequest,
    ValidateMarketResponse,
)


def _allowed_origin() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGIN", "http://localhost:5500,http://127.0.0.1:5500")
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins


def _max_request_bytes() -> int:
    return int(os.getenv("MAX_REQUEST_BYTES", str(10 * 1024 * 1024)))


def _request_timeout_seconds() -> float:
    return float(os.getenv("REQUEST_TIMEOUT_SECONDS", "60"))


def _log_level() -> int:
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    return getattr(logging, level, logging.INFO)


app = FastAPI()

logging.basicConfig(level=_log_level(), format="%(message)s")
logger = logging.getLogger("hedge")


def _normalize_positions(payload: Any) -> list[dict[str, Any]]:
    def _unwrap_value(obj: Any) -> Any:
        if not isinstance(obj, dict):
            return None
        if isinstance(obj.get("value"), list):
            return obj.get("value")
        if isinstance(obj.get("Value"), list):
            return obj.get("Value")
        return None

    if isinstance(payload, list):
        # Typical case: list of position dicts
        if payload and all(isinstance(p, dict) for p in payload):
            # PowerShell sometimes wraps arrays as: [ {"Count": n, "value": [...] } ]
            if len(payload) == 1:
                unwrapped = _unwrap_value(payload[0])
                if isinstance(unwrapped, list):
                    return [p for p in unwrapped if isinstance(p, dict)]
            return payload

        return []

    if isinstance(payload, dict):
        unwrapped = _unwrap_value(payload)
        if isinstance(unwrapped, list):
            return [p for p in unwrapped if isinstance(p, dict)]

    return []


def _extract_positions_from_request(req: PriceRequest) -> list[dict[str, Any]]:
    if req.strategies is not None:
        strategies_payload: Any = req.strategies
        # PowerShell may wrap arrays as {Count: n, value: [...]} or [ {Count: n, value: [...]} ]
        if isinstance(strategies_payload, dict) and isinstance(
            strategies_payload.get("value"), list
        ):
            strategies_payload = strategies_payload.get("value")
        elif isinstance(strategies_payload, dict) and isinstance(
            strategies_payload.get("Value"), list
        ):
            strategies_payload = strategies_payload.get("Value")
        elif (
            isinstance(strategies_payload, list)
            and len(strategies_payload) == 1
            and isinstance(strategies_payload[0], dict)
            and isinstance(strategies_payload[0].get("value"), list)
        ):
            strategies_payload = strategies_payload[0].get("value")
        elif (
            isinstance(strategies_payload, list)
            and len(strategies_payload) == 1
            and isinstance(strategies_payload[0], dict)
            and isinstance(strategies_payload[0].get("Value"), list)
        ):
            strategies_payload = strategies_payload[0].get("Value")

        if not isinstance(strategies_payload, list):
            return []

        out: list[dict[str, Any]] = []
        for raw in strategies_payload:
            s = Strategy.model_validate(raw)
            for leg in s.legs:
                d = leg.model_dump(mode="json")
                d["strategy_id"] = s.strategy_id
                out.append(d)
        return out

    return _normalize_positions(req.positions)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origin(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_size_limit_middleware(request: Request, call_next):
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > _max_request_bytes():
                return JSONResponse(
                    status_code=413,
                    content={"error": "Request too large", "detail": {"max_bytes": _max_request_bytes()}},
                )
        except ValueError:
            pass

    return await call_next(request)


@app.middleware("http")
async def timeout_and_logging_middleware(request: Request, call_next):
    start = time.time()
    try:
        import anyio

        with anyio.fail_after(_request_timeout_seconds()):
            response = await call_next(request)
    except TimeoutError:
        return JSONResponse(
            status_code=504,
            content={"error": "Request timed out", "detail": {"timeout_seconds": _request_timeout_seconds()}},
        )
    finally:
        elapsed_ms = (time.time() - start) * 1000.0
        logger.info(
            json.dumps(
                {
                    "method": request.method,
                    "path": str(request.url.path),
                    "elapsed_ms": round(elapsed_ms, 2),
                }
            )
        )

    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, MarketDataValidationError):
        return JSONResponse(
            status_code=422,
            content={"error": str(exc), "detail": getattr(exc, "errors", [])},
        )

    if isinstance(exc, (RequestValidationError, ValidationError)):
        detail = getattr(exc, "errors", lambda: [])()
        return JSONResponse(
            status_code=422,
            content={"error": "Validation failed", "detail": detail},
        )

    return JSONResponse(
        status_code=500,
        content={"error": str(exc), "detail": None},
    )


@app.get("/health")
def health() -> dict[str, Any]:
    version = None
    if ql is not None:
        try:
            version = ql.__version__
        except Exception:
            version = None

    return {"status": "ok", "quantlib_version": version}


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "status": "ok",
        "endpoints": {
            "health": "/health",
            "docs": "/docs",
            "validate_market": "/validate-market",
            "price": "/price",
            "scenarios": "/scenarios",
        },
    }


@app.post("/validate-market", response_model=ValidateMarketResponse)
def validate_market(req: ValidateMarketRequest) -> ValidateMarketResponse:
    warnings: list[str] = []
    errors: list[str] = []

    env = MarketEnvironment.from_yaml(req.market_yaml)

    underlyings = sorted(list(env.spots.keys()))
    curves = sorted(list(env.curves.keys()))
    vol_surfaces = sorted(list(env.vol_surfaces.keys()))
    futures_contracts = sum(len(strip) for strip in env.futures.values())

    return ValidateMarketResponse(
        valid=True,
        underlyings=underlyings,
        curves=curves,
        vol_surfaces=vol_surfaces,
        futures_contracts=int(futures_contracts),
        errors=errors,
        warnings=warnings,
    )


@app.post("/price", response_model=PriceResponse)
def price(req: PriceRequest) -> PriceResponse:
    errors: list[str] = []

    env = MarketEnvironment.from_yaml(req.market_yaml)

    positions_payload = _extract_positions_from_request(req)
    if not positions_payload and (req.positions or req.strategies):
        hint: dict[str, Any] = {"type": type(req.positions).__name__}
        if req.strategies is not None:
            hint = {"strategies_type": type(req.strategies).__name__}
        else:
            if isinstance(req.positions, dict):
                hint["keys"] = sorted(list(req.positions.keys()))
            if isinstance(req.positions, list) and req.positions:
                hint["first_type"] = type(req.positions[0]).__name__
                if isinstance(req.positions[0], dict):
                    hint["first_keys"] = sorted(list(req.positions[0].keys()))

        errors.append(
            f"positions payload could not be normalized into a list of objects: {hint}"
        )

    validated_positions: list[Position] = []
    if positions_payload:
        pos_errors: list[dict[str, Any]] = []
        for i, raw in enumerate(positions_payload):
            try:
                validated_positions.append(Position.model_validate(raw))
            except ValidationError as e:
                for err in e.errors(include_url=False):
                    loc = ["positions", i] + [str(x) for x in err.get("loc", [])]
                    pos_errors.append(
                        {
                            "loc": loc,
                            "msg": err.get("msg"),
                            "type": err.get("type"),
                        }
                    )
        if pos_errors:
            raise MarketDataValidationError(
                "Position validation failed",
                errors=pos_errors,
            )

    results = price_positions(env, positions_payload)

    positions = validated_positions

    aggregated: dict[str, AggregatedGreeks] = {}
    for r in results:
        if r.underlying is None:
            continue
        a = aggregated.get(r.underlying)
        if a is None:
            a = AggregatedGreeks(underlying=r.underlying)
            aggregated[r.underlying] = a

        a.position_value += float(r.position_value)
        a.pos_delta += float(r.pos_delta)
        a.pos_gamma += float(r.pos_gamma)
        a.pos_vega += float(r.pos_vega)
        a.pos_theta += float(r.pos_theta)
        a.pos_rho += float(r.pos_rho)

    replication_params = req.replication_params or ReplicationParams()
    hedge_schedule = compute_hedge_schedule(results, env, replication_params)

    payoff_grid = {}
    if positions:
        payoff_grid = compute_payoff_grid(positions, env)

    return PriceResponse(
        valuation_date=str(env.valuation_date.ISO()),
        positions=results,
        aggregated=aggregated,
        hedge_schedule=hedge_schedule,
        payoff_grid=payoff_grid,
        errors=errors,
    )


class ScenariosRequest(BaseModel):
    market_yaml: str
    positions: Any
    strategies: Any | None = None
    spot_shocks: list[float]
    vol_shocks: list[float]


@app.post("/scenarios")
def scenarios(req: ScenariosRequest):
    env = MarketEnvironment.from_yaml(req.market_yaml)
    if req.strategies is not None:
        # Reuse PriceRequest extraction logic by adapting to PriceRequest
        tmp = PriceRequest(market_yaml=req.market_yaml, positions=None, strategies=req.strategies)
        positions_payload = _extract_positions_from_request(tmp)
    else:
        positions_payload = _normalize_positions(req.positions)
    positions = [Position.model_validate(p) for p in positions_payload]
    grid = compute_scenario_grid(positions, env, req.spot_shocks, req.vol_shocks)
    return grid


@app.post("/simulate-hedge", response_model=HedgeSimulationResponse)
def simulate_hedge_endpoint(req: SimulateHedgeRequest) -> HedgeSimulationResponse:
    env = MarketEnvironment.from_yaml(req.market_yaml)

    tmp = PriceRequest(
        market_yaml=req.market_yaml,
        positions=req.positions,
        strategies=req.strategies,
        replication_params=req.replication_params,
    )
    positions_payload = _extract_positions_from_request(tmp)

    validated_positions: list[Position] = []
    if positions_payload:
        pos_errors: list[dict[str, Any]] = []
        for i, raw in enumerate(positions_payload):
            try:
                validated_positions.append(Position.model_validate(raw))
            except ValidationError as e:
                for err in e.errors(include_url=False):
                    loc = ["positions", i] + [str(x) for x in err.get("loc", [])]
                    pos_errors.append(
                        {
                            "loc": loc,
                            "msg": err.get("msg"),
                            "type": err.get("type"),
                        }
                    )
        if pos_errors:
            raise MarketDataValidationError(
                "Position validation failed",
                errors=pos_errors,
            )

    replication_params = req.replication_params or ReplicationParams()
    simulation_params = req.simulation_params or HedgeSimulationParams()

    return simulate_hedge(
        env=env,
        positions=validated_positions,
        replication_params=replication_params,
        simulation_params=simulation_params,
    )
