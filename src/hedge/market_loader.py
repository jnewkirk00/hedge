from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
from math import sqrt
from typing import Any, Literal

import pandas as pd
import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

try:
    import QuantLib as ql
except Exception as e:  # pragma: no cover
    ql = None  # type: ignore[assignment]
    _QUANTLIB_IMPORT_ERROR = e
else:
    _QUANTLIB_IMPORT_ERROR = None


class MarketDataValidationError(Exception):
    def __init__(self, message: str, *, errors: list[dict[str, Any]] | None = None):
        super().__init__(message)
        self.errors = errors or []

    @classmethod
    def from_pydantic(cls, exc: ValidationError) -> "MarketDataValidationError":
        errs: list[dict[str, Any]] = []
        for e in exc.errors(include_url=False):
            errs.append(
                {
                    "loc": list(e.get("loc", [])),
                    "msg": e.get("msg"),
                    "type": e.get("type"),
                }
            )
        return cls("Market data validation failed", errors=errs)


def _require_quantlib() -> None:
    if ql is None:
        raise RuntimeError(
            "QuantLib import failed; install QuantLib to use market_loader"
        ) from _QUANTLIB_IMPORT_ERROR


def _parse_iso_date(d: str) -> dt.date:
    return dt.date.fromisoformat(d)


def _to_ql_date(d: dt.date) -> "ql.Date":
    _require_quantlib()
    return ql.Date(d.day, d.month, d.year)


def _calendar_from_name(name: str) -> "ql.Calendar":
    _require_quantlib()

    parts = name.split(".")
    if len(parts) == 1:
        if parts[0] == "NullCalendar":
            return ql.NullCalendar()
        raise ValueError(f"Unknown calendar: {name}")

    family, market = parts[0], parts[1]
    if family == "UnitedStates":
        market_enum = getattr(ql.UnitedStates, market, None)
        if market_enum is None:
            raise ValueError(f"Unknown UnitedStates market: {market}")
        return ql.UnitedStates(market_enum)

    raise ValueError(f"Unsupported calendar family: {family}")


def _day_count_from_name(name: str) -> "ql.DayCounter":
    _require_quantlib()

    if name == "Actual365Fixed":
        return ql.Actual365Fixed()
    if name == "Actual360":
        return ql.Actual360()
    if name == "Thirty360":
        return ql.Thirty360(ql.Thirty360.BondBasis)

    raise ValueError(f"Unknown day count: {name}")


def _period_to_date(
    *, valuation_date: "ql.Date", calendar: "ql.Calendar", tenor: str
) -> "ql.Date":
    _require_quantlib()

    try:
        p = ql.Period(tenor)
    except Exception as e:
        raise ValueError(f"Invalid tenor: {tenor}") from e

    return calendar.advance(valuation_date, p)


class MetaModel(BaseModel):
    valuation_date: dt.date
    calendar: str
    day_count: str
    currency: str


class CurveNodeModel(BaseModel):
    tenor: str | None = None
    date: dt.date | None = None
    rate: float

    @model_validator(mode="after")
    def _one_of_tenor_or_date(self) -> "CurveNodeModel":
        if (self.tenor is None) == (self.date is None):
            raise ValueError("Exactly one of tenor or date must be provided")
        return self


class CurveModel(BaseModel):
    type: Literal["zero", "discount", "par"]
    interpolation: Literal["LogLinearDiscount", "CubicSpline", "Linear"]
    day_count: str
    compounding: Literal["Continuous", "Annual", "SemiAnnual"]
    nodes: list[CurveNodeModel]


class DividendScheduleEntryModel(BaseModel):
    ex_date: dt.date
    amount: float


class DividendYieldNodeModel(BaseModel):
    tenor: str
    yield_: float = Field(alias="yield")


class DividendsModel(BaseModel):
    type: Literal["fixed_cash", "proportional", "yield_curve"]
    schedule: list[DividendScheduleEntryModel] | None = None
    nodes: list[DividendYieldNodeModel] | None = None

    @model_validator(mode="after")
    def _validate_payload(self) -> "DividendsModel":
        if self.type == "fixed_cash" and not self.schedule:
            raise ValueError("dividends.schedule is required for fixed_cash")
        if self.type == "yield_curve" and not self.nodes:
            raise ValueError("dividends.nodes is required for yield_curve")
        return self


class HistoryInlineRowModel(BaseModel):
    date: dt.date
    close: float
    volume: float | None = None


class HistoryModel(BaseModel):
    source: Literal["inline", "file"]
    prices: list[HistoryInlineRowModel] | None = None
    path: str | None = None

    @model_validator(mode="after")
    def _validate_history(self) -> "HistoryModel":
        if self.source == "inline" and not self.prices:
            raise ValueError("history.prices is required for inline")
        if self.source == "file" and not self.path:
            raise ValueError("history.path is required for file")
        return self


class UnderlyingModel(BaseModel):
    spot: float
    currency: str
    discount_curve: str
    borrow_rate: float = 0.0
    dividends: DividendsModel | None = None
    history: HistoryModel | None = None


class VolExtrapolationModel(BaseModel):
    strike: Literal["Flat", "Linear"] = "Flat"
    time: Literal["Flat"] = "Flat"


class VolSurfaceModel(BaseModel):
    underlying: str
    type: Literal["black_variance", "local_vol", "sabr", "heston"]
    interpolation: Literal["Bicubic", "Bilinear"] | None = None
    extrapolation: VolExtrapolationModel | None = None
    day_count: str | None = None
    strike_type: Literal["absolute", "delta", "log_moneyness"] | None = None

    expiries: list[dt.date]

    strikes: list[float] | None = None
    vols: list[list[float]] | None = None

    beta: float | None = None
    params: list[dict[str, Any]] | None = None

    @model_validator(mode="after")
    def _validate_surface(self) -> "VolSurfaceModel":
        if self.type == "black_variance":
            if not self.strikes or not self.vols:
                raise ValueError("strikes and vols are required for black_variance")
            if len(self.vols) != len(self.expiries):
                raise ValueError("vols rows must match expiries length")
            for r in self.vols:
                if len(r) != len(self.strikes):
                    raise ValueError("vols cols must match strikes length")
                for v in r:
                    if v < 0.01 or v > 5.0:
                        raise ValueError("vol values must be in [0.01, 5.0]")
        if self.type == "sabr":
            if self.beta is None or self.params is None:
                raise ValueError("beta and params are required for sabr")
        return self


class FutureContractModel(BaseModel):
    code: str
    expiry: dt.date
    price: float
    open_interest: float | None = None


class SabrParamModel(BaseModel):
    expiry: dt.date
    alpha: float
    rho: float
    nu: float


class FuturesStripModel(BaseModel):
    underlying: str
    exchange: str
    multiplier: float
    tick_size: float
    contracts: list[FutureContractModel]


class MarketYamlModel(BaseModel):
    meta: MetaModel
    curves: dict[str, CurveModel] = Field(default_factory=dict)
    underlyings: dict[str, UnderlyingModel] = Field(default_factory=dict)
    vol_surfaces: dict[str, VolSurfaceModel] = Field(default_factory=dict)
    futures: dict[str, FuturesStripModel] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _refs_exist(self) -> "MarketYamlModel":
        curve_names = set(self.curves.keys())
        for u_name, u in self.underlyings.items():
            if u.discount_curve not in curve_names:
                raise ValueError(
                    f"underlyings.{u_name}.discount_curve references unknown curve '{u.discount_curve}'"
                )
        for s_name, s in self.vol_surfaces.items():
            if s.underlying not in self.underlyings:
                raise ValueError(
                    f"vol_surfaces.{s_name}.underlying references unknown underlying '{s.underlying}'"
                )
        for f_name, f in self.futures.items():
            if f.underlying not in self.underlyings:
                raise ValueError(
                    f"futures.{f_name}.underlying references unknown underlying '{f.underlying}'"
                )
        return self


@dataclass
class MarketEnvironment:
    valuation_date: "ql.Date"
    calendar: "ql.Calendar"
    day_count: "ql.DayCounter"

    curves: dict[str, "ql.YieldTermStructureHandle"]
    spots: dict[str, "ql.SimpleQuote"]
    spot_handles: dict[str, "ql.QuoteHandle"]
    dividends: dict[str, Any]
    borrow_rates: dict[str, float]
    vol_surfaces: dict[str, "ql.BlackVolTermStructureHandle"]
    futures: dict[str, dict[str, "ql.SimpleQuote"]]
    history: dict[str, pd.DataFrame]

    _underlying_discount_curve_name: dict[str, str]
    _surface_names_by_underlying: dict[str, list[str]]
    _futures_expiries: dict[str, dict[str, "ql.Date"]]

    @classmethod
    def from_yaml(cls, yaml_text: str) -> "MarketEnvironment":
        _require_quantlib()

        try:
            raw = yaml.safe_load(yaml_text)
        except Exception as e:
            raise MarketDataValidationError("YAML parse failed", errors=[{"msg": str(e)}])

        try:
            parsed = MarketYamlModel.model_validate(raw)
        except ValidationError as e:
            raise MarketDataValidationError.from_pydantic(e)
        except Exception as e:
            raise MarketDataValidationError("Market data validation failed", errors=[{"msg": str(e)}])

        valuation_date = _to_ql_date(parsed.meta.valuation_date)
        calendar = _calendar_from_name(parsed.meta.calendar)
        day_count = _day_count_from_name(parsed.meta.day_count)

        ql.Settings.instance().evaluationDate = valuation_date

        curves: dict[str, ql.YieldTermStructureHandle] = {}

        for curve_name, curve in parsed.curves.items():
            dates: list[ql.Date] = []
            rates: list[float] = []

            for n in curve.nodes:
                if n.tenor is not None:
                    d = _period_to_date(
                        valuation_date=valuation_date, calendar=calendar, tenor=n.tenor
                    )
                else:
                    d = _to_ql_date(n.date)  # type: ignore[arg-type]
                dates.append(d)
                rates.append(float(n.rate))

            for i in range(1, len(dates)):
                if dates[i] <= dates[i - 1]:
                    raise MarketDataValidationError(
                        "Curve nodes must be strictly increasing",
                        errors=[{"loc": ["curves", curve_name, "nodes"], "msg": "not increasing"}],
                    )

            dc = _day_count_from_name(curve.day_count)

            # QuantLib term structures typically have their reference date at the first pillar.
            # If the first pillar is after the valuation date, querying discount(valuation_date)
            # can raise "negative time". Insert an anchor at valuation_date.
            if dates and dates[0] > valuation_date:
                if curve.type == "discount":
                    dates = [valuation_date] + dates
                    rates = [1.0] + rates
                else:
                    dates = [valuation_date] + dates
                    rates = [float(rates[0])] + rates

            if curve.type == "par":
                raise MarketDataValidationError(
                    "Curve type 'par' not implemented",
                    errors=[{"loc": ["curves", curve_name, "type"], "msg": "par not supported"}],
                )

            if curve.type == "discount":
                discounts = rates
                ts = ql.DiscountCurve(dates, discounts, dc, calendar)
            else:
                ts = ql.ZeroCurve(dates, rates, dc, calendar)

            handle = ql.RelinkableYieldTermStructureHandle()
            handle.linkTo(ts)
            curves[curve_name] = handle

        spots: dict[str, ql.SimpleQuote] = {}
        spot_handles: dict[str, ql.QuoteHandle] = {}
        dividends: dict[str, Any] = {}
        borrow_rates: dict[str, float] = {}
        history: dict[str, pd.DataFrame] = {}
        underlying_discount_curve_name: dict[str, str] = {}

        for u_name, u in parsed.underlyings.items():
            q = ql.SimpleQuote(float(u.spot))
            spots[u_name] = q
            spot_handles[u_name] = ql.QuoteHandle(q)

            borrow_rates[u_name] = float(u.borrow_rate)
            underlying_discount_curve_name[u_name] = u.discount_curve

            if u.dividends is not None:
                if u.dividends.type == "fixed_cash":
                    sched = []
                    for row in u.dividends.schedule or []:
                        sched.append(ql.FixedDividend(float(row.amount), _to_ql_date(row.ex_date)))
                    dividends[u_name] = sched
                elif u.dividends.type == "yield_curve":
                    nodes = u.dividends.nodes or []
                    div_dates: list[ql.Date] = []
                    div_rates: list[float] = []
                    for node in nodes:
                        d = _period_to_date(
                            valuation_date=valuation_date,
                            calendar=calendar,
                            tenor=node.tenor,
                        )
                        div_dates.append(d)
                        div_rates.append(float(node.yield_))
                    div_dc = _day_count_from_name(parsed.meta.day_count)
                    for i in range(1, len(div_dates)):
                        if div_dates[i] <= div_dates[i - 1]:
                            raise MarketDataValidationError(
                                "Dividend yield nodes must be strictly increasing",
                                errors=[
                                    {
                                        "loc": [
                                            "underlyings",
                                            u_name,
                                            "dividends",
                                            "nodes",
                                        ],
                                        "msg": "not increasing",
                                    }
                                ],
                            )

                    if div_dates and div_dates[0] > valuation_date:
                        div_dates = [valuation_date] + div_dates
                        div_rates = [float(div_rates[0])] + div_rates

                    ts = ql.ZeroCurve(div_dates, div_rates, div_dc, calendar)
                    h = ql.RelinkableYieldTermStructureHandle()
                    h.linkTo(ts)
                    dividends[u_name] = h
                else:
                    raise MarketDataValidationError(
                        "Dividend type not supported",
                        errors=[
                            {
                                "loc": ["underlyings", u_name, "dividends", "type"],
                                "msg": "proportional not supported",
                            }
                        ],
                    )

            if u.history is not None:
                if u.history.source == "inline":
                    rows = u.history.prices or []
                    df = pd.DataFrame(
                        {
                            "date": [r.date for r in rows],
                            "close": [float(r.close) for r in rows],
                            "volume": [float(r.volume) if r.volume is not None else None for r in rows],
                        }
                    )
                    df["date"] = pd.to_datetime(df["date"])
                    df = df.sort_values("date").set_index("date")
                else:
                    df = pd.read_csv(u.history.path)  # type: ignore[arg-type]
                    if "date" in df.columns:
                        df["date"] = pd.to_datetime(df["date"])
                        df = df.sort_values("date").set_index("date")

                if "close" in df.columns:
                    rets = df["close"].astype(float).pct_change()
                    for w in (21, 63, 252):
                        df[f"rv_{w}d"] = rets.rolling(w).std() * sqrt(252.0)

                history[u_name] = df

        vol_surfaces: dict[str, ql.BlackVolTermStructureHandle] = {}
        surface_names_by_underlying: dict[str, list[str]] = {}

        for s_name, s in parsed.vol_surfaces.items():
            surface_names_by_underlying.setdefault(s.underlying, []).append(s_name)

            dc = _day_count_from_name(s.day_count or parsed.meta.day_count)

            if s.type == "black_variance":
                strikes = [float(x) for x in (s.strikes or [])]
                expiries = [_to_ql_date(d) for d in s.expiries]

                if any(d <= valuation_date for d in expiries):
                    raise MarketDataValidationError(
                        "Expiry date before valuation date",
                        errors=[{"loc": ["vol_surfaces", s_name, "expiries"], "msg": "invalid expiry"}],
                    )

                vol_rows = s.vols or []
                # QuantLib expects matrix dimensions: rows=strikes, cols=dates
                m = ql.Matrix(len(strikes), len(expiries))
                for date_idx, row in enumerate(vol_rows):
                    for strike_idx, v in enumerate(row):
                        m[strike_idx][date_idx] = float(v)

                surf = ql.BlackVarianceSurface(
                    valuation_date, calendar, expiries, strikes, m, dc
                )
                surf.enableExtrapolation()

                handle = ql.BlackVolTermStructureHandle(surf)
                vol_surfaces[s_name] = handle

            elif s.type == "sabr":
                spot = float(spots[s.underlying].value())
                beta = float(s.beta)

                # Build a strike×expiry implied vol grid from SABR params.
                # If strikes are not provided (as in the spec SABR example), generate a moneyness grid.
                strikes = [float(x) for x in (s.strikes or [])]
                if not strikes:
                    strikes = [spot * m for m in (0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20)]

                try:
                    sabr_params = [SabrParamModel.model_validate(p) for p in (s.params or [])]
                except ValidationError as e:
                    raise MarketDataValidationError.from_pydantic(e)

                # Keep only params with expiry strictly after valuation date
                sabr_params = [p for p in sabr_params if _to_ql_date(p.expiry) > valuation_date]
                if not sabr_params:
                    raise MarketDataValidationError(
                        "SABR surface has no valid params",
                        errors=[{"loc": ["vol_surfaces", s_name, "params"], "msg": "empty"}],
                    )

                sabr_params = sorted(sabr_params, key=lambda p: p.expiry)
                expiries = [_to_ql_date(p.expiry) for p in sabr_params]

                m = ql.Matrix(len(strikes), len(expiries))
                for date_idx, p in enumerate(sabr_params):
                    exp = expiries[date_idx]
                    alpha = float(p.alpha)
                    rho = float(p.rho)
                    nu = float(p.nu)

                    t = float(dc.yearFraction(valuation_date, exp))
                    if t <= 0.0:
                        continue

                    for strike_idx, k in enumerate(strikes):
                        v = float(
                            ql.sabrVolatility(
                                spot,
                                float(k),
                                t,
                                alpha,
                                beta,
                                nu,
                                rho,
                            )
                        )

                        if v < 0.01 or v > 5.0:
                            raise MarketDataValidationError(
                                "vol values must be in [0.01, 5.0]",
                                errors=[
                                    {
                                        "loc": ["vol_surfaces", s_name, "params"],
                                        "msg": "computed sabr vol out of range",
                                    }
                                ],
                            )

                        m[strike_idx][date_idx] = v

                surf = ql.BlackVarianceSurface(valuation_date, calendar, expiries, strikes, m, dc)
                surf.enableExtrapolation()
                vol_surfaces[s_name] = ql.BlackVolTermStructureHandle(surf)

            else:
                raise MarketDataValidationError(
                    "Vol surface type not implemented",
                    errors=[{"loc": ["vol_surfaces", s_name, "type"], "msg": "not supported"}],
                )

        futures: dict[str, dict[str, ql.SimpleQuote]] = {}
        futures_expiries: dict[str, dict[str, ql.Date]] = {}
        for _, strip in parsed.futures.items():
            futures.setdefault(strip.underlying, {})
            futures_expiries.setdefault(strip.underlying, {})
            for c in strip.contracts:
                futures[strip.underlying][c.code] = ql.SimpleQuote(float(c.price))
                futures_expiries[strip.underlying][c.code] = _to_ql_date(c.expiry)

        return cls(
            valuation_date=valuation_date,
            calendar=calendar,
            day_count=day_count,
            curves=curves,
            spots=spots,
            spot_handles=spot_handles,
            dividends=dividends,
            borrow_rates=borrow_rates,
            vol_surfaces=vol_surfaces,
            futures=futures,
            history=history,
            _underlying_discount_curve_name=underlying_discount_curve_name,
            _surface_names_by_underlying=surface_names_by_underlying,
            _futures_expiries=futures_expiries,
        )

    def spot(self, underlying: str) -> "ql.QuoteHandle":
        return self.spot_handles[underlying]

    def discount_curve(self, underlying: str) -> "ql.YieldTermStructureHandle":
        curve_name = self._underlying_discount_curve_name[underlying]
        return self.curves[curve_name]

    def vol_surface(
        self, underlying: str, surface_name: str | None = None
    ) -> "ql.BlackVolTermStructureHandle":
        if surface_name is not None:
            return self.vol_surfaces[surface_name]

        names = self._surface_names_by_underlying.get(underlying, [])
        if not names:
            raise KeyError(f"No vol surface found for underlying {underlying}")
        return self.vol_surfaces[names[0]]

    def dividend_yield(self, underlying: str) -> "ql.YieldTermStructureHandle":
        div = self.dividends.get(underlying)
        if isinstance(div, ql.YieldTermStructureHandle):
            return div

        flat = ql.FlatForward(
            self.valuation_date, 0.0, _day_count_from_name("Actual365Fixed")
        )
        h = ql.RelinkableYieldTermStructureHandle()
        h.linkTo(flat)
        return h

    def nearest_future(self, underlying: str, expiry: "ql.Date") -> "ql.SimpleQuote":
        strip = self.futures.get(underlying, {})
        if not strip:
            raise KeyError(f"No futures strip found for underlying {underlying}")

        expiries = self._futures_expiries.get(underlying, {})
        if not expiries:
            first_code = next(iter(strip.keys()))
            return strip[first_code]

        best_code: str | None = None
        best_dt: ql.Date | None = None

        for code, dt in expiries.items():
            if dt < self.valuation_date:
                continue

            if dt >= expiry:
                if best_dt is None or dt < best_dt:
                    best_dt = dt
                    best_code = code

        if best_code is None:
            best_code = max(expiries.keys(), key=lambda c: expiries[c])

        return strip[best_code]
