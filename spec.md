# DELTA — Derivatives Analytics Platform
## Full Stack Specification for Cascade

---

## Project Overview

A web platform for uploading a derivatives portfolio and market data, computing option analytics via QuantLib, and generating futures replication schedules. The frontend is a static SPA deployed to Cloudflare Pages. The backend is a Python FastAPI service running QuantLib, deployed as a Docker container.

**Core principles:**
- All sensitive data stays in-transit only — no persistence, no database
- Market data is supplied entirely via a structured YAML file
- Portfolio is supplied via CSV or JSON file drop
- All quantitative computation happens server-side in Python/QuantLib
- Frontend is pure HTML/CSS/JS — no framework, no build step

---

## Repository Structure

```
delta/
├── frontend/
│   ├── index.html          # Single-file SPA
│   ├── _headers            # Cloudflare security headers
│   └── _redirects          # Cloudflare SPA routing
│
├── backend/
│   ├── main.py             # FastAPI application and routes
│   ├── market_loader.py    # YAML → QuantLib object graph
│   ├── pricing_engine.py   # Instrument pricing via QuantLib
│   ├── analytics.py        # Greeks, scenarios, aggregation
│   ├── replication.py      # Futures delta hedge schedules
│   ├── schemas.py          # Pydantic request/response models
│   ├── requirements.txt
│   └── Dockerfile
│
├── samples/
│   ├── market_data.yaml    # Example market environment file
│   └── portfolio.csv       # Example derivatives portfolio
│
└── README.md
```

---

## 1. Market Data YAML Schema

The market data file is the complete market environment. It is uploaded by the user from the browser and POSTed as raw text to the API. The loader converts it into a registry of named QuantLib handles.

### 1.1 Top-Level Structure

```yaml
meta:
  valuation_date: 2026-03-21       # ISO 8601
  calendar: UnitedStates.NYSE      # QuantLib calendar name
  day_count: Actual365Fixed        # QuantLib day count convention
  currency: USD

curves:       # Rate term structures
underlyings:  # Equity spots, dividends, history
vol_surfaces: # Implied vol grids or parametric surfaces
futures:      # Futures contracts by underlying
```

### 1.2 Rate Curves

Each named curve becomes a `ql.YieldTermStructureHandle`. Nodes may be expressed as tenors (`1W`, `3M`, `1Y`, `10Y`) or as explicit ISO dates.

```yaml
curves:

  USD.OIS:
    type: zero                     # zero | discount | par
    interpolation: LogLinearDiscount  # LogLinearDiscount | CubicSpline | Linear
    day_count: Actual360
    compounding: Continuous        # Continuous | Annual | SemiAnnual
    nodes:
      - { tenor: 1W,  rate: 0.0428 }
      - { tenor: 1M,  rate: 0.0432 }
      - { tenor: 3M,  rate: 0.0441 }
      - { tenor: 6M,  rate: 0.0448 }
      - { tenor: 1Y,  rate: 0.0453 }
      - { tenor: 2Y,  rate: 0.0441 }
      - { tenor: 5Y,  rate: 0.0418 }
      - { tenor: 10Y, rate: 0.0435 }
      - { tenor: 30Y, rate: 0.0461 }

  USD.PROJECTION:
    type: zero
    interpolation: CubicSpline
    day_count: Actual360
    compounding: Continuous
    nodes:
      - { tenor: 1M,  rate: 0.0445 }
      - { tenor: 3M,  rate: 0.0451 }
      - { tenor: 1Y,  rate: 0.0461 }
      - { tenor: 5Y,  rate: 0.0422 }
      - { tenor: 10Y, rate: 0.0438 }
```

### 1.3 Equity Underlyings

Each underlying becomes a `ql.SimpleQuote` spot handle plus a `ql.DividendSchedule` or dividend yield curve.

```yaml
underlyings:

  SPX:
    spot: 5482.87
    currency: USD
    discount_curve: USD.OIS        # references a named curve above
    borrow_rate: 0.0015            # continuous repo / securities lending spread

    dividends:
      type: fixed_cash             # fixed_cash | proportional | yield_curve
      schedule:
        - { ex_date: 2026-06-13, amount: 18.50 }
        - { ex_date: 2026-09-19, amount: 18.50 }
        - { ex_date: 2026-12-18, amount: 18.75 }
        - { ex_date: 2027-03-19, amount: 19.00 }

    history:
      source: inline               # inline | file
      prices:
        - { date: 2026-03-20, close: 5471.23, volume: 3241800000 }
        - { date: 2026-03-19, close: 5489.01, volume: 2988400000 }
        # ... additional rows
      # If source: file, supply path instead:
      # path: ./history/SPX.csv

  QQQ:
    spot: 472.33
    currency: USD
    discount_curve: USD.OIS
    borrow_rate: 0.0008
    dividends:
      type: yield_curve
      nodes:
        - { tenor: 3M, yield: 0.0058 }
        - { tenor: 6M, yield: 0.0061 }
        - { tenor: 1Y, yield: 0.0063 }
        - { tenor: 2Y, yield: 0.0065 }
    history:
      source: file
      path: ./history/QQQ.csv
```

### 1.4 Vol Surfaces

Each surface becomes a `ql.BlackVolTermStructureHandle`. Supports grid-based (Black variance) and parametric (SABR) surfaces.

```yaml
vol_surfaces:

  SPX.EQUITY:
    underlying: SPX
    type: black_variance           # black_variance | local_vol | sabr | heston
    interpolation: Bicubic         # Bicubic | Bilinear
    extrapolation:
      strike: Flat                 # Flat | Linear
      time: Flat
    day_count: Actual365Fixed
    strike_type: absolute          # absolute | delta | log_moneyness

    expiries:
      - 2026-04-17
      - 2026-05-15
      - 2026-06-20
      - 2026-09-19
      - 2026-12-18
      - 2027-03-19

    strikes: [4500, 4750, 4900, 5000, 5100, 5250, 5500, 5750, 6000]

    # Matrix: rows = expiries, cols = strikes. Values are implied vols (decimals).
    vols:
      - [0.2480, 0.2210, 0.2050, 0.1940, 0.1870, 0.1820, 0.1910, 0.2080, 0.2240]
      - [0.2350, 0.2090, 0.1950, 0.1860, 0.1800, 0.1770, 0.1850, 0.2010, 0.2160]
      - [0.2240, 0.2000, 0.1880, 0.1800, 0.1750, 0.1730, 0.1800, 0.1950, 0.2090]
      - [0.2180, 0.1960, 0.1850, 0.1780, 0.1740, 0.1720, 0.1790, 0.1920, 0.2050]
      - [0.2120, 0.1920, 0.1820, 0.1760, 0.1720, 0.1710, 0.1780, 0.1900, 0.2020]
      - [0.2080, 0.1900, 0.1810, 0.1750, 0.1720, 0.1710, 0.1770, 0.1890, 0.2000]

  SPX.SABR:
    underlying: SPX
    type: sabr
    day_count: Actual365Fixed
    beta: 0.5                      # fixed beta
    expiries:
      - 2026-04-17
      - 2026-06-20
      - 2026-09-19
    params:
      - { expiry: 2026-04-17, alpha: 0.3241, rho: -0.6823, nu: 0.4102 }
      - { expiry: 2026-06-20, alpha: 0.3108, rho: -0.6541, nu: 0.3988 }
      - { expiry: 2026-09-19, alpha: 0.2994, rho: -0.6312, nu: 0.3871 }
```

### 1.5 Futures Contracts

Each contract becomes a named `ql.SimpleQuote` price handle. The futures section also carries multiplier and tick size for replication calculations.

```yaml
futures:

  ES:
    underlying: ES                 # references underlyings section
    exchange: CME
    multiplier: 50
    tick_size: 0.25
    contracts:
      - { code: ESM26, expiry: 2026-06-20, price: 5491.25, open_interest: 2341820 }
      - { code: ESU26, expiry: 2026-09-19, price: 5503.50, open_interest: 412300 }
      - { code: ESZ26, expiry: 2026-12-18, price: 5518.75, open_interest: 98400 }

  NQ:
    underlying: QQQ
    exchange: CME
    multiplier: 20
    tick_size: 0.25
    contracts:
      - { code: NQM26, expiry: 2026-06-20, price: 19482.50, open_interest: 412000 }
      - { code: NQU26, expiry: 2026-09-19, price: 19541.00, open_interest: 88200 }

  VX:
    underlying: VIX
    exchange: CBOE
    multiplier: 1000
    tick_size: 0.05
    contracts:
      - { code: VXJ26, expiry: 2026-04-15, price: 18.45, open_interest: 241800 }
      - { code: VXK26, expiry: 2026-05-20, price: 19.10, open_interest: 198300 }
      - { code: VXM26, expiry: 2026-06-17, price: 19.62, open_interest: 144100 }
```

---

## 2. Portfolio File Schema

Uploaded separately from market data. Supported formats: CSV, JSON.

### Required Fields

| Field | Type | Description |
|-------|------|-------------|
| `instrument_id` | string | Unique identifier e.g. `SPX_C_5100_Apr26` |
| `type` | string | `call` \| `put` \| `future` \| `barrier` \| `asian` \| `american` |
| `underlying` | string | Must match a key in `underlyings` section of market YAML |
| `expiry` | date | `YYYY-MM-DD` |
| `quantity` | number | Positive = long, negative = short |

### Optional Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `strike` | number | — | Option strike (required for options) |
| `multiplier` | number | 100 | Contract multiplier |
| `cost_basis` | number | 0 | Entry price per unit for P&L |
| `barrier` | number | — | Barrier level (barrier options) |
| `barrier_type` | string | — | `down-and-out` \| `down-and-in` \| `up-and-out` \| `up-and-in` |
| `averaging_type` | string | — | `arithmetic` \| `geometric` (Asian options) |
| `exercise_type` | string | `european` | `european` \| `american` \| `bermudan` |
| `vol_surface` | string | auto | Override which vol surface to use |
| `discount_curve` | string | auto | Override which curve to use |
| `pricing_method` | string | auto | `analytic` \| `mc` \| `pde` \| `binomial` |
| `mc_paths` | integer | 100000 | Monte Carlo path count |

### CSV Example

```csv
instrument_id,type,underlying,strike,expiry,quantity,multiplier,cost_basis
SPX_C_5100_Apr26,call,SPX,5100,2026-04-17,10,100,45.20
SPX_P_4900_Apr26,put,SPX,4900,2026-04-17,10,100,38.70
SPX_BARRIER_1,barrier,SPX,5100,2026-09-19,5,100,87.00
QQQ_C_480_Jun26,call,QQQ,480,2026-06-20,20,100,8.40
ESM26_LONG,future,ES,,2026-06-20,2,50,5050.00
```

### JSON Example

```json
[
  {
    "instrument_id": "SPX_BARRIER_1",
    "type": "barrier",
    "barrier_type": "down-and-out",
    "underlying": "SPX",
    "strike": 5100,
    "barrier": 4800,
    "expiry": "2026-09-19",
    "quantity": 5,
    "multiplier": 100,
    "cost_basis": 87.00,
    "pricing_method": "mc",
    "mc_paths": 100000
  }
]
```

---

## 3. Backend — `market_loader.py`

**Responsibility:** Parse and validate the market YAML file, construct a fully-populated `MarketEnvironment` object containing named QuantLib handles.

### MarketEnvironment Interface

```python
class MarketEnvironment:
    valuation_date: ql.Date
    calendar: ql.Calendar
    day_count: ql.DayCounter

    curves: dict[str, ql.YieldTermStructureHandle]
    spots: dict[str, ql.SimpleQuote]
    spot_handles: dict[str, ql.QuoteHandle]
    dividends: dict[str, ql.DividendSchedule | ql.YieldTermStructureHandle]
    borrow_rates: dict[str, float]
    vol_surfaces: dict[str, ql.BlackVolTermStructureHandle]
    futures: dict[str, dict[str, ql.SimpleQuote]]   # futures[underlying][code]
    history: dict[str, pd.DataFrame]                # date-indexed OHLCV

    @classmethod
    def from_yaml(cls, yaml_text: str) -> "MarketEnvironment": ...

    def spot(self, underlying: str) -> ql.QuoteHandle: ...
    def discount_curve(self, underlying: str) -> ql.YieldTermStructureHandle: ...
    def vol_surface(self, underlying: str, surface_name: str | None = None) -> ql.BlackVolTermStructureHandle: ...
    def dividend_yield(self, underlying: str) -> ql.YieldTermStructureHandle: ...
    def nearest_future(self, underlying: str, expiry: ql.Date) -> ql.SimpleQuote: ...
```

### Implementation Requirements

- Use `pyyaml` for parsing
- Use `pydantic` v2 models for schema validation — all fields validated before any QuantLib object is constructed
- Tenor strings (`1W`, `3M`, `1Y`) must be converted to `ql.Date` via `ql.Period` and the environment calendar
- Curves: build `ql.ZeroCurve` or `ql.DiscountCurve`, wrap in `ql.RelinkableYieldTermStructureHandle`
- Vol surfaces: build `ql.BlackVarianceSurface` with `ql.Matrix` of variances (vol² × time), wrap in `ql.BlackVolTermStructureHandle`
- SABR surfaces: build per-expiry `ql.SabrSmileSection` objects
- Fixed cash dividends: build `ql.FixedDividend` list
- Dividend yield curve: build `ql.ZeroCurve` from yield nodes
- History: parse into `pd.DataFrame` with `DatetimeIndex`, compute rolling realized vol columns (21d, 63d, 252d)
- Raise `MarketDataValidationError` (custom exception) with field-level messages on any validation failure
- QuantLib global evaluation date must be set: `ql.Settings.instance().evaluationDate = env.valuation_date`

### Error Handling

All errors must be caught and returned as structured JSON — never allow QuantLib exceptions to surface as 500s. Common failure modes to handle explicitly:

- Vol surface matrix dimensions don't match expiries × strikes
- Curve nodes not monotonically increasing in tenor
- Referenced curve name not found in `curves` section
- Expiry date before valuation date
- Vol value outside plausible range (0.01 to 5.0)

---

## 4. Backend — `pricing_engine.py`

**Responsibility:** Given a `MarketEnvironment` and a list of parsed position dicts, price each instrument and return unit price + Greeks.

### Supported Instrument Types

| Type | Pricing Method | QuantLib Engine |
|------|---------------|-----------------|
| `call` / `put` (European) | Analytic | `ql.AnalyticEuropeanEngine` |
| `call` / `put` (American) | Binomial | `ql.BinomialVanillaEngine` (CRR, 200 steps) |
| `barrier` | Monte Carlo | `ql.MCBarrierEngine` |
| `asian` (arithmetic) | Monte Carlo | `ql.MCDiscreteAsianEngine` |
| `asian` (geometric) | Analytic | `ql.AnalyticContinuousGeometricAsianEngine` |
| `lookback` | Monte Carlo | `ql.MCLookbackEngine` |
| `future` | Cost of carry | Forward price formula |

### Greeks Computation

Greeks are computed via finite difference bumping on the QuantLib instrument, **not** analytically, so the same code path works for all instrument types:

```python
def compute_greeks(instrument, quote, vol_quote, rate_curve, bump_sizes):
    # delta: bump spot ±1%
    # gamma: second derivative of delta
    # vega:  bump vol ±1%
    # theta: bump evaluation date +1 day
    # rho:   bump rate curve ±1bp
```

### Return Schema (per position)

```python
class PositionResult(BaseModel):
    instrument_id: str
    unit_price: float
    position_value: float          # unit_price × quantity × multiplier
    delta: float                   # unit greek
    gamma: float
    vega: float
    theta: float
    rho: float
    pos_delta: float               # delta × quantity × multiplier
    pos_gamma: float
    pos_vega: float
    pos_theta: float
    implied_vol: float | None      # from surface at (strike, expiry)
    model: str                     # which engine was used
    pricing_error: str | None      # null if successful
```

---

## 5. Backend — `analytics.py`

**Responsibility:** Aggregate position results and compute portfolio-level analytics.

### Functions Required

```python
def aggregate_by_underlying(results: list[PositionResult]) -> dict[str, AggregatedGreeks]:
    """Net Greeks and P&L grouped by underlying."""

def compute_payoff_grid(
    positions: list[Position],
    env: MarketEnvironment,
    spot_range_pct: float = 0.30,
    n_points: int = 100
) -> dict[str, PayoffSeries]:
    """Payoff at expiry across spot range, per underlying."""

def compute_scenario_grid(
    positions: list[Position],
    env: MarketEnvironment,
    spot_shocks: list[float],      # e.g. [-0.2, -0.1, 0, 0.1, 0.2]
    vol_shocks: list[float],       # e.g. [-0.05, 0, 0.05, 0.10]
) -> ScenarioGrid:
    """P&L matrix for spot × vol shock combinations."""

def compute_realized_vol(
    history: pd.DataFrame,
    windows: list[int] = [21, 63, 252]
) -> dict[str, float]:
    """Annualized realized vol over specified lookback windows."""

def var_historical(
    history: pd.DataFrame,
    confidence: float = 0.99,
    horizon_days: int = 1
) -> float:
    """Historical VaR at given confidence level."""
```

---

## 6. Backend — `replication.py`

**Responsibility:** Compute futures delta hedge schedules for option portfolios.

### Functions Required

```python
def compute_hedge_schedule(
    results: list[PositionResult],
    env: MarketEnvironment,
    params: ReplicationParams
) -> list[HedgeScheduleEntry]:
    """
    For each underlying with option exposure:
    - Compute net position delta
    - Identify nearest futures contract
    - Calculate contracts needed = net_delta / multiplier
    - Round to nearest integer
    - Compute residual delta and rebalance flag
    - Estimate transaction cost
    """

def simulate_delta_path(
    position: Position,
    env: MarketEnvironment,
    horizon_days: int = 60,
    n_steps: int = 120,
    rebalance_tolerance: float = 0.05,
    seed: int | None = None
) -> DeltaPathSimulation:
    """
    GBM simulation of underlying path.
    Recompute delta at each step via QuantLib.
    Record rebalance events when delta drifts beyond tolerance.
    Return path, delta series, rebalance times, hedge P&L.
    """
```

### HedgeScheduleEntry Schema

```python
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
    action: str                    # e.g. "BUY 3 ESM26 @ 5491.25"
```

---

## 7. Backend — `schemas.py`

Pydantic v2 models for all API request/response contracts.

```python
class PriceRequest(BaseModel):
    market_yaml: str               # raw YAML text
    positions: list[dict]          # parsed from CSV/JSON on frontend
    replication_params: ReplicationParams | None = None

class ReplicationParams(BaseModel):
    tolerance: float = 0.05
    futures_multiplier: float = 50.0
    transaction_cost_per_contract: float = 2.50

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
```

---

## 8. Backend — `main.py`

FastAPI application.

### Routes

```
POST /validate-market
    Body:  { market_yaml: string }
    Returns: ValidateMarketResponse
    — Validates YAML and returns what was parsed. No pricing.

POST /price
    Body:  PriceRequest
    Returns: PriceResponse
    — Full pricing run: market load → price all positions → Greeks → replication

POST /scenarios
    Body:  { market_yaml, positions, spot_shocks, vol_shocks }
    Returns: ScenarioGrid
    — Scenario P&L matrix only

GET /health
    Returns: { status: "ok", quantlib_version: string }
```

### Middleware Requirements

- CORS: allow the Cloudflare Pages domain (configure via env var `ALLOWED_ORIGIN`)
- Request size limit: 10MB (to accommodate large vol surfaces and history)
- Request timeout: 60 seconds (Monte Carlo can be slow)
- Structured JSON logging on all requests
- Global exception handler: catch all exceptions, return `{ error: message, detail: ... }` — never expose raw tracebacks

---

## 9. Dockerfile

```dockerfile
FROM python:3.11-slim

# QuantLib requires build tools
RUN apt-get update && apt-get install -y \
    build-essential \
    libquantlib0-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### requirements.txt

```
fastapi>=0.110.0
uvicorn>=0.29.0
pydantic>=2.6.0
pyyaml>=6.0
ruamel.yaml>=0.18.0
QuantLib>=1.33
numpy>=1.26.0
scipy>=1.12.0
pandas>=2.2.0
python-multipart>=0.0.9
```

---

## 10. Frontend Updates Required

The existing `index.html` needs the following additions:

### 10.1 Second File Drop Zone

Add a YAML market data drop zone alongside the portfolio drop zone on the Upload tab. Display parsed summary after successful validation (underlyings found, curves found, vol surfaces found).

### 10.2 API Integration

Replace the client-side Black-Scholes engine with `fetch()` calls to the backend:

```javascript
async function runAnalytics() {
  const response = await fetch(`${API_BASE_URL}/price`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      market_yaml: marketYamlText,       // raw string from FileReader
      positions: portfolio,              // array parsed from CSV/JSON
      replication_params: {
        tolerance: 0.05,
        futures_multiplier: 50,
        transaction_cost_per_contract: 2.50
      }
    })
  });
  const data = await response.json();
  renderAnalytics(data);
}
```

`API_BASE_URL` should be configurable via a constant at the top of the script, defaulting to `http://localhost:8000` for local development and set to the production URL for Cloudflare deployment.

### 10.3 Market Data Validate-on-Drop

When the YAML file is dropped, immediately call `POST /validate-market` and display the validation summary (or errors) before the user runs full analytics. This gives fast feedback on malformed market files.

### 10.4 Vol Surface Visualization

Add a heatmap to the Analytics tab showing the implied vol surface for the selected underlying. X-axis = strikes, Y-axis = expiries, color = implied vol. Draw using the `<canvas>` element already present.

---

## 11. Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `ALLOWED_ORIGIN` | Cloudflare Pages URL for CORS | `http://localhost:5500` |
| `MAX_MC_PATHS` | Cap on Monte Carlo paths per request | `500000` |
| `REQUEST_TIMEOUT_SECONDS` | FastAPI request timeout | `60` |
| `LOG_LEVEL` | Logging verbosity | `INFO` |

---

## 12. Deployment

### Frontend — Cloudflare Pages

```bash
cd frontend
npx wrangler pages deploy . --project-name delta-analytics
```

Or connect GitHub repo at https://pages.cloudflare.com and point build output to `frontend/`.

No build step required — static files only.

### Backend — Railway (recommended for simplicity)

```bash
cd backend
railway login
railway init
railway up
```

Set environment variables in Railway dashboard. The service URL becomes `ALLOWED_ORIGIN` on the frontend.

### Backend — Docker (any host)

```bash
cd backend
docker build -t delta-backend .
docker run -p 8000:8000 \
  -e ALLOWED_ORIGIN=https://delta-analytics.pages.dev \
  delta-backend
```

---

## 13. Build Order

Implement in this sequence — each step depends on the previous:

1. `schemas.py` — define all Pydantic models first, no dependencies
2. `market_loader.py` — implement YAML parsing and QuantLib object construction, write unit tests against `samples/market_data.yaml`
3. `pricing_engine.py` — implement instrument pricing consuming `MarketEnvironment`
4. `analytics.py` — implement aggregation and scenario functions
5. `replication.py` — implement hedge schedule and simulation
6. `main.py` — wire FastAPI routes, add middleware
7. `Dockerfile` — containerize and verify QuantLib builds correctly
8. Frontend updates — add YAML drop zone, wire API calls, add vol surface heatmap

---

## 14. Testing Checklist

- [ ] `market_loader.py` correctly constructs `ZeroCurve` from tenor nodes
- [ ] `market_loader.py` correctly constructs `BlackVarianceSurface` from vol grid
- [ ] European call price matches Black-Scholes closed form to 4 decimal places
- [ ] Delta of deep ITM call is approximately 1.0
- [ ] Delta of deep OTM put is approximately 0.0
- [ ] Barrier option price is less than equivalent vanilla
- [ ] Hedge schedule contracts × multiplier approximately equals net position delta
- [ ] CORS headers present on all API responses
- [ ] Malformed YAML returns 422 with field-level error messages
- [ ] Request with missing required position fields returns 422
- [ ] `/health` returns 200 with QuantLib version

---

*End of specification.*