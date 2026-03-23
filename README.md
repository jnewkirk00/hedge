# hedge

Full-stack implementation of the DELTA derivatives analytics spec.

- Backend: FastAPI + QuantLib (no persistence)
- Frontend: static SPA in `frontend/index.html`

## Development

Install dependencies:

```bash
poetry install
```

Run the backend:

```bash
poetry run uvicorn hedge.main:app --reload
```

Frontend:

- Open `frontend/index.html` with a static file server.
- The backend CORS defaults allow `http://localhost:5500` and `http://127.0.0.1:5500`.

Run tests:

```bash
poetry run pytest
```

## Environment variables

- `ALLOWED_ORIGIN`
  - Comma-separated allowed origins for CORS.
  - Default: `http://localhost:5500,http://127.0.0.1:5500`
- `REQUEST_TIMEOUT_SECONDS`
  - Default: `60`
- `MAX_REQUEST_BYTES`
  - Default: `10485760` (10MB)
- `LOG_LEVEL`
  - Default: `INFO`

## Docker (spec)

This repo includes a `Dockerfile` and `requirements.txt` for spec-compatible container builds.

Build:

```bash
docker build -t delta-backend .
```

Run:

```bash
docker run -p 8000:8000 \
  -e ALLOWED_ORIGIN=http://localhost:5500 \
  delta-backend
```

## Implemented modules

- **`src/hedge/schemas.py`**: Pydantic v2 API models.
- **`src/hedge/market_loader.py`**: YAML market loader and `MarketEnvironment`.
- **`src/hedge/pricing_engine.py`**: QuantLib pricing and finite-difference Greeks.
- **`src/hedge/analytics.py`**: aggregation, payoff grids, scenarios, realized vol, VaR.
- **`src/hedge/replication.py`**: hedge schedule + delta path simulation.
- **`src/hedge/main.py`**: FastAPI routes (`/validate-market`, `/price`, `/scenarios`, `/health`).
