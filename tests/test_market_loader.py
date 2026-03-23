from __future__ import annotations

from pathlib import Path

import pytest

from hedge.market_loader import MarketEnvironment
from hedge.schemas import Strategy
from pydantic import TypeAdapter


def test_market_loader_constructs_curves_and_surfaces():
    yaml_text = Path("samples/market_data.yaml").read_text(encoding="utf-8")
    env = MarketEnvironment.from_yaml(yaml_text)

    assert env.valuation_date is not None
    assert "USD.OIS" in env.curves
    assert "SPX" in env.spots
    assert "SPX.EQUITY" in env.vol_surfaces


def test_market_loader_history_has_realized_vol_columns():
    yaml_text = Path("samples/market_data.yaml").read_text(encoding="utf-8")
    env = MarketEnvironment.from_yaml(yaml_text)

    df = env.history["SPX"]
    assert "rv_21d" in df.columns
    assert "rv_63d" in df.columns
    assert "rv_252d" in df.columns


def test_strategy_sample_parses():
    raw = Path("samples/strategies.json").read_text(encoding="utf-8")
    strategies = TypeAdapter(list[Strategy]).validate_json(raw)
    assert strategies
    assert strategies[0].strategy_id
    assert strategies[0].legs
