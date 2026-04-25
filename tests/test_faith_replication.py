"""Faith manual replication tests (Gate B).

Loads JSON fixtures from tests/fixtures/faith/ and asserts the agent
reproduces the specified expected outputs. Two fixture patterns are
supported: explicit OHLCV bars with expected per-bar N values, and
parameterised price patterns (flat-then-breakout, controlled-N) with
expected parent orders.

When the actual Faith manual is available, additional fixtures can be
dropped into tests/fixtures/faith/ in the same JSON format and the
runner will discover and execute them automatically.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from turtles.agent.sizing import compute_n
from turtles.agent.turtle_agent import TurtleAgent, AgentConfig


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "faith"


def _load_fixture(path: Path) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def _bars_from_fixture(fx: Dict[str, Any]) -> pd.DataFrame:
    if "bars" in fx:
        records = fx["bars"]
        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        return df[["open", "high", "low", "close", "volume"]]
    pattern = fx.get("bars_pattern")
    if pattern in ("flat_then_breakout", "flat_then_breakdown"):
        return _build_flat_then_step(fx, going_up=(pattern == "flat_then_breakout"))
    if pattern == "controlled_n_then_breakout_then_stop":
        return _build_controlled_n_breakout_stop(fx)
    raise ValueError(f"unknown fixture pattern in {fx.get('name')!r}")


def _build_flat_then_step(fx: Dict[str, Any], going_up: bool) -> pd.DataFrame:
    flat_price = float(fx["flat_price"])
    flat_bars = int(fx["flat_bars"])
    breakout_close = float(fx["breakout_close"])
    tail_bars = int(fx.get("tail_bars", 5))

    n_total = flat_bars + 1 + tail_bars
    closes = np.full(n_total, flat_price)
    closes[flat_bars] = breakout_close
    closes[flat_bars + 1:] = breakout_close

    opens = np.r_[closes[0], closes[:-1]]
    half_range = flat_price * 0.005
    highs = np.maximum(opens, closes) + half_range
    lows = np.minimum(opens, closes) - half_range
    volume = np.full(n_total, 1_000_000.0)

    idx = pd.date_range("2020-01-01", periods=n_total, freq="B")
    return pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": closes,
        "volume": volume,
    }, index=idx)


def _build_controlled_n_breakout_stop(fx: Dict[str, Any]) -> pd.DataFrame:
    """20 warmup bars where TR = 1.0 each, then breakout at 102, then a
    low at 99 that pierces the 100 stop level (entry 102 - 2*N(1) = 100)."""
    n_warmup = 20
    base_price = 100.0

    closes, opens, highs, lows = [], [], [], []
    for i in range(n_warmup):
        c = base_price + i * 0.01
        closes.append(c); opens.append(c); highs.append(c + 0.5); lows.append(c - 0.5)

    closes.append(102.0); opens.append(101.5); highs.append(102.5); lows.append(101.5)
    closes.append(99.0);  opens.append(101.0); highs.append(101.5); lows.append(99.0)
    for _ in range(3):
        closes.append(99.0); opens.append(99.0); highs.append(99.5); lows.append(98.5)

    n_total = len(closes)
    idx = pd.date_range("2020-01-01", periods=n_total, freq="B")
    return pd.DataFrame({
        "open": np.array(opens), "high": np.array(highs),
        "low": np.array(lows), "close": np.array(closes),
        "volume": np.full(n_total, 1_000_000.0),
    }, index=idx)


def _config_from_fixture(fx: Dict[str, Any]) -> AgentConfig:
    overrides = fx.get("agent_config", {})
    if "systems" in overrides:
        overrides = {**overrides, "systems": tuple(overrides["systems"])}
    return AgentConfig(**overrides)


ALL_FIXTURES = sorted(FIXTURE_DIR.glob("*.json"))


@pytest.mark.parametrize("fx_path", ALL_FIXTURES, ids=lambda p: p.stem)
def test_faith_fixture(fx_path: Path):
    fx = _load_fixture(fx_path)
    bars = _bars_from_fixture(fx)
    cfg = _config_from_fixture(fx)

    if "expected_n" in fx:
        n = compute_n(bars, lookback=cfg.atr_lookback, method=cfg.atr_method)
        expected = fx["expected_n"]
        tol = float(fx.get("tolerance_n", 1e-9))
        for i, (got, exp) in enumerate(zip(n.values, expected)):
            if exp is None:
                assert np.isnan(got), f"bar {i}: expected NaN, got {got}"
            else:
                assert not np.isnan(got), f"bar {i}: got NaN, expected {exp}"
                assert abs(got - exp) <= tol, (
                    f"bar {i}: N = {got!r} vs expected {exp!r} (tol {tol})"
                )
        return

    if "expected_orders" in fx:
        all_orders = []
        for system in cfg.systems:
            agent = TurtleAgent("FAITH", system, cfg)
            all_orders.extend(agent.run(bars, run_id=fx["name"]))
        all_orders.sort(key=lambda o: o.timestamp)

        idx_for_ts = {ts: i for i, ts in enumerate(bars.index)}
        observed = [{
            "bar_index": idx_for_ts.get(o.timestamp),
            "system": o.system, "side": o.side,
            "reason": o.reason, "unit_index": o.unit_index,
        } for o in all_orders]

        for exp in fx["expected_orders"]:
            matches = [
                o for o in observed
                if o["bar_index"] == exp["bar_index"]
                and o["system"] == exp["system"]
                and o["side"] == exp["side"]
                and o["reason"] == exp["reason"]
                and (exp.get("unit_index") is None or o["unit_index"] == exp["unit_index"])
            ]
            assert matches, f"Expected {exp} not produced. Observed: {observed}"
        return

    pytest.fail(f"fixture {fx['name']} has neither expected_n nor expected_orders")


def test_at_least_one_fixture_loaded():
    assert len(ALL_FIXTURES) > 0, f"No fixtures in {FIXTURE_DIR}"
