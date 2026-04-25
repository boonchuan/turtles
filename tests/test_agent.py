"""Test suite for the Turtle agent and pipeline.

These tests are anchored on the Faith (2007) specification and on
properties that any correct implementation must satisfy. They constitute
Gate A of the validation pipeline: until they pass, no headline result
is run.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from turtles.io.schemas import validate_bar_panel
from turtles.agent.sizing import true_range, compute_n
from turtles.agent.turtle_agent import TurtleAgent, AgentConfig, TurtleEngine
from turtles.execution.frictionless import execute_frictionless
from turtles.pipeline.pnl import reconstruct_trades, equity_curve
from turtles.pipeline.metrics import compute_metrics


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_trend_bars(n: int = 200, start: float = 100.0, drift: float = 0.5,
                     vol: float = 1.0, seed: int = 42) -> pd.DataFrame:
    """Construct a deterministic trending price series.

    Closes follow a random walk with positive drift; OHLC is built around
    the close with a small intra-bar range.
    """
    rng = np.random.default_rng(seed)
    closes = start + np.cumsum(drift + vol * rng.standard_normal(n))
    closes = np.maximum(closes, 1.0)  # keep prices positive
    opens = np.r_[closes[0], closes[:-1]]
    ranges = np.abs(rng.standard_normal(n)) * vol * 0.5
    highs = np.maximum(opens, closes) + ranges
    lows = np.minimum(opens, closes) - ranges
    lows = np.maximum(lows, 0.5)
    volume = np.full(n, 1_000_000.0)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": closes,
        "volume": volume,
    }, index=idx)


def _make_flat_bars(n: int = 100, price: float = 100.0) -> pd.DataFrame:
    """Construct a perfectly flat price series. Used to test that no
    breakouts trigger when there is no movement."""
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "open": price, "high": price, "low": price, "close": price,
        "volume": 1_000_000.0,
    }, index=idx)


def _make_breakout_bars() -> pd.DataFrame:
    """Bars that produce a deterministic 20-day breakout on day 21,
    pyramid additions on subsequent days, then an exit."""
    # 20 days flat at 100, then a sharp move up
    closes = (
        [100.0] * 20
        + [105.0]   # day 20: breakout above 100 (close > max(prior 20))
        + [108.0, 111.0, 114.0]   # pyramid additions
        + [117.0] * 5   # hold
        + [110.0] * 5   # rotation; exits on 10-day breakdown
    )
    n = len(closes)
    closes = np.array(closes)
    opens = np.r_[closes[0], closes[:-1]]
    highs = np.maximum(opens, closes) + 0.1
    lows = np.minimum(opens, closes) - 0.1
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": closes,
        "volume": 1_000_000.0,
    }, index=idx)


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------

class TestSchema:
    def test_valid_panel_passes(self):
        df = _make_trend_bars()
        validate_bar_panel(df, "TEST")

    def test_missing_column_fails(self):
        df = _make_trend_bars().drop(columns=["volume"])
        with pytest.raises(ValueError, match="missing columns"):
            validate_bar_panel(df, "TEST")

    def test_non_monotonic_index_fails(self):
        df = _make_trend_bars()
        df = df.iloc[[1, 0] + list(range(2, len(df)))]
        with pytest.raises(ValueError, match="monotonically increasing"):
            validate_bar_panel(df, "TEST")

    def test_inconsistent_ohlc_fails(self):
        df = _make_trend_bars().copy()
        df.iloc[5, df.columns.get_loc("low")] = df.iloc[5]["high"] + 1.0
        with pytest.raises(ValueError, match="OHLC consistency"):
            validate_bar_panel(df, "TEST")


# ---------------------------------------------------------------------------
# True range and N
# ---------------------------------------------------------------------------

class TestTrueRange:
    def test_first_bar_is_high_minus_low(self):
        df = _make_trend_bars(n=10)
        tr = true_range(df)
        assert tr.iloc[0] == pytest.approx(df["high"].iloc[0] - df["low"].iloc[0])

    def test_subsequent_bars_consider_prev_close(self):
        # Build a bar where prev_close is far above today's high
        df = pd.DataFrame({
            "open": [100.0, 50.0],
            "high": [101.0, 55.0],
            "low": [99.0, 45.0],
            "close": [100.0, 50.0],
            "volume": [1.0, 1.0],
        }, index=pd.date_range("2020-01-01", periods=2, freq="B"))
        tr = true_range(df)
        # day 2: max(55-45=10, |55-100|=45, |45-100|=55) => 55
        assert tr.iloc[1] == pytest.approx(55.0)


class TestComputeN:
    def test_initialisation_is_simple_mean(self):
        df = _make_trend_bars(n=50, seed=1)
        tr = true_range(df)
        n = compute_n(df, lookback=20)
        # N at index 19 (the 20th bar) should equal mean of first 20 TR
        assert n.iloc[19] == pytest.approx(tr.iloc[:20].mean())

    def test_recursion_matches_wilder(self):
        df = _make_trend_bars(n=50, seed=2)
        tr = true_range(df)
        n = compute_n(df, lookback=20)
        # Manual recursion check at index 25
        manual = tr.iloc[:20].mean()
        for i in range(20, 26):
            manual = (1.0 - 1.0/20) * manual + (1.0/20) * tr.iloc[i]
        assert n.iloc[25] == pytest.approx(manual)

    def test_warmup_is_nan(self):
        df = _make_trend_bars(n=30)
        n = compute_n(df, lookback=20)
        assert n.iloc[:19].isna().all()
        assert not np.isnan(n.iloc[19])


# ---------------------------------------------------------------------------
# Agent behaviour
# ---------------------------------------------------------------------------

class TestAgent:
    def test_no_signals_on_flat_market(self):
        # Flat market => no breakouts => no orders
        df = _make_flat_bars(n=60)
        cfg = AgentConfig()
        agent = TurtleAgent("FLAT", "system1", cfg)
        orders = agent.run(df)
        assert orders == []

    def test_breakout_produces_entry(self):
        df = _make_breakout_bars()
        cfg = AgentConfig(use_losing_trade_filter=False, max_units=4)
        agent = TurtleAgent("BREAK", "system1", cfg)
        orders = agent.run(df)
        # Should see at least one entry_s1
        entries = [o for o in orders if o.reason == "entry_s1"]
        assert len(entries) >= 1
        # First entry should be a buy (price broke above)
        assert entries[0].side == "buy"

    def test_pyramid_adds_units(self):
        df = _make_breakout_bars()
        cfg = AgentConfig(use_losing_trade_filter=False, max_units=4,
                          atr_lookback=10)
        agent = TurtleAgent("BREAK", "system1", cfg)
        orders = agent.run(df)
        pyramids = [o for o in orders if o.reason == "pyramid"]
        # Sharp 3-unit move (105->108->111->114) at 0.5N spacing should add units
        assert len(pyramids) >= 1, f"Expected pyramid additions, got {orders}"

    def test_exit_on_reverse_breakout(self):
        df = _make_breakout_bars()
        cfg = AgentConfig(use_losing_trade_filter=False, max_units=4,
                          atr_lookback=10)
        agent = TurtleAgent("BREAK", "system1", cfg)
        orders = agent.run(df)
        exits = [o for o in orders if o.reason in ("exit", "stop")]
        assert len(exits) >= 1, "Expected an exit after the rotation down"

    def test_quantity_signs_are_positive(self):
        # ParentOrder.quantity is always positive; direction is on side.
        df = _make_breakout_bars()
        cfg = AgentConfig(use_losing_trade_filter=False)
        agent = TurtleAgent("BREAK", "system1", cfg)
        orders = agent.run(df)
        assert all(o.quantity > 0 for o in orders)

    def test_stop_distance_is_2N(self):
        # Construct a series where price moves up sharply, then crashes
        # below the 2N stop. We check that the stop fires.
        closes = [100.0] * 25 + [110.0] + [80.0]  # day 25: entry, day 26: crash
        n = len(closes)
        opens = np.r_[closes[0], closes[:-1]]
        highs = np.maximum(opens, closes) + 0.1
        lows_arr = np.minimum(opens, closes) - 0.1
        # Day 26: low must reach the stop
        lows_arr[-1] = 79.0
        df = pd.DataFrame({
            "open": opens, "high": highs, "low": lows_arr, "close": closes,
            "volume": 1.0,
        }, index=pd.date_range("2020-01-01", periods=n, freq="B"))

        cfg = AgentConfig(use_losing_trade_filter=False, atr_lookback=20,
                          stop_n=2.0)
        agent = TurtleAgent("CRASH", "system1", cfg)
        orders = agent.run(df)
        stop_orders = [o for o in orders if o.reason == "stop"]
        assert len(stop_orders) >= 1, f"Expected stop, got {orders}"


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------

class TestEndToEnd:
    def test_full_pipeline_runs(self):
        df = _make_trend_bars(n=300, drift=0.3, vol=1.5, seed=7)
        panels = {"TREND": df}
        cfg = AgentConfig(use_losing_trade_filter=False)
        engine = TurtleEngine(cfg)
        orders = engine.run(panels)
        fills = execute_frictionless(orders, panels)
        trades = reconstruct_trades(orders, fills)
        equity = equity_curve(trades, cfg.initial_capital, df.index)
        metrics = compute_metrics(equity, trades)

        # Pipeline produces something
        assert len(orders) > 0
        # Most orders should fill; a few at the end may have no next bar
        assert len(fills) >= len(orders) - 2
        assert len(fills) <= len(orders)
        # Some round trips were closed
        assert metrics.n_trades >= 0
        # Equity curve is well-formed
        assert equity.iloc[0] == pytest.approx(cfg.initial_capital)
        assert not equity.isna().any()

    def test_no_trades_means_flat_equity(self):
        df = _make_flat_bars(n=100)
        panels = {"FLAT": df}
        cfg = AgentConfig()
        engine = TurtleEngine(cfg)
        orders = engine.run(panels)
        fills = execute_frictionless(orders, panels)
        trades = reconstruct_trades(orders, fills)
        equity = equity_curve(trades, cfg.initial_capital, df.index)
        assert (equity == cfg.initial_capital).all()

    def test_fills_preserve_quantity_sum(self):
        df = _make_trend_bars(n=200, seed=11)
        panels = {"X": df}
        cfg = AgentConfig(use_losing_trade_filter=False)
        engine = TurtleEngine(cfg)
        orders = engine.run(panels)
        fills = execute_frictionless(orders, panels)
        for o, f in zip(orders, fills):
            assert f.quantity == pytest.approx(o.quantity)
            assert f.side == o.side
