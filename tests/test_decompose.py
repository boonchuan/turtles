"""Tests for the cost decomposition module and Gate E."""

from __future__ import annotations
import pytest
import pandas as pd

from turtles.agent.turtle_agent import TurtleEngine, AgentConfig
from turtles.execution.frictionless import execute_frictionless
from turtles.execution.parametric import (
    ParametricCostConfig, ParametricExecutionConfig,
    execute_parametric, default_cost_config,
)
from turtles.pipeline.pnl import reconstruct_trades
from turtles.pipeline.decompose import (
    CostDecomposition, decompose_fill, decompose_fills, decompose_trades,
    decompose_by, decompose_to_frame, check_decomposition_sum,
)
from tests.test_agent import _make_trend_bars


class TestDecompositionAlgebra:
    def test_addition(self):
        a = CostDecomposition(spread=1.0, impact=2.0, queue=3.0, adverse=4.0)
        b = CostDecomposition(spread=10.0, impact=20.0, queue=30.0, adverse=40.0)
        c = a + b
        assert c.spread == 11.0 and c.impact == 22.0
        assert c.queue == 33.0 and c.adverse == 44.0
        assert c.total == 110.0

    def test_shares_sum_to_one(self):
        d = CostDecomposition(spread=1.0, impact=2.0, queue=3.0, adverse=4.0)
        s = d.shares()
        assert sum(s.values()) == pytest.approx(1.0)

    def test_zero_total_returns_zero_shares(self):
        d = CostDecomposition()
        assert all(v == 0.0 for v in d.shares().values())


class TestAggregation:
    def _setup(self):
        df = _make_trend_bars(n=300, drift=0.3, vol=1.5, seed=31)
        panels = {"X": df}
        cfg = AgentConfig(use_losing_trade_filter=False)
        orders = TurtleEngine(cfg).run(panels)
        cost = default_cost_config()
        cost.symbol_to_asset_class = {"X": "futures_equity"}
        fills = execute_parametric(orders, panels, cost)
        trades = reconstruct_trades(orders, fills)
        return orders, fills, trades, panels

    def test_fill_and_trade_aggregations_match(self):
        orders, fills, trades, _ = self._setup()
        d_fills = decompose_fills(fills)
        d_trades = decompose_trades(trades)
        # Per-fill totals should match per-trade totals to within
        # numerical tolerance: every fill's costs are propagated through
        # FIFO matching into the trades they constitute.
        # Note: fills that haven't yet been matched to a close (open
        # positions at end of run) are NOT in trades, so this is an
        # upper-bound check.
        assert d_trades.spread <= d_fills.spread + 1e-6
        assert d_trades.impact <= d_fills.impact + 1e-6

    def test_grouping_by_symbol(self):
        _, _, trades, _ = self._setup()
        groups = decompose_by(trades, "symbol")
        assert "X" in groups
        # Sum of group totals equals overall total
        total_grouped = sum((g.total for g in groups.values()), 0.0)
        total_overall = decompose_trades(trades).total
        assert total_grouped == pytest.approx(total_overall, rel=1e-9)

    def test_grouping_by_system(self):
        _, _, trades, _ = self._setup()
        groups = decompose_by(trades, "system")
        assert all(k in ("system1", "system2") for k in groups.keys())

    def test_decompose_to_frame(self):
        _, _, trades, _ = self._setup()
        df = decompose_to_frame(trades, by="system")
        assert {"group", "spread", "impact", "queue", "adverse", "total"}.issubset(df.columns)
        assert len(df) == len(decompose_by(trades, "system"))


class TestGateE:
    """Gate E: per-fill, channels sum to the realised wedge against
    the frictionless reference."""

    def test_parametric_passes_gate_e(self):
        df = _make_trend_bars(n=300, drift=0.3, vol=1.5, seed=37)
        panels = {"X": df}
        orders = TurtleEngine(AgentConfig(use_losing_trade_filter=False)).run(panels)
        cost = default_cost_config()
        cost.symbol_to_asset_class = {"X": "futures_equity"}
        fills = execute_parametric(orders, panels, cost)

        ok, violations = check_decomposition_sum(
            fills, orders, panels, tolerance_bps=0.01,
        )
        assert ok, f"Gate E violations: {violations[:5]}"

    def test_frictionless_passes_gate_e_trivially(self):
        # Frictionless fills have all costs = 0 and the fill price is
        # the next-bar open exactly. Gate E should pass with zero wedge.
        df = _make_trend_bars(n=300, drift=0.3, vol=1.5, seed=41)
        panels = {"X": df}
        orders = TurtleEngine(AgentConfig(use_losing_trade_filter=False)).run(panels)
        fills = execute_frictionless(orders, panels)
        ok, violations = check_decomposition_sum(
            fills, orders, panels, tolerance_bps=0.0001,
        )
        assert ok, f"Frictionless violated Gate E: {violations[:5]}"

    def test_inflated_cost_caught_by_gate_e(self):
        # If we manually inflate a cost component on a fill without
        # adjusting the fill price, Gate E should catch the mismatch.
        df = _make_trend_bars(n=300, drift=0.3, vol=1.5, seed=43)
        panels = {"X": df}
        orders = TurtleEngine(AgentConfig(use_losing_trade_filter=False)).run(panels)
        cost = default_cost_config()
        cost.symbol_to_asset_class = {"X": "futures_equity"}
        fills = execute_parametric(orders, panels, cost)

        # Tamper with the first fill: double its spread cost without
        # changing the price. This should produce a violation.
        from dataclasses import replace
        fills[0] = replace(fills[0], spread_cost=fills[0].spread_cost * 5.0 + 1.0)
        ok, violations = check_decomposition_sum(
            fills, orders, panels, tolerance_bps=0.01,
        )
        assert not ok
        assert any(v[0] == 0 for v in violations)
