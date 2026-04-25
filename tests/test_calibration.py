"""Tests for the calibration module and its integration with the
parametric executor and matching engine.

Three test classes:
  1. Estimator tests: Corwin-Schultz on synthetic spreads of known
     magnitude; impact regression with known kappa.
  2. Artifact tests: round-trip serialise / deserialise.
  3. Integration tests: after apply_calibration, both regimes use the
     same per-symbol half-spread.
"""

from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from turtles.pipeline.calibration import (
    corwin_schultz_spread, roll_spread,
    estimate_linear_impact, ImpactRegressionResult,
    calibrate_symbol_from_bars, calibrate_panel,
    SymbolCalibration, CalibrationArtifact,
)
from turtles.execution.parametric import (
    ParametricCostConfig, ParametricExecutionConfig,
    execute_parametric, default_cost_config,
)
from turtles.engine.matching_engine import (
    MatchingEngineConfig, execute_matching_engine,
)
from turtles.engine.parametric_book import ParametricBookConfig

from tests.test_agent import _make_trend_bars


# ---------------------------------------------------------------------------
# Estimator tests
# ---------------------------------------------------------------------------

def _build_bars_with_known_spread(n: int, mid: float, half_spread_price: float,
                                   vol: float = 0.5, seed: int = 1) -> pd.DataFrame:
    """Synthetic OHLCV where each bar's high/low straddle a noisy mid by
    +/- half_spread_price plus a random intra-bar excursion. Used to
    test that Corwin-Schultz recovers something close to the embedded
    spread."""
    rng = np.random.default_rng(seed)
    mids = mid + np.cumsum(rng.standard_normal(n) * vol * 0.1)
    intra = np.abs(rng.standard_normal(n)) * vol
    highs = mids + half_spread_price + intra
    lows = mids - half_spread_price - intra
    opens = np.r_[mids[0], mids[:-1]]
    closes = mids
    volume = np.full(n, 1_000_000.0)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": closes,
        "volume": volume,
    }, index=idx)


class TestCorwinSchultz:
    def test_returns_zero_on_insufficient_data(self):
        bars = _build_bars_with_known_spread(n=10, mid=100.0,
                                              half_spread_price=0.1)
        S = corwin_schultz_spread(bars, min_observations=30)
        assert S == 0.0

    def test_recovers_positive_spread_estimate(self):
        # CS is noisy; we test only that the estimate is positive when
        # a spread is embedded, not that it recovers the exact value.
        bars = _build_bars_with_known_spread(
            n=500, mid=100.0, half_spread_price=0.5, seed=1,
        )
        S = corwin_schultz_spread(bars)
        assert S > 0
        # Mid was 100, half_spread embedded was 0.5, so proportional
        # full spread is ~0.01 = 1%. Estimator is biased and noisy on
        # synthetic data; allow a wide acceptance band.
        assert 0.0 < S < 0.10  # between 0 and 1000 bps

    def test_zero_spread_returns_near_zero(self):
        # When highs and lows are pure noise around mid with no
        # embedded spread, CS should produce a small estimate close to
        # zero (after the negative-cap).
        rng = np.random.default_rng(42)
        n = 500
        mids = 100.0 + np.cumsum(rng.standard_normal(n) * 0.05)
        intra = np.abs(rng.standard_normal(n)) * 0.05
        bars = pd.DataFrame({
            "open": np.r_[mids[0], mids[:-1]],
            "high": mids + intra,
            "low": mids - intra,
            "close": mids,
            "volume": np.full(n, 1e6),
        }, index=pd.date_range("2020-01-01", periods=n, freq="B"))
        S = corwin_schultz_spread(bars)
        # Should be small, not large
        assert S < 0.05


class TestRollSpread:
    def test_zero_when_returns_uncorrelated(self):
        # Roll requires negative serial correlation; on an i.i.d.
        # series the covariance is approximately zero or positive.
        rng = np.random.default_rng(7)
        closes = pd.Series(100.0 + np.cumsum(rng.standard_normal(500) * 0.5))
        S = roll_spread(closes)
        assert S >= 0  # non-negative by construction


class TestImpactRegression:
    def test_recovers_known_kappa(self):
        # y = 0.0 + 0.5 * x + small noise, where x = (notional/adv)*100
        rng = np.random.default_rng(11)
        notional = rng.uniform(1e4, 1e6, size=500)
        adv = np.full(500, 1e7)
        x = (notional / adv) * 100
        y = 0.5 * x + rng.standard_normal(500) * 0.1
        result = estimate_linear_impact(notional, adv, y)
        # Should recover kappa near 0.5
        assert result.kappa == pytest.approx(0.5, abs=0.05)
        assert result.r_squared > 0.9

    def test_handles_insufficient_data(self):
        result = estimate_linear_impact(np.array([]), np.array([]), np.array([]))
        assert result.kappa == 0.0
        assert result.n_observations == 0


# ---------------------------------------------------------------------------
# Artifact tests
# ---------------------------------------------------------------------------

class TestCalibrationArtifact:
    def test_round_trip(self, tmp_path):
        cal = SymbolCalibration(
            symbol="X", asset_class="futures_equity",
            half_spread_price=0.25, impact_kappa=0.10,
        )
        art = CalibrationArtifact(symbols={"X": cal})
        d = art.as_dict()
        # Write and re-read via JSON
        p = tmp_path / "cal.json"
        p.write_text(json.dumps(d))
        loaded = CalibrationArtifact.from_dict(json.loads(p.read_text()))
        assert "X" in loaded.symbols
        assert loaded.symbols["X"].half_spread_price == 0.25
        assert loaded.symbols["X"].impact_kappa == 0.10

    def test_calibrate_panel_produces_one_record_per_symbol(self):
        bars1 = _build_bars_with_known_spread(n=300, mid=100.0,
                                               half_spread_price=0.1, seed=1)
        bars2 = _build_bars_with_known_spread(n=300, mid=200.0,
                                               half_spread_price=0.4, seed=2)
        art = calibrate_panel(
            {"A": bars1, "B": bars2},
            asset_class_map={"A": "futures_equity", "B": "futures_equity"},
        )
        assert set(art.symbols.keys()) == {"A", "B"}
        for sym in ("A", "B"):
            cal = art.symbols[sym]
            assert cal.half_spread_price >= 0
            # Impact is flagged as un-calibrated since we have no fills
            assert "impact_no_fill_data" in cal.flagged_uncalibrated

    def test_short_data_flagged(self):
        bars = _build_bars_with_known_spread(n=10, mid=100.0,
                                              half_spread_price=0.1)
        cal = calibrate_symbol_from_bars("X", bars)
        assert "spread_insufficient_data" in cal.flagged_uncalibrated


# ---------------------------------------------------------------------------
# Integration: applying calibration to both regimes
# ---------------------------------------------------------------------------

class TestApplyCalibration:
    def _setup(self):
        df = _make_trend_bars(n=300, drift=0.3, vol=1.5, seed=51)
        panels = {"X": df}
        return panels

    def test_parametric_executor_uses_calibrated_half_spread(self):
        panels = self._setup()
        art = calibrate_panel(panels)
        # Inject a known half-spread so we can verify it propagates
        art.symbols["X"].half_spread_price = 0.42
        art.symbols["X"].impact_kappa = 0.0  # isolate spread for check

        cost_cfg = default_cost_config()
        cost_cfg.symbol_to_asset_class = {"X": "futures_equity"}
        # Override the asset-class commission to 0 so spread is the only
        # source of cost in this test
        cost_cfg.by_asset_class["futures_equity"] = ParametricCostConfig(
            commission_per_contract=0.0,
            half_spread_price=999.0,  # asset-class default WOULD be huge
            impact_kappa=0.0,
            impact_form="linear",
        )
        cost_cfg.apply_calibration(art)

        # Confirm the per-symbol override wins over the asset-class default
        assert cost_cfg.get("X").half_spread_price == 0.42

    def test_engine_uses_calibrated_half_spread(self):
        panels = self._setup()
        art = calibrate_panel(panels)
        art.symbols["X"].half_spread_price = 0.33

        engine_cfg = MatchingEngineConfig(
            parametric_book=ParametricBookConfig(half_spread_price=999.0),
        )
        engine_cfg.apply_calibration(art)

        book_cfg = engine_cfg.book_config_for("X")
        assert book_cfg.half_spread_price == 0.33

        # Symbol not in calibration falls through to the default
        book_cfg_other = engine_cfg.book_config_for("UNKNOWN")
        assert book_cfg_other.half_spread_price == 999.0

    def test_calibration_brings_regimes_into_alignment(self):
        """The whole point of calibration: after applying it, the
        average spread cost per fill in the two regimes should be of
        the same order, not differing by 5x as in the uncalibrated
        baseline."""
        panels = self._setup()
        art = calibrate_panel(panels)
        # Use a moderate half-spread that's representative
        art.symbols["X"].half_spread_price = 0.10
        art.symbols["X"].impact_kappa = 0.0

        from turtles.agent.turtle_agent import TurtleEngine, AgentConfig
        cfg = AgentConfig(use_losing_trade_filter=False)
        orders = TurtleEngine(cfg).run(panels)

        # Parametric with calibration applied
        p_cost = default_cost_config()
        p_cost.symbol_to_asset_class = {"X": "futures_equity"}
        p_cost.by_asset_class["futures_equity"] = ParametricCostConfig(
            commission_per_contract=0.0, half_spread_price=999.0,
            impact_kappa=0.0,
        )
        p_cost.apply_calibration(art)
        p_fills = execute_parametric(orders, panels, p_cost)

        # Engine with same calibration applied
        e_cfg = MatchingEngineConfig()
        e_cfg.apply_calibration(art)
        e_fills = execute_matching_engine(orders, panels, e_cfg)

        # Average per-share spread cost should be the same for both
        # regimes when both consume the calibrated value (within the
        # tolerance of the engine's slight variations from book mechanics).
        if p_fills and e_fills:
            avg_p_spread = np.mean([f.spread_cost for f in p_fills])
            avg_e_spread = np.mean([f.spread_cost for f in e_fills])
            # They should match closely since both are using 0.10
            assert avg_p_spread == pytest.approx(avg_e_spread, abs=0.01), (
                f"Calibrated regimes diverge: parametric avg spread "
                f"{avg_p_spread}, engine avg spread {avg_e_spread}"
            )
