"""Tests for the book-source abstraction.

Three test classes:
  1. ParametricBookSource: wraps the existing parametric reconstruction
  2. RealBookSource: consumes recorded snapshots; asof lookup; coverage
  3. HybridBookSource: real wins where available, parametric elsewhere
  4. End-to-end: engine consumes a BookSource and produces fills
"""

from __future__ import annotations
import pandas as pd
import numpy as np
import pytest

from turtles.engine.book import OrderBook
from turtles.engine.parametric_book import ParametricBookConfig
from turtles.engine.book_source import (
    BookSource, ParametricBookSource, RealBookSource, HybridBookSource,
)
from turtles.engine.matching_engine import (
    MatchingEngineConfig, execute_matching_engine,
)
from turtles.io.schemas import ParentOrder


# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------

def _make_book_panel() -> pd.DataFrame:
    """Build a small panel of book snapshots for two timestamps.

    Snapshot 1 (2020-01-01 09:30): 2-level book around mid 100.
    Snapshot 2 (2020-01-01 09:31): mid moves up to 100.5.
    """
    rows = []
    # Snapshot 1
    ts1 = pd.Timestamp("2020-01-01 09:30:00")
    for i, (price, size) in enumerate([(99.5, 100.0), (99.0, 200.0)]):
        rows.append({"timestamp_utc": ts1, "side": "bid", "level": i,
                     "price": price, "size": size})
    for i, (price, size) in enumerate([(100.5, 100.0), (101.0, 200.0)]):
        rows.append({"timestamp_utc": ts1, "side": "ask", "level": i,
                     "price": price, "size": size})
    # Snapshot 2
    ts2 = pd.Timestamp("2020-01-01 09:31:00")
    for i, (price, size) in enumerate([(100.0, 80.0), (99.5, 150.0)]):
        rows.append({"timestamp_utc": ts2, "side": "bid", "level": i,
                     "price": price, "size": size})
    for i, (price, size) in enumerate([(101.0, 80.0), (101.5, 150.0)]):
        rows.append({"timestamp_utc": ts2, "side": "ask", "level": i,
                     "price": price, "size": size})
    return pd.DataFrame(rows)


def _make_bar() -> pd.Series:
    return pd.Series({"open": 100.0, "high": 100.5, "low": 99.5,
                      "close": 100.0, "volume": 1_000_000.0})


# ---------------------------------------------------------------------------
# ParametricBookSource
# ---------------------------------------------------------------------------

class TestParametricBookSource:
    def test_returns_book_when_bar_provided(self):
        src = ParametricBookSource(ParametricBookConfig(half_spread_price=0.25))
        book = src.book_at("X", pd.Timestamp("2020-01-01"), _make_bar())
        assert book is not None
        assert isinstance(book, OrderBook)
        assert book.best_bid().price == pytest.approx(99.75)
        assert book.best_ask().price == pytest.approx(100.25)

    def test_returns_none_when_no_bar(self):
        src = ParametricBookSource()
        assert src.book_at("X", pd.Timestamp("2020-01-01"), None) is None

    def test_per_symbol_half_spread_override(self):
        src = ParametricBookSource(
            ParametricBookConfig(half_spread_price=0.5),
            half_spread_by_symbol={"AAA": 0.10},
        )
        book_default = src.book_at("XXX", pd.Timestamp("2020-01-01"), _make_bar())
        book_override = src.book_at("AAA", pd.Timestamp("2020-01-01"), _make_bar())
        assert book_default.half_spread() == pytest.approx(0.5)
        assert book_override.half_spread() == pytest.approx(0.10)


# ---------------------------------------------------------------------------
# RealBookSource
# ---------------------------------------------------------------------------

class TestRealBookSource:
    def test_returns_book_at_exact_timestamp(self):
        panel = _make_book_panel()
        src = RealBookSource({"X": panel})
        book = src.book_at("X", pd.Timestamp("2020-01-01 09:30:00"))
        assert book is not None
        assert book.best_bid().price == 99.5
        assert book.best_ask().price == 100.5

    def test_asof_lookup_returns_most_recent(self):
        panel = _make_book_panel()
        src = RealBookSource({"X": panel})
        # Query between snapshots; should get the earlier one
        book = src.book_at("X", pd.Timestamp("2020-01-01 09:30:30"))
        assert book.best_bid().price == 99.5
        # Query after both; should get the later one
        book = src.book_at("X", pd.Timestamp("2020-01-01 10:00:00"))
        assert book.best_bid().price == 100.0
        assert book.best_ask().price == 101.0

    def test_returns_none_before_first_snapshot(self):
        panel = _make_book_panel()
        src = RealBookSource({"X": panel})
        assert src.book_at("X", pd.Timestamp("2019-12-31")) is None

    def test_returns_none_for_unknown_symbol(self):
        src = RealBookSource({"X": _make_book_panel()})
        assert src.book_at("UNKNOWN", pd.Timestamp("2020-01-01 09:30:00")) is None

    def test_multiple_levels_preserved(self):
        src = RealBookSource({"X": _make_book_panel()})
        book = src.book_at("X", pd.Timestamp("2020-01-01 09:30:00"))
        bids = book.levels("bid", depth=5)
        asks = book.levels("ask", depth=5)
        assert len(bids) == 2 and len(asks) == 2
        assert bids[0] == (99.5, 100.0)
        assert bids[1] == (99.0, 200.0)
        assert asks[0] == (100.5, 100.0)
        assert asks[1] == (101.0, 200.0)

    def test_coverage_reports_first_and_last(self):
        src = RealBookSource({"X": _make_book_panel()})
        first, last = src.coverage("X")
        assert first == pd.Timestamp("2020-01-01 09:30:00")
        assert last == pd.Timestamp("2020-01-01 09:31:00")
        # Unknown symbol returns (None, None)
        assert src.coverage("UNKNOWN") == (None, None)

    def test_missing_required_columns_raises(self):
        bad = pd.DataFrame({"timestamp_utc": [pd.Timestamp("2020-01-01")]})
        with pytest.raises(ValueError, match="missing columns"):
            RealBookSource({"X": bad})


# ---------------------------------------------------------------------------
# HybridBookSource
# ---------------------------------------------------------------------------

class TestHybridBookSource:
    def test_real_wins_when_available(self):
        real = RealBookSource({"X": _make_book_panel()})
        param = ParametricBookSource(ParametricBookConfig(half_spread_price=99.0))
        hybrid = HybridBookSource(real=real, parametric=param)
        # Within real's coverage: should get the real book (half-spread 0.5)
        book = hybrid.book_at("X", pd.Timestamp("2020-01-01 09:30:00"), _make_bar())
        assert book.half_spread() == pytest.approx(0.5)

    def test_parametric_used_when_real_absent(self):
        real = RealBookSource({"X": _make_book_panel()})
        param = ParametricBookSource(ParametricBookConfig(half_spread_price=0.25))
        hybrid = HybridBookSource(real=real, parametric=param)
        # Before real coverage: parametric kicks in
        book = hybrid.book_at("X", pd.Timestamp("2019-12-01"), _make_bar())
        assert book is not None
        assert book.half_spread() == pytest.approx(0.25)

    def test_records_which_source_was_used(self):
        real = RealBookSource({"X": _make_book_panel()})
        param = ParametricBookSource(ParametricBookConfig(half_spread_price=0.25))
        hybrid = HybridBookSource(real=real, parametric=param)
        ts_real = pd.Timestamp("2020-01-01 09:30:00")
        ts_param = pd.Timestamp("2019-12-01")
        hybrid.book_at("X", ts_real, _make_bar())
        hybrid.book_at("X", ts_param, _make_bar())
        assert hybrid.last_source_used[("X", ts_real)] == "real"
        assert hybrid.last_source_used[("X", ts_param)] == "parametric"


# ---------------------------------------------------------------------------
# Integration: engine consumes a BookSource
# ---------------------------------------------------------------------------

class TestExecutorWithBookSource:
    def test_engine_uses_real_book_source(self):
        # Build bars and a corresponding real book panel
        n = 50
        idx = pd.date_range("2020-01-01", periods=n, freq="B")
        closes = np.linspace(100.0, 110.0, n)
        bars = pd.DataFrame({
            "open": closes, "high": closes + 0.5, "low": closes - 0.5,
            "close": closes, "volume": 1e6,
        }, index=idx)
        panels = {"X": bars}

        # Real book panel: one snapshot per bar at the bar's timestamp,
        # with a generous touch size so the agent's order fills there
        rows = []
        for ts, c in zip(idx, closes):
            rows.append({"timestamp_utc": ts, "side": "bid", "level": 0,
                         "price": c - 0.10, "size": 1e6})
            rows.append({"timestamp_utc": ts, "side": "ask", "level": 0,
                         "price": c + 0.10, "size": 1e6})
        real_panel = pd.DataFrame(rows)
        real_src = RealBookSource({"X": real_panel})

        # Engine config that uses the real book source
        e_cfg = MatchingEngineConfig(book_source=real_src, venue="bitfinex")

        # Synthetic parent order at bar 5 (well within coverage)
        po = ParentOrder(
            timestamp=idx[5], symbol="X", side="buy", quantity=100.0,
            reason="entry_s1", unit_index=1, n_value=1.0,
            system="system1", entry_price_ref=float(closes[5]),
        )
        fills = execute_matching_engine([po], panels, e_cfg)
        assert len(fills) == 1
        f = fills[0]
        # Buy should have filled at the real book's ask ~ close + 0.10
        # at the NEXT bar (look-ahead protection)
        next_close = closes[6]
        assert f.price == pytest.approx(next_close + 0.10, abs=1e-6)
        # Venue tagging: real source name should appear
        assert "real" in f.venue or f.venue == "bitfinex"

    def test_engine_skips_when_real_book_missing(self):
        idx = pd.date_range("2020-01-01", periods=20, freq="B")
        closes = np.linspace(100.0, 102.0, 20)
        bars = pd.DataFrame({
            "open": closes, "high": closes + 0.5, "low": closes - 0.5,
            "close": closes, "volume": 1e6,
        }, index=idx)
        panels = {"X": bars}

        # Real source with a single snapshot at a much later date
        real_panel = pd.DataFrame([
            {"timestamp_utc": pd.Timestamp("2025-01-01"),
             "side": "bid", "level": 0, "price": 100.0, "size": 1e6},
            {"timestamp_utc": pd.Timestamp("2025-01-01"),
             "side": "ask", "level": 0, "price": 100.5, "size": 1e6},
        ])
        real_src = RealBookSource({"X": real_panel})
        e_cfg = MatchingEngineConfig(book_source=real_src)

        po = ParentOrder(
            timestamp=idx[5], symbol="X", side="buy", quantity=100.0,
            reason="entry_s1", unit_index=1, n_value=1.0,
            system="system1", entry_price_ref=float(closes[5]),
        )
        fills = execute_matching_engine([po], panels, e_cfg)
        # No book at this timestamp, so no fill
        assert len(fills) == 0

    def test_hybrid_fills_use_parametric_outside_real_coverage(self):
        idx = pd.date_range("2020-01-01", periods=20, freq="B")
        closes = np.linspace(100.0, 102.0, 20)
        bars = pd.DataFrame({
            "open": closes, "high": closes + 0.5, "low": closes - 0.5,
            "close": closes, "volume": 1e6,
        }, index=idx)
        panels = {"X": bars}

        # Real source covers only the second half of the panel
        rows = []
        for ts, c in zip(idx[10:], closes[10:]):
            rows.append({"timestamp_utc": ts, "side": "bid", "level": 0,
                         "price": c - 0.10, "size": 1e6})
            rows.append({"timestamp_utc": ts, "side": "ask", "level": 0,
                         "price": c + 0.10, "size": 1e6})
        real_panel = pd.DataFrame(rows)
        real_src = RealBookSource({"X": real_panel})
        param_src = ParametricBookSource(ParametricBookConfig(half_spread_price=0.05))
        hybrid = HybridBookSource(real=real_src, parametric=param_src)
        e_cfg = MatchingEngineConfig(book_source=hybrid, venue="hybrid")

        # Two parent orders: one before real coverage, one within
        po_param = ParentOrder(
            timestamp=idx[3], symbol="X", side="buy", quantity=100.0,
            reason="entry_s1", unit_index=1, n_value=1.0,
            system="system1", entry_price_ref=float(closes[3]),
        )
        po_real = ParentOrder(
            timestamp=idx[14], symbol="X", side="buy", quantity=100.0,
            reason="entry_s1", unit_index=1, n_value=1.0,
            system="system1", entry_price_ref=float(closes[14]),
        )
        fills = execute_matching_engine([po_param, po_real], panels, e_cfg)
        assert len(fills) == 2
        venues = [f.venue for f in fills]
        # Should see at least one parametric and one real tag
        assert any("parametric" in v for v in venues)
        assert any("real" in v for v in venues)
