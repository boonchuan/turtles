"""Tests for the CSV → parquet ingestion module."""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from turtles.io.ingest import (
    ingest_csv, load_panel, load_panels,
    append_to_manifest, verify_manifest, _resolve_columns,
)


def _write_yfinance_style_csv(path: Path, n: int = 30) -> None:
    rng = np.random.default_rng(7)
    closes = 100.0 + np.cumsum(rng.standard_normal(n) * 0.5)
    closes = np.maximum(closes, 1.0)
    opens = np.r_[closes[0], closes[:-1]]
    highs = np.maximum(opens, closes) + np.abs(rng.standard_normal(n)) * 0.3
    lows = np.minimum(opens, closes) - np.abs(rng.standard_normal(n)) * 0.3
    lows = np.maximum(lows, 0.5)
    df = pd.DataFrame({
        "Date": pd.date_range("2020-01-01", periods=n, freq="B").strftime("%Y-%m-%d"),
        "Open": opens, "High": highs, "Low": lows, "Close": closes,
        "Adj Close": closes * 0.95, "Volume": np.full(n, 1_000_000),
    })
    df.to_csv(path, index=False)


def _write_messy_csv(path: Path) -> None:
    rows = [
        "datetime,o,h,l,c,vol",
        "2020-01-01 00:00:00,100,101,99,100.5,1000",
        "2020-01-02 00:00:00,100.5,102,100,101,1100",
        "not-a-date,100,200,50,100,5",
        "2020-01-03 00:00:00,101,102,nan,101.5,900",
        "2020-01-04 00:00:00,101.5,103,101,102.5,1200",
        "2020-01-05 00:00:00,102.5,99,99,99.5,1300",
        "2020-01-06 00:00:00,102.5,103.5,101.5,103,1400",
    ]
    path.write_text("\n".join(rows))


class TestColumnResolution:
    def test_yfinance_style_resolves_to_close_not_adj(self):
        df = pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"])
        m = _resolve_columns(df)
        assert m["Close"] == "close"
        assert "Adj Close" not in m

    def test_lowercase_aliases_resolve(self):
        df = pd.DataFrame(columns=["datetime", "o", "h", "l", "c", "vol"])
        m = _resolve_columns(df)
        assert m["datetime"] == "date" and m["o"] == "open" and m["vol"] == "volume"

    def test_missing_required_column_raises(self):
        df = pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close"])
        with pytest.raises(ValueError, match="volume"):
            _resolve_columns(df)


class TestIngestion:
    def test_yfinance_style(self, tmp_path):
        src = tmp_path / "AAPL_yf.csv"
        _write_yfinance_style_csv(src, n=50)
        report = ingest_csv(src, symbol="AAPL", out_dir=tmp_path / "out")
        assert report.n_rows_in == 50
        assert report.n_rows_out == 50
        df = load_panel(tmp_path / "out" / "AAPL.parquet", "AAPL")
        assert list(df.columns) == ["open", "high", "low", "close", "volume"]
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_messy_csv_drops_bad_rows(self, tmp_path):
        src = tmp_path / "messy.csv"
        _write_messy_csv(src)
        report = ingest_csv(src, symbol="MESS", out_dir=tmp_path / "out")
        assert report.n_rows_in == 7
        assert report.n_rows_out == 4
        assert report.n_dropped_nan >= 2
        assert report.n_dropped_invalid >= 1

    def test_timezone_normalisation(self, tmp_path):
        src = tmp_path / "iso_tz.csv"
        src.write_text(
            "timestamp,open,high,low,close,volume\n"
            "2024-01-01T00:00:00+00:00,100,101,99,100.5,1000\n"
            "2024-01-02T00:00:00+00:00,100.5,102,100,101,1100\n"
        )
        ingest_csv(src, symbol="TZ", out_dir=tmp_path / "out")
        df = load_panel(tmp_path / "out" / "TZ.parquet", "TZ")
        assert df.index.tz is None
        assert df.index[0] == pd.Timestamp("2024-01-01 00:00:00")

    def test_localisation_with_timezone_hint(self, tmp_path):
        src = tmp_path / "naive.csv"
        src.write_text(
            "date,open,high,low,close,volume\n"
            "2024-06-01 09:30:00,100,101,99,100.5,1000\n"
        )
        ingest_csv(src, symbol="NY", out_dir=tmp_path / "out",
                   timezone="America/New_York")
        df = load_panel(tmp_path / "out" / "NY.parquet", "NY")
        # 09:30 NY (DST) = 13:30 UTC
        assert df.index[0] == pd.Timestamp("2024-06-01 13:30:00")

    def test_duplicate_timestamps_collapsed(self, tmp_path):
        src = tmp_path / "dups.csv"
        src.write_text(
            "date,open,high,low,close,volume\n"
            "2024-01-01,100,101,99,100.5,1000\n"
            "2024-01-01,100.5,101.5,99.5,101,1100\n"
            "2024-01-02,101,102,100,101.5,1200\n"
        )
        ingest_csv(src, symbol="DUP", out_dir=tmp_path / "out")
        df = load_panel(tmp_path / "out" / "DUP.parquet", "DUP")
        assert len(df) == 2
        assert df.iloc[0]["close"] == 100.5

    def test_drop_zero_volume_flag(self, tmp_path):
        src = tmp_path / "zv.csv"
        src.write_text(
            "date,open,high,low,close,volume\n"
            "2024-01-01,100,101,99,100.5,1000\n"
            "2024-01-02,100.5,101.5,99.5,101,0\n"
            "2024-01-03,101,102,100,101.5,1200\n"
        )
        ingest_csv(src, symbol="ZV", out_dir=tmp_path / "keep")
        ingest_csv(src, symbol="ZV", out_dir=tmp_path / "drop", drop_zero_volume=True)
        assert len(load_panel(tmp_path / "keep" / "ZV.parquet", "ZV")) == 3
        assert len(load_panel(tmp_path / "drop" / "ZV.parquet", "ZV")) == 2


class TestManifest:
    def test_round_trip(self, tmp_path):
        src = tmp_path / "X.csv"
        _write_yfinance_style_csv(src, n=20)
        report = ingest_csv(src, symbol="X", out_dir=tmp_path / "out")
        manifest = tmp_path / "manifest.json"
        append_to_manifest(manifest, report)
        assert verify_manifest(manifest)["X"] is True

    def test_detects_modification(self, tmp_path):
        src = tmp_path / "Y.csv"
        _write_yfinance_style_csv(src, n=20)
        report = ingest_csv(src, symbol="Y", out_dir=tmp_path / "out")
        manifest = tmp_path / "manifest.json"
        append_to_manifest(manifest, report)
        src.write_text(src.read_text() + "\n2099-01-01,1,1,1,1,1\n")
        assert verify_manifest(manifest)["Y"] is False


class TestEndToEndWithAgent:
    def test_ingested_panel_runs_through_agent(self, tmp_path):
        src = tmp_path / "FAKE.csv"
        _write_yfinance_style_csv(src, n=200)
        ingest_csv(src, symbol="FAKE", out_dir=tmp_path / "out")
        panels = load_panels(tmp_path / "out", ["FAKE"])

        from turtles.agent.turtle_agent import TurtleEngine, AgentConfig
        from turtles.execution.frictionless import execute_frictionless
        from turtles.pipeline.pnl import reconstruct_trades, equity_curve
        from turtles.pipeline.metrics import compute_metrics

        cfg = AgentConfig(use_losing_trade_filter=False)
        orders = TurtleEngine(cfg).run(panels)
        fills = execute_frictionless(orders, panels)
        trades = reconstruct_trades(orders, fills)
        equity = equity_curve(trades, cfg.initial_capital, panels["FAKE"].index)
        metrics = compute_metrics(equity, trades)
        assert not equity.isna().any()
        assert metrics.initial_equity == cfg.initial_capital
