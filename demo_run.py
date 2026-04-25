"""End-to-end demonstration of the Turtle pipeline.

Generates a synthetic multi-asset price panel (regime-switching trends),
runs the agent under the frictionless executor, and prints a complete
report: parent orders, fills, trades, and headline metrics. This is what
an intern should be able to reproduce as a smoke test on day one.

Usage:
    PYTHONPATH=src python3 demo_run.py
"""

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make the package importable when run from the project root
sys.path.insert(0, str(Path(__file__).parent / "src"))

from turtles.agent.turtle_agent import TurtleEngine, AgentConfig
from turtles.execution.frictionless import execute_frictionless
from turtles.pipeline.pnl import reconstruct_trades, equity_curve
from turtles.pipeline.metrics import compute_metrics
from turtles.io.schemas import validate_bar_panel


def make_regime_switching_series(
    n_days: int = 2520,  # ~10 years of business days
    n_regimes: int = 8,
    base_price: float = 100.0,
    daily_vol: float = 1.0,
    seed: int = 2026,
) -> pd.DataFrame:
    """Generate a multi-regime price series.

    Each regime has a randomly drawn drift; this produces clean trending
    intervals interspersed with reversals — the kind of price action a
    trend-follower is designed to exploit.
    """
    rng = np.random.default_rng(seed)
    regime_lengths = rng.integers(200, 500, size=n_regimes)
    drifts = rng.choice([-0.4, -0.2, 0.0, 0.2, 0.4], size=n_regimes)

    # Stretch/truncate to exactly n_days
    series = []
    for length, drift in zip(regime_lengths, drifts):
        series.extend([drift] * int(length))
    series = series[:n_days]
    while len(series) < n_days:
        series.append(0.0)

    drift_series = np.array(series)
    increments = drift_series + daily_vol * rng.standard_normal(n_days)
    closes = base_price + np.cumsum(increments)
    closes = np.maximum(closes, 1.0)

    opens = np.r_[closes[0], closes[:-1]]
    intra_range = np.abs(rng.standard_normal(n_days)) * daily_vol * 0.6
    highs = np.maximum(opens, closes) + intra_range
    lows = np.minimum(opens, closes) - intra_range
    lows = np.maximum(lows, 0.5)
    volume = np.full(n_days, 5_000_000.0)

    idx = pd.date_range("2016-01-04", periods=n_days, freq="B")
    return pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": closes,
        "volume": volume,
    }, index=idx)


def fmt_pct(x: float) -> str:
    return f"{x*100:+7.2f}%"


def fmt_money(x: float) -> str:
    if abs(x) >= 1e6:
        return f"${x/1e6:+10.2f}M"
    if abs(x) >= 1e3:
        return f"${x/1e3:+10.2f}K"
    return f"${x:+10.2f}"


def main():
    print("=" * 72)
    print("TURTLES IN MODERN MARKETS — DEMONSTRATION RUN")
    print("=" * 72)
    print()

    # 1. Build a multi-asset panel ------------------------------------------
    print("[1/5] Generating synthetic multi-asset panel...")
    panels = {
        "ASSET_A": make_regime_switching_series(seed=2026, daily_vol=1.0),
        "ASSET_B": make_regime_switching_series(seed=4053, daily_vol=1.5),
        "ASSET_C": make_regime_switching_series(seed=8106, daily_vol=0.8),
    }
    for sym, df in panels.items():
        validate_bar_panel(df, sym)
        ret = (df["close"].iloc[-1] / df["close"].iloc[0]) - 1.0
        print(f"        {sym}: {len(df):>5} bars, "
              f"price {df['close'].iloc[0]:.2f} -> {df['close'].iloc[-1]:.2f} "
              f"({fmt_pct(ret).strip()})")
    print()

    # 2. Run the agent ------------------------------------------------------
    print("[2/5] Running Turtle agent (System 1 + System 2)...")
    cfg = AgentConfig(
        initial_capital=1_000_000.0,
        risk_per_unit=0.01,
        max_units=4,
        stop_n=2.0,
        pyramid_spacing_n=0.5,
        s1_entry_lookback=20, s1_exit_lookback=10,
        s2_entry_lookback=55, s2_exit_lookback=20,
        atr_lookback=20, atr_method="wilder",
        use_losing_trade_filter=True,
        systems=("system1", "system2"),
    )
    engine = TurtleEngine(cfg)
    parent_orders = engine.run(panels, run_id="demo")
    print(f"        Parent orders emitted: {len(parent_orders)}")

    # Breakdown by reason and system
    by_reason = {}
    for o in parent_orders:
        key = (o.system, o.reason)
        by_reason[key] = by_reason.get(key, 0) + 1
    print("        Breakdown:")
    for (system, reason), count in sorted(by_reason.items()):
        print(f"          {system:8s} {reason:10s} : {count}")
    print()

    # 3. Frictionless execution ---------------------------------------------
    print("[3/5] Filling parent orders (frictionless regime)...")
    fills = execute_frictionless(parent_orders, panels)
    print(f"        Fills produced: {len(fills)}")
    print(f"        Skipped (no next bar): {len(parent_orders) - len(fills)}")
    print()

    # 4. Reconstruct trades -------------------------------------------------
    print("[4/5] Reconstructing round-trip trades (FIFO)...")
    trades = reconstruct_trades(parent_orders, fills)
    print(f"        Closed trades: {len(trades)}")
    if trades:
        wins = sum(1 for t in trades if t.net_pnl > 0)
        losses = sum(1 for t in trades if t.net_pnl < 0)
        print(f"        Winners: {wins}   Losers: {losses}   Hit rate: "
              f"{wins/len(trades)*100:.1f}%")
    print()

    # 5. Equity curve and metrics -------------------------------------------
    print("[5/5] Computing equity curve and headline metrics...")
    # Use the union of all panel timelines as the equity timeline
    all_timestamps = sorted(set().union(*[p.index for p in panels.values()]))
    timeline = pd.DatetimeIndex(all_timestamps)
    equity = equity_curve(trades, cfg.initial_capital, timeline)
    metrics = compute_metrics(equity, trades)

    print()
    print("-" * 72)
    print("HEADLINE METRICS — Frictionless regime")
    print("-" * 72)
    print(f"  Initial capital     : {fmt_money(metrics.initial_equity)}")
    print(f"  Final equity        : {fmt_money(metrics.final_equity)}")
    print(f"  Total return        : {fmt_pct(metrics.total_return)}")
    print(f"  Annualised return   : {fmt_pct(metrics.annualised_return)}")
    print(f"  Annualised vol      : {fmt_pct(metrics.annualised_volatility)}")
    print(f"  Sharpe ratio        : {metrics.sharpe_ratio:+8.3f}")
    print(f"  Sortino ratio       : {metrics.sortino_ratio:+8.3f}")
    print(f"  Max drawdown        : {fmt_pct(metrics.max_drawdown)}")
    print(f"  Calmar ratio        : {metrics.calmar_ratio:+8.3f}")
    print(f"  Hit rate            : {metrics.hit_rate*100:7.2f}%")
    print(f"  Avg win/loss ratio  : {metrics.avg_win_loss_ratio:+8.3f}")
    print(f"  Number of trades    : {metrics.n_trades}")
    print()

    # Per-asset breakdown
    print("-" * 72)
    print("PER-ASSET TRADE BREAKDOWN")
    print("-" * 72)
    print(f"  {'Symbol':<10} {'System':<10} {'Trades':>8} {'Wins':>6} "
          f"{'Net PnL':>14} {'Avg trade':>12}")
    by_asset_system = {}
    for t in trades:
        key = (t.symbol, t.system)
        by_asset_system.setdefault(key, []).append(t)
    for (sym, sys), ts in sorted(by_asset_system.items()):
        wins = sum(1 for t in ts if t.net_pnl > 0)
        net = sum(t.net_pnl for t in ts)
        avg = net / len(ts)
        print(f"  {sym:<10} {sys:<10} {len(ts):>8} {wins:>6} "
              f"{fmt_money(net):>14} {fmt_money(avg):>12}")
    print()

    # Sample of recent trades
    print("-" * 72)
    print("LAST 5 CLOSED TRADES")
    print("-" * 72)
    print(f"  {'Symbol':<8} {'Sys':<3} {'Side':<5} {'Open':<12} "
          f"{'Close':<12} {'Qty':>6} {'P&L':>14} {'Reason':<6}")
    for t in trades[-5:]:
        print(f"  {t.symbol:<8} "
              f"{t.system[-1]:<3} "
              f"{t.side:<5} "
              f"{t.open_time.strftime('%Y-%m-%d'):<12} "
              f"{t.close_time.strftime('%Y-%m-%d'):<12} "
              f"{t.quantity:>6.0f} "
              f"{fmt_money(t.net_pnl):>14} "
              f"{t.close_reason:<6}")
    print()

    # Save outputs ----------------------------------------------------------
    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    # Trade log as CSV
    trade_log = pd.DataFrame([{
        "symbol": t.symbol, "system": t.system, "side": t.side,
        "open_time": t.open_time, "close_time": t.close_time,
        "quantity": t.quantity, "open_price": t.open_price,
        "close_price": t.close_price, "gross_pnl": t.gross_pnl,
        "total_cost": t.total_cost, "net_pnl": t.net_pnl,
        "open_reason": t.open_reason, "close_reason": t.close_reason,
    } for t in trades])
    trade_log_path = out_dir / "demo_trades.csv"
    trade_log.to_csv(trade_log_path, index=False)

    # Equity curve as CSV
    equity_path = out_dir / "demo_equity.csv"
    equity.to_csv(equity_path, header=["equity"])

    # Metrics as JSON
    import json
    metrics_path = out_dir / "demo_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics.as_dict(), f, indent=2, default=str)

    print(f"  Trade log written  : {trade_log_path}")
    print(f"  Equity curve       : {equity_path}")
    print(f"  Metrics JSON       : {metrics_path}")
    print()
    print("=" * 72)
    print("DEMO COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()
