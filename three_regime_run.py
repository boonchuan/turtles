"""Three-regime headline comparison.

The prototype of the paper's central table: same agent, same parent
orders, three execution regimes. Reports the gross-to-net wedge under
each regime and the four-channel cost decomposition.
"""

from __future__ import annotations
import sys
import json
from pathlib import Path

import pandas as pd
sys.path.insert(0, str(Path(__file__).parent / "src"))

from turtles.agent.turtle_agent import TurtleEngine, AgentConfig
from turtles.execution.frictionless import execute_frictionless
from turtles.execution.parametric import execute_parametric, default_cost_config
from turtles.engine.matching_engine import (
    execute_matching_engine, MatchingEngineConfig,
)
from turtles.engine.parametric_book import ParametricBookConfig
from turtles.pipeline.pnl import reconstruct_trades, equity_curve
from turtles.pipeline.metrics import compute_metrics
from turtles.pipeline.decompose import decompose_trades
from turtles.io.schemas import validate_bar_panel

from demo_run import make_regime_switching_series


def fmt_pct(x): return f"{x*100:+7.2f}%"
def fmt_money(x):
    if abs(x) >= 1e6: return f"${x/1e6:+8.2f}M"
    if abs(x) >= 1e3: return f"${x/1e3:+8.2f}K"
    return f"${x:+9.2f}"


def main():
    print("=" * 78)
    print("TURTLES IN MODERN MARKETS — THREE-REGIME HEADLINE COMPARISON")
    print("=" * 78)

    # Universe
    panels = {
        "ASSET_A": make_regime_switching_series(seed=2026, daily_vol=1.0),
        "ASSET_B": make_regime_switching_series(seed=4053, daily_vol=1.5),
        "ASSET_C": make_regime_switching_series(seed=8106, daily_vol=0.8),
    }
    for sym, df in panels.items():
        validate_bar_panel(df, sym)

    # Agent
    cfg = AgentConfig(use_losing_trade_filter=True)
    orders = TurtleEngine(cfg).run(panels, run_id="three_regime")
    print(f"\nParent orders: {len(orders)}")

    # Three regimes
    f_fills = execute_frictionless(orders, panels)
    cost_cfg = default_cost_config()
    cost_cfg.symbol_to_asset_class = {s: "futures_equity" for s in panels}
    p_fills = execute_parametric(orders, panels, cost_cfg)
    e_fills = execute_matching_engine(orders, panels, MatchingEngineConfig(
        parametric_book=ParametricBookConfig(
            depth_levels=10, size_decay=0.7,
            top_size_fraction=0.05, half_spread_price=0.25, tick_size=0.05,
        ),
        mark_out_horizon_bars=1,
    ))

    # Trades + equity + metrics for each regime
    f_trades = reconstruct_trades(orders, f_fills)
    p_trades = reconstruct_trades(orders, p_fills)
    e_trades = reconstruct_trades(orders, e_fills)
    timeline = pd.DatetimeIndex(sorted(set().union(*[p.index for p in panels.values()])))

    f_eq = equity_curve(f_trades, cfg.initial_capital, timeline)
    p_eq = equity_curve(p_trades, cfg.initial_capital, timeline)
    e_eq = equity_curve(e_trades, cfg.initial_capital, timeline)

    f_m = compute_metrics(f_eq, f_trades)
    p_m = compute_metrics(p_eq, p_trades)
    e_m = compute_metrics(e_eq, e_trades)

    # Side-by-side metrics
    print("\n" + "-" * 78)
    print("METRICS BY REGIME")
    print("-" * 78)
    rows = [
        ("Final equity",     fmt_money(f_m.final_equity),       fmt_money(p_m.final_equity),       fmt_money(e_m.final_equity)),
        ("Total return",     fmt_pct(f_m.total_return),         fmt_pct(p_m.total_return),         fmt_pct(e_m.total_return)),
        ("Annualised ret",   fmt_pct(f_m.annualised_return),    fmt_pct(p_m.annualised_return),    fmt_pct(e_m.annualised_return)),
        ("Annualised vol",   fmt_pct(f_m.annualised_volatility),fmt_pct(p_m.annualised_volatility),fmt_pct(e_m.annualised_volatility)),
        ("Sharpe",           f"{f_m.sharpe_ratio:+8.3f}",       f"{p_m.sharpe_ratio:+8.3f}",       f"{e_m.sharpe_ratio:+8.3f}"),
        ("Max drawdown",     fmt_pct(f_m.max_drawdown),         fmt_pct(p_m.max_drawdown),         fmt_pct(e_m.max_drawdown)),
        ("Hit rate",         fmt_pct(f_m.hit_rate),             fmt_pct(p_m.hit_rate),             fmt_pct(e_m.hit_rate)),
        ("Trades",           f"{f_m.n_trades:>8d}",             f"{p_m.n_trades:>8d}",             f"{e_m.n_trades:>8d}"),
    ]
    print(f"  {'Metric':<18} | {'Frictionless':>13} | {'Parametric':>13} | {'Matching Eng':>13}")
    print(f"  {'-'*18}-+-{'-'*13}-+-{'-'*13}-+-{'-'*13}")
    for label, f_v, p_v, e_v in rows:
        print(f"  {label:<18} | {f_v:>13} | {p_v:>13} | {e_v:>13}")

    # Wedge
    f_net = sum(t.net_pnl for t in f_trades)
    p_net = sum(t.net_pnl for t in p_trades)
    e_net = sum(t.net_pnl for t in e_trades)

    print("\n" + "-" * 78)
    print("GROSS-TO-NET WEDGE")
    print("-" * 78)
    print(f"  Frictionless net PnL    : {fmt_money(f_net)}")
    print(f"  Parametric  net PnL     : {fmt_money(p_net)}    "
          f"wedge vs frictionless: {fmt_money(f_net - p_net)} ({fmt_pct((f_net-p_net)/f_net)} of frictionless)")
    print(f"  Engine      net PnL     : {fmt_money(e_net)}    "
          f"wedge vs frictionless: {fmt_money(f_net - e_net)} ({fmt_pct((f_net-e_net)/f_net)} of frictionless)")

    # Four-channel decomposition under engine regime
    print("\n" + "-" * 78)
    print("FOUR-CHANNEL COST DECOMPOSITION (matching-engine regime)")
    print("-" * 78)
    d = decompose_trades(e_trades)
    print(f"  {'Channel':<18} {'Total':>12} {'Share':>8}")
    for name, val in [("spread", d.spread), ("impact", d.impact),
                      ("queue",  d.queue),  ("adverse", d.adverse)]:
        share = (val / d.total * 100) if d.total > 0 else 0.0
        print(f"  {name:<18} {fmt_money(val):>12} {share:>7.1f}%")
    print(f"  {'Total':<18} {fmt_money(d.total):>12} {100.0:>7.1f}%")

    # Also: parametric for comparison
    print("\n" + "-" * 78)
    print("FOUR-CHANNEL COST DECOMPOSITION (parametric regime, for comparison)")
    print("-" * 78)
    dp = decompose_trades(p_trades)
    print(f"  {'Channel':<18} {'Total':>12} {'Share':>8}")
    for name, val in [("spread", dp.spread), ("impact", dp.impact),
                      ("queue",  dp.queue),  ("adverse", dp.adverse)]:
        share = (val / dp.total * 100) if dp.total > 0 else 0.0
        print(f"  {name:<18} {fmt_money(val):>12} {share:>7.1f}%")
    print(f"  {'Total':<18} {fmt_money(dp.total):>12} {100.0:>7.1f}%")
    print("\n  Note: queue_loss = 0 in both regimes here because the parametric")
    print("  book has no queue ahead of the simulated order. Real-book runs are")
    print("  what populate that channel.")

    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    summary = {
        "frictionless": f_m.as_dict(),
        "parametric":   p_m.as_dict(),
        "engine":       e_m.as_dict(),
        "wedge_parametric_dollars":  f_net - p_net,
        "wedge_engine_dollars":      f_net - e_net,
        "decomposition_engine":      d.as_dict(),
        "decomposition_parametric":  dp.as_dict(),
    }
    with open(out_dir / "three_regime_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    pd.DataFrame({
        "frictionless": f_eq, "parametric": p_eq, "engine": e_eq,
    }).to_csv(out_dir / "three_regime_equity.csv")

    print(f"\n  Summary JSON: {out_dir / 'three_regime_summary.json'}")
    print(f"  Equity CSV  : {out_dir / 'three_regime_equity.csv'}")
    print("\n" + "=" * 78)


if __name__ == "__main__":
    main()
