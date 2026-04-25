"""Two-regime comparison demo: frictionless vs parametric.

This is a working prototype of the paper's headline analysis. Same
universe, same agent, same parent-order stream — only the execution
layer differs. The output is the cross-regime wedge that the paper
will eventually report at venue resolution against the matching engine.
"""

from __future__ import annotations
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from turtles.agent.turtle_agent import TurtleEngine, AgentConfig
from turtles.execution.frictionless import execute_frictionless
from turtles.execution.parametric import (
    execute_parametric, default_cost_config,
)
from turtles.pipeline.pnl import reconstruct_trades, equity_curve
from turtles.pipeline.metrics import compute_metrics, Metrics
from turtles.io.schemas import validate_bar_panel

# Reuse the synthetic generator from the simple demo
from demo_run import make_regime_switching_series


def fmt_pct(x: float, width: int = 7) -> str:
    return f"{x*100:+{width}.2f}%"


def fmt_money(x: float, width: int = 12) -> str:
    if abs(x) >= 1e6:
        return f"${x/1e6:+{width-2}.2f}M"
    if abs(x) >= 1e3:
        return f"${x/1e3:+{width-2}.2f}K"
    return f"${x:+{width-1}.2f}"


def fmt_bps(x: float) -> str:
    return f"{x*10000:+8.2f} bps"


def print_metrics_table(rows):
    """Side-by-side metric printout for any number of regimes."""
    keys = [
        ("Final equity",       lambda m: fmt_money(m.final_equity)),
        ("Total return",       lambda m: fmt_pct(m.total_return)),
        ("Annualised return",  lambda m: fmt_pct(m.annualised_return)),
        ("Annualised vol",     lambda m: fmt_pct(m.annualised_volatility)),
        ("Sharpe",             lambda m: f"{m.sharpe_ratio:+8.3f}"),
        ("Sortino",            lambda m: f"{m.sortino_ratio:+8.3f}"),
        ("Max drawdown",       lambda m: fmt_pct(m.max_drawdown)),
        ("Calmar",             lambda m: f"{m.calmar_ratio:+8.3f}"),
        ("Hit rate",           lambda m: fmt_pct(m.hit_rate)),
        ("Win/loss ratio",     lambda m: f"{m.avg_win_loss_ratio:+8.3f}"),
        ("Trades",             lambda m: f"{m.n_trades:>8d}"),
    ]
    headers = [r[0] for r in rows]
    widths = [max(len(h), 16) for h in headers]
    print(f"  {'Metric':<22} | " + " | ".join(f"{h:>{w}}" for h, w in zip(headers, widths)))
    print(f"  {'-'*22}-+-" + "-+-".join('-' * w for w in widths))
    for label, fn in keys:
        cells = [fn(m) for _, m in rows]
        print(f"  {label:<22} | " + " | ".join(f"{c:>{w}}" for c, w in zip(cells, widths)))


def cost_decomposition(trades) -> dict:
    """Aggregate the four cost channels across all trades."""
    return {
        "spread":  sum(t.spread_cost for t in trades),
        "impact":  sum(t.impact_cost for t in trades),
        "queue":   sum(t.queue_loss for t in trades),
        "adverse": sum(t.adverse_selection for t in trades),
    }


def main():
    print("=" * 76)
    print("TURTLES IN MODERN MARKETS — FRICTIONLESS vs PARAMETRIC")
    print("=" * 76)
    print()

    # 1. Build panels -------------------------------------------------------
    print("[1/4] Generating synthetic multi-asset panel (3 assets, ~10y)...")
    panels = {
        "ASSET_A": make_regime_switching_series(seed=2026, daily_vol=1.0),
        "ASSET_B": make_regime_switching_series(seed=4053, daily_vol=1.5),
        "ASSET_C": make_regime_switching_series(seed=8106, daily_vol=0.8),
    }
    for sym, df in panels.items():
        validate_bar_panel(df, sym)
    print(f"        Total bars across panel: {sum(len(p) for p in panels.values())}")
    print()

    # 2. Run agent ----------------------------------------------------------
    print("[2/4] Running Turtle agent (System 1 + System 2)...")
    cfg = AgentConfig(use_losing_trade_filter=True)
    orders = TurtleEngine(cfg).run(panels, run_id="comparison")
    print(f"        Parent orders: {len(orders)}")
    print()

    # 3. Execute under both regimes ----------------------------------------
    print("[3/4] Filling under both execution regimes...")
    f_fills = execute_frictionless(orders, panels)

    cost_cfg = default_cost_config()
    cost_cfg.symbol_to_asset_class = {
        "ASSET_A": "futures_equity",
        "ASSET_B": "futures_equity",
        "ASSET_C": "futures_equity",
    }
    p_fills = execute_parametric(orders, panels, cost_cfg)

    f_trades = reconstruct_trades(orders, f_fills)
    p_trades = reconstruct_trades(orders, p_fills)

    timeline = pd.DatetimeIndex(sorted(set().union(*[p.index for p in panels.values()])))
    f_equity = equity_curve(f_trades, cfg.initial_capital, timeline)
    p_equity = equity_curve(p_trades, cfg.initial_capital, timeline)

    f_metrics = compute_metrics(f_equity, f_trades)
    p_metrics = compute_metrics(p_equity, p_trades)
    print()

    # 4. Report -------------------------------------------------------------
    print("[4/4] Headline comparison")
    print()
    print("-" * 76)
    print("PERFORMANCE METRICS BY REGIME")
    print("-" * 76)
    print_metrics_table([("Frictionless", f_metrics), ("Parametric", p_metrics)])
    print()

    # The wedge is the difference in net PnL, expressed as a fraction of
    # frictionless gross PnL. This is the headline number the paper reports.
    f_gross = sum(t.gross_pnl for t in f_trades)
    p_gross = sum(t.gross_pnl for t in p_trades)
    f_net = sum(t.net_pnl for t in f_trades)
    p_net = sum(t.net_pnl for t in p_trades)

    print("-" * 76)
    print("THE GROSS-TO-NET WEDGE")
    print("-" * 76)
    print(f"  Frictionless gross PnL  : {fmt_money(f_gross)}")
    print(f"  Frictionless net PnL    : {fmt_money(f_net)}  (gross == net by construction)")
    print(f"  Parametric  gross PnL   : {fmt_money(p_gross)}")
    print(f"  Parametric  net PnL     : {fmt_money(p_net)}")
    print(f"  Wedge (frictionless - parametric net): {fmt_money(f_net - p_net)}")
    if f_gross > 0:
        wedge_pct_of_gross = (f_net - p_net) / f_gross
        print(f"  Wedge as % of frictionless gross    : {fmt_pct(wedge_pct_of_gross)}")
    print()

    # Cost decomposition (parametric only at this stage; queue and
    # adverse channels are zero by construction)
    decomp = cost_decomposition(p_trades)
    total = sum(decomp.values())
    print("-" * 76)
    print("FOUR-CHANNEL COST DECOMPOSITION (parametric regime)")
    print("-" * 76)
    print(f"  {'Channel':<20} {'Total':>14} {'Share':>10}")
    for name in ["spread", "impact", "queue", "adverse"]:
        v = decomp[name]
        share = v / total if total > 0 else 0.0
        print(f"  {name:<20} {fmt_money(v):>14} {share*100:>8.1f}%")
    print(f"  {'-'*20} {'-'*14} {'-'*10}")
    print(f"  {'Total cost':<20} {fmt_money(total):>14} {100.0:>8.1f}%")
    print()
    print("  Note: queue_loss and adverse_selection are zero in the parametric")
    print("        regime by construction. They become non-zero only in the")
    print("        matching-engine regime, which is the paper's contribution.")
    print()

    # Save outputs ----------------------------------------------------------
    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    summary = {
        "frictionless": f_metrics.as_dict(),
        "parametric":   p_metrics.as_dict(),
        "wedge_dollars": f_net - p_net,
        "decomposition_dollars": decomp,
    }
    with open(out_dir / "comparison_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Equity curves to a single CSV
    eq_df = pd.DataFrame({
        "frictionless": f_equity,
        "parametric":   p_equity,
    })
    eq_df.to_csv(out_dir / "comparison_equity.csv")

    print(f"  Summary JSON       : {out_dir / 'comparison_summary.json'}")
    print(f"  Equity curves CSV  : {out_dir / 'comparison_equity.csv'}")
    print()
    print("=" * 76)
    print("COMPARISON COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()
