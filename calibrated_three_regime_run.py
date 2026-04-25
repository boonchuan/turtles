"""Three-regime headline run WITH calibration applied.

This is the regime-comparison output that the paper actually reports.
Both the parametric executor and the matching engine consume the same
per-symbol calibrated half-spread, so the cross-regime wedge reflects
genuine differences in execution mechanics (queue, adverse selection)
rather than miscalibrated spread inputs.

A monotonicity check is asserted at the end: net frictionless PnL
should be the largest of the three. If it isn't, something is wrong
with the calibration — and the script exits non-zero so this is caught
as a CI failure rather than buried in narrative.
"""

from __future__ import annotations
import sys
import json
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from turtles.agent.turtle_agent import TurtleEngine, AgentConfig
from turtles.execution.frictionless import execute_frictionless
from turtles.execution.parametric import (
    execute_parametric, default_cost_config, ParametricCostConfig,
)
from turtles.engine.matching_engine import (
    execute_matching_engine, MatchingEngineConfig,
)
from turtles.engine.parametric_book import ParametricBookConfig
from turtles.pipeline.calibration import calibrate_panel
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
    print("TURTLES IN MODERN MARKETS — CALIBRATED THREE-REGIME RUN")
    print("=" * 78)

    panels = {
        "ASSET_A": make_regime_switching_series(seed=2026, daily_vol=1.0),
        "ASSET_B": make_regime_switching_series(seed=4053, daily_vol=1.5),
        "ASSET_C": make_regime_switching_series(seed=8106, daily_vol=0.8),
    }
    for sym, df in panels.items():
        validate_bar_panel(df, sym)

    # ---- 1. Calibrate per-symbol cost parameters from bar data ----
    print("\n[1/4] Calibrating cost parameters from bar data...")
    artifact = calibrate_panel(
        panels,
        asset_class_map={s: "futures_equity" for s in panels},
    )
    print(f"        Calibrated {len(artifact.symbols)} symbols")
    for sym, cal in artifact.symbols.items():
        print(f"          {sym}: half_spread={cal.half_spread_price:.4f} "
              f"(impact_kappa={cal.impact_kappa:.3f}, n_obs={cal.spread_n_obs})")
        if cal.flagged_uncalibrated:
            print(f"            flags: {cal.flagged_uncalibrated}")

    # ---- 2. Run the agent ----
    print("\n[2/4] Running Turtle agent...")
    cfg = AgentConfig(use_losing_trade_filter=True)
    orders = TurtleEngine(cfg).run(panels, run_id="three_regime_calibrated")
    print(f"        Parent orders: {len(orders)}")

    # ---- 3. Three regimes, all calibrated ----
    print("\n[3/4] Executing under three regimes with shared calibration...")
    f_fills = execute_frictionless(orders, panels)

    # Parametric: clear out the asset-class half-spread, let calibration fill it
    p_cost = default_cost_config()
    p_cost.symbol_to_asset_class = {s: "futures_equity" for s in panels}
    # Zero out commission so we isolate the spread/impact effects in
    # this demo. In production both would stay.
    for ac in p_cost.by_asset_class.values():
        ac.commission_per_contract = 0.0
    p_cost.apply_calibration(artifact)
    p_fills = execute_parametric(orders, panels, p_cost)

    # Engine: also apply the calibration
    e_cfg = MatchingEngineConfig(
        parametric_book=ParametricBookConfig(
            depth_levels=20, size_decay=0.85,
            top_size_fraction=0.5,  # deep enough to absorb agent unit sizes
            half_spread_price=0.01, tick_size=0.05,
        ),
        mark_out_horizon_bars=1,
    )
    e_cfg.apply_calibration(artifact)
    e_fills = execute_matching_engine(orders, panels, e_cfg)

    # Trades + metrics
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

    print("\n[4/4] Reporting...")
    print("\n" + "-" * 78)
    print("METRICS BY REGIME")
    print("-" * 78)
    rows = [
        ("Final equity",   fmt_money(f_m.final_equity), fmt_money(p_m.final_equity), fmt_money(e_m.final_equity)),
        ("Total return",   fmt_pct(f_m.total_return),   fmt_pct(p_m.total_return),   fmt_pct(e_m.total_return)),
        ("Annualised ret", fmt_pct(f_m.annualised_return), fmt_pct(p_m.annualised_return), fmt_pct(e_m.annualised_return)),
        ("Sharpe",         f"{f_m.sharpe_ratio:+8.3f}", f"{p_m.sharpe_ratio:+8.3f}", f"{e_m.sharpe_ratio:+8.3f}"),
        ("Max drawdown",   fmt_pct(f_m.max_drawdown),   fmt_pct(p_m.max_drawdown),   fmt_pct(e_m.max_drawdown)),
        ("Hit rate",       fmt_pct(f_m.hit_rate),       fmt_pct(p_m.hit_rate),       fmt_pct(e_m.hit_rate)),
        ("Trades",         f"{f_m.n_trades:>8d}",       f"{p_m.n_trades:>8d}",       f"{e_m.n_trades:>8d}"),
    ]
    print(f"  {'Metric':<18} | {'Frictionless':>13} | {'Parametric':>13} | {'Matching Eng':>13}")
    print(f"  {'-'*18}-+-{'-'*13}-+-{'-'*13}-+-{'-'*13}")
    for label, f_v, p_v, e_v in rows:
        print(f"  {label:<18} | {f_v:>13} | {p_v:>13} | {e_v:>13}")

    f_net = sum(t.net_pnl for t in f_trades)
    p_net = sum(t.net_pnl for t in p_trades)
    e_net = sum(t.net_pnl for t in e_trades)
    print("\n" + "-" * 78)
    print("GROSS-TO-NET WEDGE")
    print("-" * 78)
    print(f"  Frictionless net : {fmt_money(f_net)}")
    print(f"  Parametric  net  : {fmt_money(p_net)}    "
          f"wedge: {fmt_money(f_net - p_net)} ({fmt_pct((f_net-p_net)/abs(f_net))})")
    print(f"  Engine      net  : {fmt_money(e_net)}    "
          f"wedge: {fmt_money(f_net - e_net)} ({fmt_pct((f_net-e_net)/abs(f_net))})")

    # Decomposition
    print("\n" + "-" * 78)
    print("FOUR-CHANNEL COST DECOMPOSITION")
    print("-" * 78)
    dp = decompose_trades(p_trades)
    de = decompose_trades(e_trades)
    print(f"  {'Channel':<10}  {'Parametric':>14}  {'Engine':>14}")
    for name, pv, ev in [("spread", dp.spread, de.spread),
                          ("impact", dp.impact, de.impact),
                          ("queue",  dp.queue,  de.queue),
                          ("adverse", dp.adverse, de.adverse)]:
        print(f"  {name:<10}  {fmt_money(pv):>14}  {fmt_money(ev):>14}")
    print(f"  {'-'*10}  {'-'*14}  {'-'*14}")
    print(f"  {'TOTAL':<10}  {fmt_money(dp.total):>14}  {fmt_money(de.total):>14}")

    # ---- Monotonicity check ----
    print("\n" + "-" * 78)
    print("COST MONOTONICITY CHECK")
    print("-" * 78)
    mono_param = (p_net <= f_net + 1.0)
    mono_engine = (e_net <= f_net + 1.0)
    print(f"  Frictionless ({fmt_money(f_net)}) >= Parametric ({fmt_money(p_net)})? "
          f"{'PASS' if mono_param else 'FAIL'}")
    print(f"  Frictionless ({fmt_money(f_net)}) >= Engine     ({fmt_money(e_net)})? "
          f"{'PASS' if mono_engine else 'FAIL'}")

    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    summary = {
        "calibration": artifact.as_dict(),
        "frictionless": f_m.as_dict(),
        "parametric":   p_m.as_dict(),
        "engine":       e_m.as_dict(),
        "wedge_parametric": f_net - p_net,
        "wedge_engine":     f_net - e_net,
        "decomposition_parametric": dp.as_dict(),
        "decomposition_engine":     de.as_dict(),
        "monotonicity_parametric_pass": mono_param,
        "monotonicity_engine_pass":     mono_engine,
    }
    with open(out_dir / "calibrated_three_regime_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n  Summary: {out_dir / 'calibrated_three_regime_summary.json'}")
    print("=" * 78)

    # Exit non-zero on monotonicity failure
    if not (mono_param and mono_engine):
        print("\nERROR: Cost monotonicity violated. The calibrated regimes should")
        print("       all produce net PnL <= frictionless. Investigate before")
        print("       reporting any of these numbers.")
        sys.exit(1)


if __name__ == "__main__":
    main()
