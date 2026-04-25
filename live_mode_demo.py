"""Live-mode demonstration.

Replays a historical panel at a controlled wall-clock speed and runs
the agent against the streaming driver. Orders are printed as they are
generated, demonstrating the live-trading loop end-to-end.

This is NOT live against a real exchange feed. To wire to a real feed,
replace ReplayedLiveBarStream with a feed-subscriber implementation of
the BarStream interface that yields BarEvents as they arrive from the
feed. Everything else stays the same.
"""

from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from turtles.agent.turtle_agent import AgentConfig
from turtles.streaming.bar_stream import ReplayedLiveBarStream
from turtles.streaming.driver import StreamingDriver
from turtles.io.schemas import ParentOrder, validate_bar_panel
from demo_run import make_regime_switching_series


def fmt_money(x):
    if abs(x) >= 1e3:
        return f"${x/1e3:+8.2f}K"
    return f"${x:+9.2f}"


def main():
    print("=" * 76)
    print("TURTLES IN MODERN MARKETS — LIVE-MODE DEMONSTRATION (replayed)")
    print("=" * 76)
    print()

    # 1. Build a panel; trim to a manageable size for the live loop
    full_panel = make_regime_switching_series(seed=2026, daily_vol=1.0)
    panel = full_panel.iloc[-300:]  # last ~year of business days
    panels = {"DEMO": panel}
    for sym, df in panels.items():
        validate_bar_panel(df, sym)

    print(f"  Replaying {len(panel)} bars for DEMO at high speed...")
    print(f"  First bar: {panel.index[0]}, last bar: {panel.index[-1]}")
    print()

    # 2. Set up the live stream and the streaming driver
    # speed_multiplier=1e8 means one nominal year of bars elapses in
    # well under a second of wall time. Use a smaller multiplier
    # (e.g. 86400 for one day per second) if you want to watch the
    # output stream by.
    stream = ReplayedLiveBarStream(panels, speed_multiplier=1e8)

    cfg = AgentConfig(use_losing_trade_filter=True)
    orders_seen = []
    bars_seen = [0]

    def on_bar(ev):
        bars_seen[0] += 1
        # Print every 50th bar as a heartbeat
        if bars_seen[0] % 50 == 0:
            print(f"    [bar #{bars_seen[0]:4d}]  {ev.timestamp.date()}  "
                  f"close={ev.bar['close']:7.2f}  wall={ev.wall_time.time().isoformat(timespec='milliseconds')}")

    def on_orders(new_orders):
        for o in new_orders:
            print(f"    [ORDER] {o.timestamp.date()}  {o.system:8s} "
                  f"{o.side:4s} qty={o.quantity:8.0f}  {o.reason:10s}  "
                  f"unit={o.unit_index}")
            orders_seen.append(o)

    driver = StreamingDriver(cfg, on_orders=on_orders, on_bar=on_bar)

    # 3. Run the live loop
    wall_start = pd.Timestamp.now("UTC")
    print("  --- LIVE LOOP STARTING ---")
    result = driver.run(stream, run_id="live_demo")
    wall_end = pd.Timestamp.now("UTC")
    elapsed = (wall_end - wall_start).total_seconds()
    print("  --- LIVE LOOP COMPLETE ---")
    print()
    print(f"  Bars processed   : {result.bars_processed}")
    print(f"  Orders generated : {len(result.orders)}")
    print(f"  Wall time        : {elapsed:.3f}s")
    print(f"  Effective rate   : {result.bars_processed / max(elapsed, 1e-9):.0f} bars/sec")
    print()
    print("=" * 76)


if __name__ == "__main__":
    main()
