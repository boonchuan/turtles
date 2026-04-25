"""Streaming driver: runs the agent against a BarStream incrementally.

The existing TurtleEngine.run takes a complete pre-loaded panel and
walks it in one shot. That works for backtests but doesn't model the
streaming case where bars arrive one at a time and the agent must
respond as each arrives.

This driver wraps the agent in a streaming loop: it accumulates bars
into a per-symbol rolling buffer, and on each new bar it asks the
agent what to do given everything seen so far. The agent itself is
unchanged — we just call it on a growing window per symbol.

For backtests this is exactly equivalent to running the agent on the
complete panel; the per-bar incremental output is the same as the
batch output when concatenated. The value of the streaming driver is
that it ALSO works for walk-forward and live modes, where the data
isn't all available at the start.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Callable, Optional, Iterator
import pandas as pd

from turtles.io.schemas import ParentOrder
from turtles.agent.turtle_agent import TurtleAgent, AgentConfig, TurtleEngine
from turtles.streaming.bar_stream import BarStream, BarEvent


@dataclass
class StreamingRunResult:
    """Result of a streaming run: parent orders + bookkeeping."""

    orders: List[ParentOrder] = field(default_factory=list)
    bars_processed: int = 0
    bars_per_symbol: Dict[str, int] = field(default_factory=dict)
    last_orders_per_bar: List[int] = field(default_factory=list)


class StreamingDriver:
    """Drive the agent against a BarStream.

    On every bar, the driver re-runs the agent on the rolling per-symbol
    buffer and detects any NEW orders produced since the last call.
    These new orders are emitted to the caller (and optionally to a
    callback), and accumulated in the result.

    This is intentionally simple: re-run-from-scratch on each new bar
    is O(N^2) in bar count but exact and easy to reason about. For
    long historical runs it's better to use the batch
    `TurtleEngine.run`; the streaming driver is for the modes where
    batch isn't available (live, walk-forward with intervention).

    A future optimisation is to make the agent itself stateful across
    .run() calls so we don't recompute warmup each time. That's a
    refactor of the agent that I'm flagging but not doing yet, since
    correctness comes first.
    """

    def __init__(
        self,
        config: AgentConfig,
        on_orders: Optional[Callable[[List[ParentOrder]], None]] = None,
        on_bar: Optional[Callable[[BarEvent], None]] = None,
    ):
        self.config = config
        self.on_orders = on_orders
        self.on_bar = on_bar

    def run(
        self,
        stream: BarStream,
        run_id: str = "streaming",
        max_bars: Optional[int] = None,
    ) -> StreamingRunResult:
        """Consume the stream and produce orders incrementally.

        Returns when the stream is exhausted or max_bars is reached.
        """
        result = StreamingRunResult()
        # Per-symbol rolling buffers
        buffers: Dict[str, List[BarEvent]] = {}
        # Snapshot of orders already emitted, keyed by (symbol,
        # timestamp, system, reason). We use this to detect NEW orders
        # that appear when re-running the agent on the extended buffer.
        emitted_keys = set()

        for ev in stream:
            if max_bars is not None and result.bars_processed >= max_bars:
                break

            buf = buffers.setdefault(ev.symbol, [])
            buf.append(ev)
            result.bars_processed += 1
            result.bars_per_symbol[ev.symbol] = (
                result.bars_per_symbol.get(ev.symbol, 0) + 1
            )

            if self.on_bar is not None:
                self.on_bar(ev)

            # Build a per-symbol DataFrame from the buffer and run the
            # agent on it. Doing this on every bar is wasteful but
            # correct; see the class docstring for the optimisation
            # plan.
            new_orders_this_bar = self._step_for_symbol(
                ev.symbol, buf, emitted_keys, run_id,
            )
            result.orders.extend(new_orders_this_bar)
            result.last_orders_per_bar.append(len(new_orders_this_bar))
            if new_orders_this_bar and self.on_orders is not None:
                self.on_orders(new_orders_this_bar)

        return result

    def _step_for_symbol(
        self,
        symbol: str,
        buf: List[BarEvent],
        emitted_keys: set,
        run_id: str,
    ) -> List[ParentOrder]:
        """Run the agent on the rolling buffer and return any new orders."""
        # Build the panel DataFrame from the buffer
        df = pd.DataFrame(
            [ev.bar for ev in buf],
            index=pd.DatetimeIndex([ev.timestamp for ev in buf]),
        )

        new_orders: List[ParentOrder] = []
        for system in self.config.systems:
            agent = TurtleAgent(symbol, system, self.config)
            orders = agent.run(df, run_id=run_id)
            for o in orders:
                key = (o.symbol, o.timestamp, o.system, o.reason, o.unit_index)
                if key in emitted_keys:
                    continue
                emitted_keys.add(key)
                new_orders.append(o)
        return new_orders


# ---------------------------------------------------------------------------
# Convenience: equivalence check
# ---------------------------------------------------------------------------

def assert_streaming_matches_batch(
    panels: Dict[str, pd.DataFrame],
    config: AgentConfig,
    run_id: str = "equiv_check",
) -> bool:
    """Assert that the streaming driver and the batch engine produce
    identical parent-order streams on the same panel.

    This is a property the streaming infrastructure must satisfy: in
    backtest mode, the streaming driver should produce exactly the
    same orders as the batch engine. If they diverge, one of them is
    wrong, and the gate fails loudly.

    Returns True on equivalence; raises AssertionError on divergence.
    """
    from turtles.streaming.bar_stream import HistoricalBarStream

    batch_orders = TurtleEngine(config).run(panels, run_id=run_id)
    stream = HistoricalBarStream(panels)
    streaming_orders = StreamingDriver(config).run(stream, run_id=run_id).orders

    # Sort both on the same key for comparison
    def key(o):
        return (o.timestamp, o.symbol, o.system, o.reason, o.unit_index, o.side)

    b_sorted = sorted(batch_orders, key=key)
    s_sorted = sorted(streaming_orders, key=key)

    assert len(b_sorted) == len(s_sorted), (
        f"Order count mismatch: batch={len(b_sorted)}, "
        f"streaming={len(s_sorted)}"
    )
    for i, (b, s) in enumerate(zip(b_sorted, s_sorted)):
        assert b.timestamp == s.timestamp, f"Order {i}: ts {b.timestamp} vs {s.timestamp}"
        assert b.symbol == s.symbol, f"Order {i}: symbol mismatch"
        assert b.system == s.system, f"Order {i}: system mismatch"
        assert b.side == s.side, f"Order {i}: side mismatch"
        assert b.reason == s.reason, f"Order {i}: reason mismatch"
        assert b.quantity == s.quantity, (
            f"Order {i}: quantity {b.quantity} vs {s.quantity}"
        )
    return True
