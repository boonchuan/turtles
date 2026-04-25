"""Bar streaming: how the agent receives data over time.

The same agent and execution layers can run in three distinct modes.
What differs is the DRIVER LOOP — who advances time, how data
arrives, and what hooks fire between bars:

  - HistoricalBarStream:  emits bars from a pre-loaded panel as fast
                          as the consumer can iterate. Used for
                          backtests. Equivalent to TurtleEngine.run
                          when wrapped by the walk-forward driver,
                          but with explicit per-bar callbacks.

  - WalkForwardBarStream: same data source as historical, but yields
                          control between bars so callbacks can
                          inspect state, log, or intervene. Used for
                          adaptive-agent research and for visual
                          debugging.

  - LiveBarStream:        subscribes to a real-time feed (or a
                          replayed feed at wall-clock pace) and emits
                          bars as they arrive. Wall-clock time
                          matters; gaps between bars are real events
                          the consumer must handle.

All three implement the same iterator protocol: each `next` call
returns the next BarEvent or raises StopIteration. The agent and
executors don't know which mode they're in.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, Dict, Optional, Callable, List
import pandas as pd
import time


@dataclass
class BarEvent:
    """A single bar arriving at the agent.

    For historical and walk-forward streams, `wall_time` equals the
    bar's `timestamp`. For live streams, `wall_time` is the actual
    clock time when the bar arrived (which may differ from the bar's
    nominal timestamp by network latency or replay-speed scaling).
    """

    symbol: str
    timestamp: pd.Timestamp
    bar: pd.Series  # OHLCV; same schema as panels
    wall_time: pd.Timestamp


class BarStream(ABC):
    """Abstract iterator over BarEvents."""

    @abstractmethod
    def __iter__(self) -> Iterator[BarEvent]:
        ...

    @abstractmethod
    def symbols(self) -> List[str]:
        """The symbols this stream emits bars for."""
        ...


# ---------------------------------------------------------------------------
# Historical: simplest case, preloaded panel
# ---------------------------------------------------------------------------

class HistoricalBarStream(BarStream):
    """Stream bars from one or more pre-loaded panels in time order.

    Multi-symbol panels are interleaved by timestamp, so the consumer
    sees bars in the order a real-time feed would have produced them.
    Within a single timestamp, symbols are emitted in alphabetical
    order for determinism.
    """

    def __init__(self, panels: Dict[str, pd.DataFrame]):
        self.panels = panels

    def symbols(self) -> List[str]:
        return sorted(self.panels.keys())

    def __iter__(self) -> Iterator[BarEvent]:
        # Build a merged stream of (timestamp, symbol, bar) sorted by
        # timestamp then symbol.
        # Collecting into a list once is fine for backtests; for very
        # large panels a heapq merge is the right thing to do.
        events: List[tuple] = []
        for symbol in sorted(self.panels.keys()):
            df = self.panels[symbol]
            for ts, row in df.iterrows():
                events.append((ts, symbol, row))
        events.sort(key=lambda e: (e[0], e[1]))
        for ts, symbol, row in events:
            yield BarEvent(symbol=symbol, timestamp=ts, bar=row,
                           wall_time=ts)


# ---------------------------------------------------------------------------
# Walk-forward: same data, with hookable callbacks
# ---------------------------------------------------------------------------

class WalkForwardBarStream(HistoricalBarStream):
    """Historical bars with optional per-bar and per-timestamp hooks.

    Hooks are called BEFORE the bar is yielded to the consumer, so a
    hook can inspect state-as-of-the-prior-bar and decide to intervene.
    This is the seam through which adaptive components can be observed
    or tuned during a run without changing the agent itself.

    Two hook flavours:
      - on_bar(event): called once per bar
      - on_timestamp(ts, events): called once per unique timestamp,
        with all bars at that timestamp grouped (useful for
        cross-symbol decisions)
    """

    def __init__(
        self,
        panels: Dict[str, pd.DataFrame],
        on_bar: Optional[Callable[[BarEvent], None]] = None,
        on_timestamp: Optional[Callable[[pd.Timestamp, List[BarEvent]], None]] = None,
    ):
        super().__init__(panels)
        self.on_bar = on_bar
        self.on_timestamp = on_timestamp

    def __iter__(self) -> Iterator[BarEvent]:
        # Group events by timestamp so the on_timestamp hook can see
        # all bars at the same time before the consumer does.
        by_ts: Dict[pd.Timestamp, List[BarEvent]] = {}
        for ev in super().__iter__():
            by_ts.setdefault(ev.timestamp, []).append(ev)

        for ts in sorted(by_ts.keys()):
            events_at_ts = by_ts[ts]
            if self.on_timestamp is not None:
                self.on_timestamp(ts, events_at_ts)
            for ev in events_at_ts:
                if self.on_bar is not None:
                    self.on_bar(ev)
                yield ev


# ---------------------------------------------------------------------------
# Live: real-time feed, possibly replayed at controlled speed
# ---------------------------------------------------------------------------

class ReplayedLiveBarStream(BarStream):
    """Replay a pre-loaded panel at a controlled wall-clock speed.

    Used to validate live-mode logic against deterministic data before
    pointing it at a real feed. `speed_multiplier` controls replay
    speed: 1.0 = real time (one second of nominal time per second of
    wall time), >1.0 = faster, <1.0 = slower. For quick tests use a
    very high multiplier so the iteration completes in seconds.

    The bars emit in the same timestamp order as a HistoricalBarStream
    would, but with a real wall-clock sleep between them proportional
    to the gap in their nominal timestamps.
    """

    def __init__(
        self,
        panels: Dict[str, pd.DataFrame],
        speed_multiplier: float = 1000.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.panels = panels
        self.speed_multiplier = max(speed_multiplier, 1e-9)
        # sleep_fn is injectable so tests can pass a no-op or a counter
        self.sleep_fn = sleep_fn

    def symbols(self) -> List[str]:
        return sorted(self.panels.keys())

    def __iter__(self) -> Iterator[BarEvent]:
        # Build a merged stream sorted by nominal timestamp
        events: List[tuple] = []
        for symbol in sorted(self.panels.keys()):
            df = self.panels[symbol]
            for ts, row in df.iterrows():
                events.append((ts, symbol, row))
        events.sort(key=lambda e: (e[0], e[1]))
        if not events:
            return

        first_ts = events[0][0]
        wall_start = pd.Timestamp.now("UTC")

        for ts, symbol, row in events:
            # Compute when this bar should be released in wall time
            sim_elapsed = (ts - first_ts).total_seconds()
            target_wall_offset = sim_elapsed / self.speed_multiplier
            now_offset = (pd.Timestamp.now("UTC") - wall_start).total_seconds()
            sleep_for = target_wall_offset - now_offset
            if sleep_for > 0:
                self.sleep_fn(sleep_for)
            wall_now = pd.Timestamp.now("UTC")
            yield BarEvent(symbol=symbol, timestamp=ts, bar=row,
                           wall_time=wall_now)
