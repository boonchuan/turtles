"""Book source abstraction.

The matching engine needs an order book at the moment of submission.
Where that book comes from differs by regime:

  - Parametric: synthesise from OHLCV bar data (existing behaviour)
  - Real: load from recorded depth-of-book snapshots on disk

This module provides a common interface so the engine doesn't care.
A BookSource is asked for a book at a given (symbol, timestamp), and
returns either an OrderBook or None if no data is available at that
point.

When real data is fed in, resting orders are constructed with arrival
times that precede the simulated order's arrival, ensuring the
simulated order sits at the BACK of any queue at a given price level.
This is what allows queue_loss to become non-zero in the engine
regime: the price-time-priority matcher will fill the resting orders
ahead of the simulated one.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import pandas as pd
import numpy as np

from turtles.engine.book import OrderBook, RestingOrder
from turtles.engine.parametric_book import ParametricBookConfig, build_parametric_book


# ---------------------------------------------------------------------------
# Abstract source
# ---------------------------------------------------------------------------

class BookSource(ABC):
    """Build an order book at a given (symbol, timestamp).

    Returns None if no book data is available at that point. The engine
    treats a None return as "skip this fill" rather than as an error,
    so a partial-coverage source (e.g. real data only for a subset of
    the date range) degrades gracefully.
    """

    name: str = "abstract"

    @abstractmethod
    def book_at(
        self,
        symbol: str,
        timestamp: pd.Timestamp,
        bar: Optional[pd.Series] = None,
    ) -> Optional[OrderBook]:
        ...


# ---------------------------------------------------------------------------
# Parametric source (wraps the existing reconstruction)
# ---------------------------------------------------------------------------

class ParametricBookSource(BookSource):
    """Synthesise a book from bar data using the existing reconstruction.

    Per-symbol half-spread overrides are honoured (so calibration
    output flows through here unchanged).
    """

    name = "parametric"

    def __init__(
        self,
        default_config: Optional[ParametricBookConfig] = None,
        half_spread_by_symbol: Optional[Dict[str, float]] = None,
    ):
        self.default_config = default_config or ParametricBookConfig()
        self.half_spread_by_symbol = half_spread_by_symbol or {}

    def _config_for(self, symbol: str) -> ParametricBookConfig:
        if symbol not in self.half_spread_by_symbol:
            return self.default_config
        base = self.default_config
        return ParametricBookConfig(
            depth_levels=base.depth_levels,
            size_decay=base.size_decay,
            top_size_fraction=base.top_size_fraction,
            half_spread_price=self.half_spread_by_symbol[symbol],
            tick_size=base.tick_size,
        )

    def book_at(
        self,
        symbol: str,
        timestamp: pd.Timestamp,
        bar: Optional[pd.Series] = None,
    ) -> Optional[OrderBook]:
        if bar is None:
            return None
        return build_parametric_book(
            bar, self._config_for(symbol),
            timestamp=float(timestamp.timestamp()),
        )


# ---------------------------------------------------------------------------
# Real-book source (consumes recorded depth-of-book snapshots)
# ---------------------------------------------------------------------------

@dataclass
class BookSnapshot:
    """A point-in-time snapshot of an order book.

    levels_bid and levels_ask are lists of (price, size) tuples ordered
    from the touch outward. The arrival_time on each resting order is
    set to `timestamp - 1.0`, which is strictly before the simulated
    order's submission time, so any simulated order at the same price
    sits behind the resting size in queue priority.
    """

    timestamp: pd.Timestamp
    levels_bid: List[Tuple[float, float]]   # [(price, size), ...] best first
    levels_ask: List[Tuple[float, float]]


class RealBookSource(BookSource):
    """Consume recorded book snapshots indexed by (symbol, timestamp).

    Snapshots are stored in memory after construction. For very large
    datasets this can be replaced by a disk-backed implementation that
    reads on demand; the interface stays the same.

    The constructor takes a dict of {symbol: DataFrame} where each
    DataFrame has columns:
      timestamp_utc:   pd.Timestamp
      side:            "bid" | "ask"
      level:           int (0 = touch)
      price:           float
      size:            float

    These are exactly the fields in the canonical book schema in
    src/turtles/io/schemas.py.

    Lookup uses asof: for a given (symbol, ts), return the most recent
    snapshot at or before ts. If no snapshot exists at or before ts,
    return None.
    """

    name = "real"

    def __init__(self, snapshots_by_symbol: Dict[str, pd.DataFrame]):
        # Group each panel by timestamp, then build an ordered list of
        # BookSnapshots per symbol for asof lookup.
        self._snapshots: Dict[str, List[BookSnapshot]] = {}
        self._snapshot_index: Dict[str, pd.DatetimeIndex] = {}

        for symbol, df in snapshots_by_symbol.items():
            self._build_for_symbol(symbol, df)

    def _build_for_symbol(self, symbol: str, df: pd.DataFrame) -> None:
        if not isinstance(df.index, pd.RangeIndex):
            df = df.reset_index(drop=True)
        required = {"timestamp_utc", "side", "level", "price", "size"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{symbol}: book panel missing columns {missing}")

        snapshots: List[BookSnapshot] = []
        for ts, sub in df.groupby("timestamp_utc", sort=True):
            bid_rows = sub[sub["side"] == "bid"].sort_values("level")
            ask_rows = sub[sub["side"] == "ask"].sort_values("level")
            snapshots.append(BookSnapshot(
                timestamp=pd.Timestamp(ts),
                levels_bid=list(zip(
                    bid_rows["price"].astype(float),
                    bid_rows["size"].astype(float),
                )),
                levels_ask=list(zip(
                    ask_rows["price"].astype(float),
                    ask_rows["size"].astype(float),
                )),
            ))
        self._snapshots[symbol] = snapshots
        self._snapshot_index[symbol] = pd.DatetimeIndex(
            [s.timestamp for s in snapshots]
        )

    def book_at(
        self,
        symbol: str,
        timestamp: pd.Timestamp,
        bar: Optional[pd.Series] = None,
    ) -> Optional[OrderBook]:
        snapshots = self._snapshots.get(symbol)
        if not snapshots:
            return None
        idx = self._snapshot_index[symbol]
        # Asof lookup: most recent snapshot at or before timestamp
        pos = idx.searchsorted(timestamp, side="right") - 1
        if pos < 0:
            return None
        snap = snapshots[pos]
        return self._book_from_snapshot(snap)

    @staticmethod
    def _book_from_snapshot(snap: BookSnapshot) -> OrderBook:
        book = OrderBook()
        # Resting orders predate the simulated order: arrival_time set
        # strictly before the snapshot's own timestamp so the simulated
        # order at the same price sits behind them in the queue.
        arrival_time = float(snap.timestamp.timestamp()) - 1.0
        for level_idx, (price, size) in enumerate(snap.levels_bid):
            book.add_resting_order(RestingOrder(
                order_id=f"real_bid_{level_idx}",
                arrival_time=arrival_time,
                price=float(price), size=float(size),
                side="bid", is_simulated=False,
            ))
        for level_idx, (price, size) in enumerate(snap.levels_ask):
            book.add_resting_order(RestingOrder(
                order_id=f"real_ask_{level_idx}",
                arrival_time=arrival_time,
                price=float(price), size=float(size),
                side="ask", is_simulated=False,
            ))
        return book

    def coverage(self, symbol: str) -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
        idx = self._snapshot_index.get(symbol)
        if idx is None or len(idx) == 0:
            return None, None
        return idx[0], idx[-1]


# ---------------------------------------------------------------------------
# Hybrid source: prefer real, fall back to parametric
# ---------------------------------------------------------------------------

class HybridBookSource(BookSource):
    """Try real first; if no snapshot is available at the timestamp,
    fall back to parametric reconstruction from the bar.

    This is the production configuration: real book data is used where
    we have it, and the parametric reconstruction covers the periods
    or symbols where real data isn't yet ingested. Fills are tagged
    with which backend produced them so downstream analysis can
    separate real-book from synthetic-book results.
    """

    name = "hybrid"

    def __init__(
        self,
        real: RealBookSource,
        parametric: ParametricBookSource,
    ):
        self.real = real
        self.parametric = parametric
        self.last_source_used: Dict[Tuple[str, pd.Timestamp], str] = {}

    def book_at(
        self,
        symbol: str,
        timestamp: pd.Timestamp,
        bar: Optional[pd.Series] = None,
    ) -> Optional[OrderBook]:
        book = self.real.book_at(symbol, timestamp, bar)
        if book is not None:
            self.last_source_used[(symbol, timestamp)] = "real"
            return book
        book = self.parametric.book_at(symbol, timestamp, bar)
        if book is not None:
            self.last_source_used[(symbol, timestamp)] = "parametric"
        return book
