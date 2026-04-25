"""Limit order book with price-time priority.

A snapshot of the book at a point in time. Orders are kept in
price-then-arrival-time order on each side. The book supports the
operations the matching engine needs:
  - peek best bid/ask
  - walk levels in price priority
  - consume liquidity at a level (pops resting orders FIFO)
  - apply external book events (additions, cancellations) at known times

The data structure is deliberately spare. Performance is not the goal
of the Python implementation; correctness is. The Rust engine is the
production path.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from collections import deque
from typing import Deque, Dict, Optional, List, Tuple
import bisect


@dataclass
class RestingOrder:
    """An order resting in the book."""

    order_id: str
    arrival_time: float  # seconds since epoch (or any monotone scalar)
    price: float
    size: float  # remaining size
    side: str  # "bid" or "ask"
    is_simulated: bool = False  # True for the simulated agent's resting orders


@dataclass
class Level:
    """All orders at a single price level on one side."""

    price: float
    queue: Deque[RestingOrder] = field(default_factory=deque)

    @property
    def total_size(self) -> float:
        return sum(o.size for o in self.queue)

    def is_empty(self) -> bool:
        return not self.queue or self.total_size <= 0


class OrderBook:
    """Two-sided limit order book.

    Bids stored sorted in DESCENDING price (best bid first).
    Asks stored sorted in ASCENDING price (best ask first).

    For O(log n) insertion we keep the level prices as a sorted list
    and the levels themselves in a dict. Bids use negated prices as
    the sort key so the same bisect logic works for both sides.
    """

    def __init__(self):
        self._bid_prices: List[float] = []  # ascending order of NEGATED prices
        self._ask_prices: List[float] = []  # ascending order of prices
        self._bids: Dict[float, Level] = {}
        self._asks: Dict[float, Level] = {}

    # -- introspection --------------------------------------------------

    def best_bid(self) -> Optional[Level]:
        # _bid_prices stores NEGATED prices in ascending order.
        # So the first entry has the smallest negated price = largest
        # actual price = the BEST bid.
        for neg in self._bid_prices:
            level = self._bids[-neg]
            if not level.is_empty():
                return level
        return None

    def best_ask(self) -> Optional[Level]:
        for p in self._ask_prices:
            level = self._asks[p]
            if not level.is_empty():
                return level
        return None

    def mid_price(self) -> Optional[float]:
        b = self.best_bid()
        a = self.best_ask()
        if b is None or a is None:
            return None
        return (b.price + a.price) / 2.0

    def half_spread(self) -> Optional[float]:
        b = self.best_bid()
        a = self.best_ask()
        if b is None or a is None:
            return None
        return (a.price - b.price) / 2.0

    def levels(self, side: str, depth: int = 10) -> List[Tuple[float, float]]:
        """Return up to `depth` (price, total_size) pairs from the touch outward."""
        out: List[Tuple[float, float]] = []
        if side == "bid":
            for neg in self._bid_prices:
                level = self._bids[-neg]
                if not level.is_empty():
                    out.append((level.price, level.total_size))
                    if len(out) >= depth:
                        break
        elif side == "ask":
            for p in self._ask_prices:
                level = self._asks[p]
                if not level.is_empty():
                    out.append((level.price, level.total_size))
                    if len(out) >= depth:
                        break
        else:
            raise ValueError(f"side must be 'bid' or 'ask', got {side!r}")
        return out

    # -- mutation -------------------------------------------------------

    def add_resting_order(self, order: RestingOrder) -> None:
        """Insert a resting order at its price level. New orders go to
        the BACK of the queue at that price."""
        if order.side == "bid":
            self._add_to_side(order, self._bid_prices, self._bids, negate=True)
        elif order.side == "ask":
            self._add_to_side(order, self._ask_prices, self._asks, negate=False)
        else:
            raise ValueError(f"order.side must be 'bid' or 'ask', got {order.side!r}")

    def _add_to_side(
        self,
        order: RestingOrder,
        price_list: List[float],
        levels: Dict[float, Level],
        negate: bool,
    ) -> None:
        key = -order.price if negate else order.price
        if order.price not in levels:
            levels[order.price] = Level(price=order.price)
            bisect.insort(price_list, key)
        levels[order.price].queue.append(order)

    def cancel_order(self, order_id: str) -> bool:
        """Remove an order by id. Returns True if found and removed.
        For simulation cancellations from the historical event stream."""
        for side_levels in (self._bids, self._asks):
            for price, level in side_levels.items():
                for o in level.queue:
                    if o.order_id == order_id:
                        level.queue.remove(o)
                        return True
        return False

    def consume_at_touch(
        self,
        side: str,
        size: float,
    ) -> List[Tuple[RestingOrder, float]]:
        """Walk the touch on the given side and consume up to `size`.

        side='ask' means we are BUYING (consuming asks). side='bid'
        means we are SELLING (consuming bids). Returns a list of
        (resting_order, fill_size) pairs in fill order. Resting orders
        are mutated in place (size decremented); fully filled orders
        are popped from the queue.

        This walks LEVELS in price priority; within a level it walks
        orders in FIFO arrival order. This is the price-time priority
        the matching engine enforces.
        """
        if side not in ("bid", "ask"):
            raise ValueError(f"side must be 'bid' or 'ask', got {side!r}")

        fills: List[Tuple[RestingOrder, float]] = []
        remaining = size

        # Choose the level iterator based on side
        def iter_levels():
            if side == "ask":
                for p in list(self._ask_prices):
                    if remaining <= 0:
                        break
                    yield self._asks[p]
            else:
                for neg in list(self._bid_prices):
                    if remaining <= 0:
                        break
                    yield self._bids[-neg]

        for level in iter_levels():
            while level.queue and remaining > 0:
                resting = level.queue[0]
                take = min(resting.size, remaining)
                fills.append((resting, take))
                resting.size -= take
                remaining -= take
                if resting.size <= 1e-12:
                    level.queue.popleft()
            if remaining <= 0:
                break

        return fills

    def total_size(self, side: str) -> float:
        if side == "bid":
            return sum(self._bids[p].total_size for p in self._bids)
        return sum(self._asks[p].total_size for p in self._asks)
