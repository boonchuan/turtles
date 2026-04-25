"""Matching engine and the executor that wires it into the pipeline.

The engine processes child orders against an order book and emits raw
fills. The executor wraps this with: parametric book reconstruction
(when real book data is unavailable), the four-channel cost
decomposition, and translation into the canonical Fill schema.

Cost decomposition for a matching-engine fill:
  - spread_cost:    half-spread paid at the moment of execution
  - impact_cost:    VWAP - touch_price at submission (per share, signed
                    against the order direction)
  - queue_loss:     VWAP - counterfactual_front_of_queue_VWAP. Captures
                    what the order paid for being behind other orders
                    in the queue. In the parametric-book regime this is
                    zero by construction (no queue ahead of the
                    simulated order). It becomes non-zero when real book
                    data is consumed.
  - adverse_select: post-fill mark-out at horizon h. Computed AFTER the
                    fill using subsequent mid-prices. Stored as
                    POSITIVE if the price moved against the fill (i.e.
                    bad) so the sign convention matches the other
                    channels.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import pandas as pd
import numpy as np

from turtles.io.schemas import ParentOrder, Fill
from turtles.engine.book import OrderBook, RestingOrder
from turtles.engine.policy import ExecutionPolicy, MarketableLimitAtTouch, ChildOrder
from turtles.engine.parametric_book import ParametricBookConfig, build_parametric_book


# ---------------------------------------------------------------------------
# Raw fill: matching engine's output, before cost decomposition
# ---------------------------------------------------------------------------

@dataclass
class RawFill:
    """One leg of an execution: a single resting order's contribution."""
    child_order_idx: int
    parent_order_idx: int
    timestamp: float
    side: str  # the side we CONSUMED (bid means we sold, ask means we bought)
    quantity: float
    price: float
    counterparty_order_id: str
    counterparty_was_simulated: bool = False


# ---------------------------------------------------------------------------
# Matching engine
# ---------------------------------------------------------------------------

class MatchingEngine:
    """Simple price-time-priority matching engine.

    process_child_order(order, book, time) returns a list of RawFills,
    one per resting order consumed. The book is mutated in place.
    """

    def process_child_order(
        self,
        child: ChildOrder,
        book: OrderBook,
        time: float,
    ) -> List[RawFill]:
        if child.quantity <= 0:
            return []

        # The child consumes the SIDE specified. For a marketable_limit
        # we walk the book up to the limit_price.
        consumed_side = child.side  # "bid" we sell into; "ask" we buy from

        # Filter levels by limit price: do not cross past it.
        # For asks: only consume levels with price <= limit_price.
        # For bids: only consume levels with price >= limit_price.
        # We do this by walking and stopping when the next level is
        # outside the limit.
        fills: List[RawFill] = []
        remaining = child.quantity

        if consumed_side == "ask":
            # Buying: walk asks ascending while price <= limit
            while remaining > 0:
                level = book.best_ask()
                if level is None or level.price > child.limit_price + 1e-12:
                    break
                # Consume orders FIFO at this level, up to remaining
                while level.queue and remaining > 0:
                    resting = level.queue[0]
                    take = min(resting.size, remaining)
                    fills.append(RawFill(
                        child_order_idx=-1,  # set by executor
                        parent_order_idx=child.parent_order_idx,
                        timestamp=time,
                        side="ask",
                        quantity=take,
                        price=resting.price,
                        counterparty_order_id=resting.order_id,
                        counterparty_was_simulated=resting.is_simulated,
                    ))
                    resting.size -= take
                    remaining -= take
                    if resting.size <= 1e-12:
                        level.queue.popleft()
                if level.is_empty():
                    # Move past this exhausted level next iteration
                    continue
        elif consumed_side == "bid":
            # Selling: walk bids descending while price >= limit
            while remaining > 0:
                level = book.best_bid()
                if level is None or level.price < child.limit_price - 1e-12:
                    break
                while level.queue and remaining > 0:
                    resting = level.queue[0]
                    take = min(resting.size, remaining)
                    fills.append(RawFill(
                        child_order_idx=-1,
                        parent_order_idx=child.parent_order_idx,
                        timestamp=time,
                        side="bid",
                        quantity=take,
                        price=resting.price,
                        counterparty_order_id=resting.order_id,
                        counterparty_was_simulated=resting.is_simulated,
                    ))
                    resting.size -= take
                    remaining -= take
                    if resting.size <= 1e-12:
                        level.queue.popleft()
                if level.is_empty():
                    continue
        else:
            raise ValueError(f"unknown child side {consumed_side!r}")

        return fills


# ---------------------------------------------------------------------------
# Executor (the public interface used by the pipeline)
# ---------------------------------------------------------------------------

@dataclass
class MatchingEngineConfig:
    """Configuration for the matching-engine executor."""

    parametric_book: ParametricBookConfig = field(default_factory=ParametricBookConfig)
    policy: Optional[ExecutionPolicy] = None  # defaults to MarketableLimitAtTouch
    # Adverse-selection mark-out horizon, in number of bars after the fill.
    mark_out_horizon_bars: int = 1
    venue: str = "synthetic"
    # Per-symbol half-spread (price units), populated by calibration.
    # Overrides parametric_book.half_spread_price when present.
    half_spread_by_symbol: Dict[str, float] = field(default_factory=dict)
    # Optional book source. When None, the executor builds a parametric
    # book inline using parametric_book + half_spread_by_symbol (the
    # historical behaviour). When set, the source provides the book.
    # This is the seam through which the real depth-of-book backend
    # is wired in: pass a RealBookSource or HybridBookSource here.
    book_source: Optional[object] = None  # BookSource; not annotated to avoid circular import

    def __post_init__(self):
        if self.policy is None:
            self.policy = MarketableLimitAtTouch()

    def apply_calibration(self, artifact) -> None:
        """Populate half_spread_by_symbol from a CalibrationArtifact."""
        for sym, cal in artifact.symbols.items():
            self.half_spread_by_symbol[sym] = cal.half_spread_price

    def book_config_for(self, symbol: str) -> ParametricBookConfig:
        """Return a ParametricBookConfig with the per-symbol half-spread
        substituted in if available, else the default."""
        if symbol in self.half_spread_by_symbol:
            base = self.parametric_book
            return ParametricBookConfig(
                depth_levels=base.depth_levels,
                size_decay=base.size_decay,
                top_size_fraction=base.top_size_fraction,
                half_spread_price=self.half_spread_by_symbol[symbol],
                tick_size=base.tick_size,
            )
        return self.parametric_book


def execute_matching_engine(
    parent_orders: List[ParentOrder],
    panels: Dict[str, pd.DataFrame],
    config: Optional[MatchingEngineConfig] = None,
) -> List[Fill]:
    """Process parent orders through the matching engine.

    For each parent order:
      1. Find the next bar after the signal (look-ahead protection).
      2. Build a parametric book at that bar (real-book mode would
         instead consume historical depth-of-book data here).
      3. Translate parent -> child orders via the execution policy.
      4. Run the engine on the book; collect raw fills.
      5. Compute the four cost components and build a canonical Fill.
    """
    cfg = config or MatchingEngineConfig()
    engine = MatchingEngine()

    fills_out: List[Fill] = []

    for idx, po in enumerate(parent_orders):
        bars = panels.get(po.symbol)
        if bars is None:
            continue
        index = bars.index
        pos = index.searchsorted(po.timestamp, side="right")
        if pos >= len(index):
            continue
        next_bar = bars.iloc[pos]
        next_ts = index[pos]

        # ---- Build (or fetch) the book at submission time ----
        venue_tag = cfg.venue
        if cfg.book_source is not None:
            book = cfg.book_source.book_at(po.symbol, next_ts, next_bar)
            if book is None:
                # No book available at this timestamp; skip this fill.
                continue
            # If hybrid, record which source was used
            src_used = getattr(cfg.book_source, "last_source_used", {})
            tag = src_used.get((po.symbol, next_ts))
            if tag is not None:
                venue_tag = f"{cfg.venue}:{tag}"
            elif hasattr(cfg.book_source, "name"):
                venue_tag = f"{cfg.venue}:{cfg.book_source.name}"
        else:
            book = build_parametric_book(
                next_bar, cfg.book_config_for(po.symbol),
                timestamp=float(next_ts.timestamp()),
            )

        pre_mid = book.mid_price()
        pre_half_spread = book.half_spread()
        pre_best_bid = book.best_bid()
        pre_best_ask = book.best_ask()
        if pre_mid is None:
            continue

        # ---- Translate parent -> child orders via the policy ----
        children = cfg.policy.translate(
            po, parent_idx=idx, book=book,
            time=float(next_ts.timestamp()),
        )

        # Process every child and aggregate raw fills
        all_raw: List[RawFill] = []
        for child in children:
            raw = engine.process_child_order(
                child, book, time=float(next_ts.timestamp()),
            )
            all_raw.extend(raw)

        if not all_raw:
            continue  # rejected or no liquidity

        # Aggregate to a single Fill with quantity-weighted avg price
        total_qty = sum(r.quantity for r in all_raw)
        if total_qty <= 0:
            continue
        vwap = sum(r.quantity * r.price for r in all_raw) / total_qty

        # ----- Cost decomposition (per share) -----
        # Spread: half-spread on the touched side at submission
        spread_per_share = pre_half_spread if pre_half_spread is not None else 0.0

        # Impact: VWAP minus touch price (signed against the order)
        if po.side == "buy":
            touch_price = pre_best_ask.price if pre_best_ask else vwap
            impact_per_share = max(0.0, vwap - touch_price)
        else:
            touch_price = pre_best_bid.price if pre_best_bid else vwap
            impact_per_share = max(0.0, touch_price - vwap)

        # Queue loss: structurally zero for AGGRESSIVE/marketable orders
        # such as MarketableLimitAtTouch (the Paper 1 policy). An
        # aggressive order takes liquidity by crossing the spread; it
        # does not wait in a queue. Queue cost only binds for PASSIVE
        # policies that rest at the touch and earn the spread, where
        # the cost is "did my passive order get filled before someone
        # else's resting order at the same price?" Those policies will
        # populate this channel when they are added in Paper 2.
        #
        # Implementation note: a passive policy would need to extend
        # the engine to track which resting orders are simulated and
        # measure how much of the simulated passive order gets filled
        # by incoming aggressive flow before it would have, given its
        # arrival time and queue position. That accounting lives on
        # the policy + engine pair, not here.
        queue_per_share = 0.0

        # Adverse selection: mark-out at horizon. We use the mid-price
        # cfg.mark_out_horizon_bars bars after the fill bar.
        h = cfg.mark_out_horizon_bars
        mark_out_pos = pos + h
        if mark_out_pos < len(bars):
            mark_out_bar = bars.iloc[mark_out_pos]
            mark_out_mid = (float(mark_out_bar["high"]) + float(mark_out_bar["low"])) / 2.0
            if po.side == "buy":
                # If price went UP after we bought, that's not adverse;
                # it's good for us. Adverse = price went DOWN after buy.
                # We want POSITIVE when adverse, so:
                #   adverse_per_share = max(0, fill_price - mark_out_mid)
                adverse_per_share = max(0.0, vwap - mark_out_mid)
            else:
                # For a sell, adverse = price went UP after we sold.
                adverse_per_share = max(0.0, mark_out_mid - vwap)
        else:
            adverse_per_share = 0.0

        fills_out.append(Fill(
            parent_order_idx=idx,
            timestamp=next_ts,
            symbol=po.symbol,
            side=po.side,
            quantity=total_qty,
            price=vwap,
            venue=venue_tag,
            regime="matching_engine",
            spread_cost=spread_per_share,
            impact_cost=impact_per_share,
            queue_loss=queue_per_share,
            adverse_selection=adverse_per_share,
        ))

    return fills_out
