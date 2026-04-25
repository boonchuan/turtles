"""Parametric book reconstruction.

Where real depth-of-book data is unavailable, build a synthetic L-level
book from bar (OHLCV) data. The reconstruction is deliberately spare:
its purpose is to provide a defensible baseline against which real-book
results can be compared, NOT to be a faithful microstructure model.

Construction:
  - Mid-price = (high + low) / 2 of the bar
  - Half-spread = configured h(s,t) (taken from parametric calibration)
  - Top-of-book size on each side = phi * (volume / ticks_per_bar)
  - Sizes at level k (0-indexed from touch) decay geometrically: size_k = size_0 * delta^k
"""

from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
import numpy as np

from turtles.engine.book import OrderBook, RestingOrder


@dataclass
class ParametricBookConfig:
    depth_levels: int = 10
    size_decay: float = 0.7  # geometric decay across levels
    top_size_fraction: float = 0.05  # phi: top size = phi * volume / ticks
    half_spread_price: float = 0.01  # in price units
    tick_size: float = 0.01  # price increment between levels


def build_parametric_book(
    bar: pd.Series,
    cfg: ParametricBookConfig,
    timestamp: float,
) -> OrderBook:
    """Reconstruct a synthetic order book from a single bar.

    The resulting book has `cfg.depth_levels` levels per side, with
    geometric size decay. Mid-price is derived from the bar's high/low.
    """
    book = OrderBook()
    mid = (float(bar["high"]) + float(bar["low"])) / 2.0
    best_bid_price = mid - cfg.half_spread_price
    best_ask_price = mid + cfg.half_spread_price

    # Volume-derived top size. Avoid divide-by-zero.
    bar_range = max(float(bar["high"]) - float(bar["low"]), cfg.tick_size)
    ticks_in_bar = max(1.0, bar_range / cfg.tick_size)
    bar_vol = float(bar.get("volume", 0.0))
    top_size = cfg.top_size_fraction * bar_vol / ticks_in_bar
    if top_size <= 0:
        # Fall back to a small but positive size so the book is usable.
        top_size = 1.0

    for k in range(cfg.depth_levels):
        size = top_size * (cfg.size_decay ** k)
        if size <= 0:
            break
        bid_price = best_bid_price - k * cfg.tick_size
        ask_price = best_ask_price + k * cfg.tick_size
        if bid_price > 0:
            book.add_resting_order(RestingOrder(
                order_id=f"param_bid_{k}",
                arrival_time=timestamp - 1.0,  # all parametric orders pre-existing
                price=bid_price,
                size=size,
                side="bid",
                is_simulated=False,
            ))
        book.add_resting_order(RestingOrder(
            order_id=f"param_ask_{k}",
            arrival_time=timestamp - 1.0,
            price=ask_price,
            size=size,
            side="ask",
            is_simulated=False,
        ))
    return book
