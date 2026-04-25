"""Frictionless execution layer.

Fills the entire parent quantity at the open of the bar immediately
following the signal. No spread, no impact, no queue, no adverse
selection. This is the literature-default benchmark and is the regime
that should reproduce published Turtle results.
"""

from __future__ import annotations
from typing import List, Dict
import pandas as pd

from turtles.io.schemas import ParentOrder, Fill


def execute_frictionless(
    parent_orders: List[ParentOrder],
    panels: Dict[str, pd.DataFrame],
    venue: str = "synthetic",
) -> List[Fill]:
    """Fill each parent order at the next bar's open after the signal."""
    fills: List[Fill] = []

    # Pre-index the panels for fast next-bar lookup
    indexed = {sym: df.index for sym, df in panels.items()}

    for idx, po in enumerate(parent_orders):
        bars = panels.get(po.symbol)
        if bars is None:
            continue
        index = indexed[po.symbol]
        # searchsorted to find the insertion point of po.timestamp
        pos = index.searchsorted(po.timestamp, side="right")
        if pos >= len(index):
            # No next bar to fill on; skip
            continue
        fill_ts = index[pos]
        fill_price = float(bars.iloc[pos]["open"])
        fills.append(Fill(
            parent_order_idx=idx,
            timestamp=fill_ts,
            symbol=po.symbol,
            side=po.side,
            quantity=po.quantity,
            price=fill_price,
            venue=venue,
            regime="frictionless",
            spread_cost=0.0,
            impact_cost=0.0,
            queue_loss=0.0,
            adverse_selection=0.0,
        ))
    return fills
