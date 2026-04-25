"""Four-channel cost decomposition.

Given a fill stream (any regime), compute the per-channel cost
aggregated to whatever level the caller wants: per-fill, per-trade, per
asset, per period, or grand total. The decomposition is mechanical;
the per-channel values are stored on each Fill and this module is
purely an aggregator.

Gate E from the validation spec: for any fill, the four channels must
sum to the total wedge between fill price and the frictionless reference
price within numerical tolerance. This module provides the check
function used by the validation pipeline.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Iterable, Tuple
import pandas as pd

from turtles.io.schemas import Fill, Trade, ParentOrder


@dataclass
class CostDecomposition:
    """Aggregated cost decomposition. All values in dollars."""

    spread:  float = 0.0
    impact:  float = 0.0
    queue:   float = 0.0
    adverse: float = 0.0

    @property
    def total(self) -> float:
        return self.spread + self.impact + self.queue + self.adverse

    def shares(self) -> Dict[str, float]:
        t = self.total
        if t == 0:
            return {"spread": 0.0, "impact": 0.0, "queue": 0.0, "adverse": 0.0}
        return {
            "spread":  self.spread / t,
            "impact":  self.impact / t,
            "queue":   self.queue / t,
            "adverse": self.adverse / t,
        }

    def __add__(self, other: "CostDecomposition") -> "CostDecomposition":
        return CostDecomposition(
            spread=self.spread + other.spread,
            impact=self.impact + other.impact,
            queue=self.queue + other.queue,
            adverse=self.adverse + other.adverse,
        )

    def as_dict(self) -> Dict[str, float]:
        return {
            "spread": self.spread, "impact": self.impact,
            "queue": self.queue, "adverse": self.adverse,
            "total": self.total,
        }


# ---------------------------------------------------------------------------
# Aggregators
# ---------------------------------------------------------------------------

def decompose_fill(fill: Fill) -> CostDecomposition:
    """Per-fill costs. Multiplies per-share figures by quantity."""
    q = fill.quantity
    return CostDecomposition(
        spread=fill.spread_cost * q,
        impact=fill.impact_cost * q,
        queue=fill.queue_loss * q,
        adverse=fill.adverse_selection * q,
    )


def decompose_fills(fills: Iterable[Fill]) -> CostDecomposition:
    total = CostDecomposition()
    for f in fills:
        total = total + decompose_fill(f)
    return total


def decompose_trades(trades: Iterable[Trade]) -> CostDecomposition:
    """Trade-level costs are stored as totals on the Trade object."""
    total = CostDecomposition()
    for t in trades:
        total = total + CostDecomposition(
            spread=t.spread_cost, impact=t.impact_cost,
            queue=t.queue_loss, adverse=t.adverse_selection,
        )
    return total


def decompose_by(
    trades: List[Trade],
    by: str,
) -> Dict[str, CostDecomposition]:
    """Group trades by an attribute and decompose each group.

    `by` is one of 'symbol', 'system', or any year/period derivation.
    For period grouping, pass 'year' and we'll bucket by close_time.year.
    """
    out: Dict[str, CostDecomposition] = {}
    for t in trades:
        if by == "symbol":
            key = t.symbol
        elif by == "system":
            key = t.system
        elif by == "year":
            key = str(t.close_time.year)
        elif by == "side":
            key = t.side
        else:
            raise ValueError(f"unknown grouping key: {by!r}")
        d = out.setdefault(key, CostDecomposition())
        out[key] = d + CostDecomposition(
            spread=t.spread_cost, impact=t.impact_cost,
            queue=t.queue_loss, adverse=t.adverse_selection,
        )
    return out


def decompose_to_frame(
    trades: List[Trade],
    by: Optional[str] = None,
) -> pd.DataFrame:
    """Tidy DataFrame of the decomposition, useful for export and plotting."""
    if by is None:
        d = decompose_trades(trades)
        rows = [{"group": "ALL", **d.as_dict(), **{f"share_{k}": v for k, v in d.shares().items()}}]
    else:
        groups = decompose_by(trades, by)
        rows = []
        for k, d in sorted(groups.items()):
            rows.append({
                "group": k,
                **d.as_dict(),
                **{f"share_{kk}": vv for kk, vv in d.shares().items()},
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Gate E: decomposition sum check
# ---------------------------------------------------------------------------

def check_decomposition_sum(
    fills: List[Fill],
    parent_orders: List[ParentOrder],
    panels: Dict[str, pd.DataFrame],
    tolerance_bps: float = 0.01,
) -> Tuple[bool, List[Tuple[int, float, float]]]:
    """Gate E: verify that the four channels on each fill sum to the
    total wedge between the fill price and the frictionless reference
    (next-bar open after the signal).

    Returns:
        (all_passed, list_of_violations)
        where each violation is (fill_index, observed_total_bps, expected_total_bps)

    The check is per-fill and uses the per-share quantities stored on
    the Fill. The frictionless reference is recomputed from the panel
    using the parent order's signal time to find the next bar's open.
    """
    indexed = {sym: df.index for sym, df in panels.items()}
    violations: List[Tuple[int, float, float]] = []

    for i, fill in enumerate(fills):
        po = parent_orders[fill.parent_order_idx]
        bars = panels.get(fill.symbol)
        if bars is None:
            continue
        index = indexed[fill.symbol]
        pos = index.searchsorted(po.timestamp, side="right")
        if pos >= len(index):
            continue
        ref_price = float(bars.iloc[pos]["open"])

        # Total cost in price units per share, signed against the order
        if fill.side == "buy":
            observed_per_share = fill.price - ref_price
        else:
            observed_per_share = ref_price - fill.price

        # Sum of channels (all positive, by convention)
        expected_per_share = (
            fill.spread_cost + fill.impact_cost
            + fill.queue_loss + fill.adverse_selection
        )

        # Convert both to bps for tolerance comparison
        if ref_price <= 0:
            continue
        observed_bps = (observed_per_share / ref_price) * 10000
        expected_bps = (expected_per_share / ref_price) * 10000

        if abs(observed_bps - expected_bps) > tolerance_bps:
            violations.append((i, observed_bps, expected_bps))

    return len(violations) == 0, violations
