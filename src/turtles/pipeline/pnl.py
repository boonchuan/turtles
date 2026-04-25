"""Trade reconstruction (FIFO) and equity curve.

Groups fills into round trips per (symbol, system) using FIFO matching.
A "trade" begins when a position is opened and ends when it is fully
closed. Pyramid additions extend the open side; partial closes match
against the earliest open units.

The Turtle system as implemented closes all units simultaneously (on
stop or on opposite-direction breakout), so the FIFO logic is rarely
exercised in its general form, but we implement it generally so that
variants and partial-exit extensions work.
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import List, Dict, Tuple, Iterator
import pandas as pd

from turtles.io.schemas import Fill, Trade, ParentOrder


@dataclass
class _OpenLeg:
    """A unit of an open position waiting to be matched against a close."""
    timestamp: pd.Timestamp
    quantity: float
    price: float
    spread_cost: float
    impact_cost: float
    queue_loss: float
    adverse_selection: float
    open_reason: str


def reconstruct_trades(
    parent_orders: List[ParentOrder],
    fills: List[Fill],
) -> List[Trade]:
    """Walk the fill stream in time order and produce a list of Trades.

    Fills are grouped by (symbol, system); the parent_orders list
    provides the system tag and the open/close reason for each fill.
    """
    # Build a parent-order lookup
    po_by_idx = {i: po for i, po in enumerate(parent_orders)}

    # Group fills by (symbol, system), preserving time order
    grouped: Dict[Tuple[str, str], List[Tuple[Fill, ParentOrder]]] = {}
    for f in sorted(fills, key=lambda x: x.timestamp):
        po = po_by_idx.get(f.parent_order_idx)
        if po is None:
            continue
        key = (f.symbol, po.system)
        grouped.setdefault(key, []).append((f, po))

    trades: List[Trade] = []
    for (symbol, system), seq in grouped.items():
        trades.extend(_reconstruct_one(symbol, system, seq))
    return trades


def _reconstruct_one(
    symbol: str,
    system: str,
    seq: List[Tuple[Fill, ParentOrder]],
) -> List[Trade]:
    """FIFO match for a single (symbol, system)."""
    open_legs: deque[_OpenLeg] = deque()
    open_side: str = ""  # "buy" => long, "sell" => short
    trades: List[Trade] = []

    for f, po in seq:
        if not open_legs:
            # Opening a new position
            open_side = f.side
            open_legs.append(_OpenLeg(
                timestamp=f.timestamp, quantity=f.quantity, price=f.price,
                spread_cost=f.spread_cost * f.quantity,
                impact_cost=f.impact_cost * f.quantity,
                queue_loss=f.queue_loss * f.quantity,
                adverse_selection=f.adverse_selection * f.quantity,
                open_reason=po.reason,
            ))
            continue

        if f.side == open_side:
            # Pyramid: same direction, add to the open legs
            open_legs.append(_OpenLeg(
                timestamp=f.timestamp, quantity=f.quantity, price=f.price,
                spread_cost=f.spread_cost * f.quantity,
                impact_cost=f.impact_cost * f.quantity,
                queue_loss=f.queue_loss * f.quantity,
                adverse_selection=f.adverse_selection * f.quantity,
                open_reason=po.reason,
            ))
        else:
            # Closing fill (full or partial). Match against the earliest open legs.
            close_qty_remaining = f.quantity
            # We aggregate one Trade per open leg consumed in this close;
            # alternatively, we can aggregate to a single Trade with a
            # quantity-weighted open price. We choose the latter: one
            # Trade per closing event, summarising all legs it closes.
            matched_qty = 0.0
            sum_open_notional = 0.0
            sum_open_costs = {"spread": 0.0, "impact": 0.0, "queue": 0.0, "adverse": 0.0}
            first_open_ts = None
            first_open_reason = "entry_s1"

            while close_qty_remaining > 1e-12 and open_legs:
                leg = open_legs[0]
                take = min(leg.quantity, close_qty_remaining)
                if first_open_ts is None:
                    first_open_ts = leg.timestamp
                    first_open_reason = leg.open_reason
                matched_qty += take
                sum_open_notional += take * leg.price
                # Costs are stored as totals on the leg; pro-rate them.
                frac = take / leg.quantity if leg.quantity > 0 else 0.0
                sum_open_costs["spread"] += leg.spread_cost * frac
                sum_open_costs["impact"] += leg.impact_cost * frac
                sum_open_costs["queue"] += leg.queue_loss * frac
                sum_open_costs["adverse"] += leg.adverse_selection * frac
                leg.quantity -= take
                leg.spread_cost *= (1.0 - frac)
                leg.impact_cost *= (1.0 - frac)
                leg.queue_loss *= (1.0 - frac)
                leg.adverse_selection *= (1.0 - frac)
                close_qty_remaining -= take
                if leg.quantity <= 1e-12:
                    open_legs.popleft()

            if matched_qty <= 0:
                continue

            avg_open_price = sum_open_notional / matched_qty
            close_price = f.price

            # Direction-adjusted gross PnL
            if open_side == "buy":
                gross_pnl = (close_price - avg_open_price) * matched_qty
            else:
                gross_pnl = (avg_open_price - close_price) * matched_qty

            close_costs_total = (
                f.spread_cost + f.impact_cost + f.queue_loss + f.adverse_selection
            ) * matched_qty
            open_costs_total = sum(sum_open_costs.values())

            trade_side: str = open_side  # type: ignore
            trades.append(Trade(
                symbol=symbol,
                system=system,  # type: ignore
                side=trade_side,  # type: ignore
                open_time=first_open_ts or f.timestamp,
                close_time=f.timestamp,
                quantity=matched_qty,
                open_price=avg_open_price,
                close_price=close_price,
                gross_pnl=gross_pnl,
                total_cost=close_costs_total + open_costs_total,
                spread_cost=sum_open_costs["spread"] + f.spread_cost * matched_qty,
                impact_cost=sum_open_costs["impact"] + f.impact_cost * matched_qty,
                queue_loss=sum_open_costs["queue"] + f.queue_loss * matched_qty,
                adverse_selection=(
                    sum_open_costs["adverse"] + f.adverse_selection * matched_qty
                ),
                open_reason=first_open_reason,  # type: ignore
                close_reason=po.reason,
            ))

            if not open_legs:
                open_side = ""

    return trades


def equity_curve(
    trades: List[Trade],
    initial_capital: float,
    timeline: pd.DatetimeIndex,
) -> pd.Series:
    """Build an equity curve indexed on `timeline`. PnL accrues on each
    trade's close_time and is constant between closes."""
    pnl_by_close = {}
    for t in trades:
        pnl_by_close[t.close_time] = pnl_by_close.get(t.close_time, 0.0) + t.net_pnl

    equity = pd.Series(0.0, index=timeline)
    for ts, pnl in sorted(pnl_by_close.items()):
        # Find the first index entry >= ts
        pos = timeline.searchsorted(ts, side="left")
        if pos < len(timeline):
            equity.iloc[pos] += pnl
    equity = equity.cumsum() + initial_capital
    return equity
