"""Execution policy: parent order -> child orders.

This is the architectural seam between Paper 1 and Paper 2. Paper 1
uses a single, mechanical policy (MarketableLimitAtTouch). Paper 2
swaps in adaptive/agentic policies. The matching engine, the cost
decomposition, and the metrics are unchanged.

A policy receives:
  - the parent order
  - a snapshot of the order book at submission time
  - the current simulation time

and returns a sequence of ChildOrder objects that the matching engine
will then process. For the simple v1 policy, this is a single
marketable limit order that crosses the touch.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

from turtles.io.schemas import ParentOrder
from turtles.engine.book import OrderBook


@dataclass
class ChildOrder:
    """A single order submitted to the matching engine."""

    parent_order_idx: int
    timestamp: float  # submission time
    side: str  # "bid" or "ask"
    quantity: float
    limit_price: float  # marketable limits cross the touch by setting limit at/through it
    order_type: str = "marketable_limit"
    tag: str = ""  # free-form annotation for policy diagnostics


class ExecutionPolicy(ABC):
    """Abstract policy. Subclass to implement Paper 2 variants."""

    name: str = "abstract"

    @abstractmethod
    def translate(
        self,
        parent_order: ParentOrder,
        parent_idx: int,
        book: OrderBook,
        time: float,
    ) -> List[ChildOrder]:
        """Convert a parent order to one or more child orders."""
        ...


class MarketableLimitAtTouch(ExecutionPolicy):
    """Paper 1's policy: a single marketable limit at the far touch.

    For a buy: limit price = best ask (the order will cross immediately
    and walk the book until filled). For a sell: limit price = best bid.

    If the relevant touch is empty, the order is rejected (returned as
    a zero-quantity child so the executor records the rejection).
    """

    name = "marketable_limit_at_touch"

    def translate(
        self,
        parent_order: ParentOrder,
        parent_idx: int,
        book: OrderBook,
        time: float,
    ) -> List[ChildOrder]:
        if parent_order.side == "buy":
            target = book.best_ask()
            if target is None:
                return [ChildOrder(
                    parent_order_idx=parent_idx, timestamp=time,
                    side="ask", quantity=0.0, limit_price=0.0,
                    tag="rejected_no_ask",
                )]
            return [ChildOrder(
                parent_order_idx=parent_idx, timestamp=time,
                side="ask",  # we consume the ASK side when buying
                quantity=parent_order.quantity,
                limit_price=target.price,
            )]
        else:  # sell
            target = book.best_bid()
            if target is None:
                return [ChildOrder(
                    parent_order_idx=parent_idx, timestamp=time,
                    side="bid", quantity=0.0, limit_price=0.0,
                    tag="rejected_no_bid",
                )]
            return [ChildOrder(
                parent_order_idx=parent_idx, timestamp=time,
                side="bid",
                quantity=parent_order.quantity,
                limit_price=target.price,
            )]
