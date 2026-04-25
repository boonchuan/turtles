"""Canonical data structures used across the pipeline.

The interfaces here are the contract between the agent, the execution
layers, and the downstream PnL/metrics stages. They are intentionally
thin: dataclasses with type hints, no behaviour.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Literal, Optional
from enum import Enum
import pandas as pd


Side = Literal["buy", "sell"]
Reason = Literal["entry_s1", "entry_s2", "pyramid", "stop", "exit"]
Regime = Literal["frictionless", "parametric", "matching_engine"]
SystemName = Literal["system1", "system2"]


@dataclass(frozen=True)
class ParentOrder:
    """Intent to trade. Emitted by the agent without execution knowledge."""

    timestamp: pd.Timestamp  # signal time (decision made on bar at this time)
    symbol: str
    side: Side
    quantity: float  # always positive; direction is on `side`
    reason: Reason
    unit_index: int  # 1..max_units for pyramiding
    n_value: float  # ATR (in price units) at signal time
    system: SystemName
    entry_price_ref: float  # close at signal time, for stop/pyramid bookkeeping
    run_id: str = "default"


@dataclass(frozen=True)
class Fill:
    """Actual execution event. Emitted by an execution layer."""

    parent_order_idx: int  # index into the parent_orders list
    timestamp: pd.Timestamp  # actual execution time
    symbol: str
    side: Side
    quantity: float
    price: float
    venue: str
    regime: Regime
    spread_cost: float = 0.0  # in price units, per share/contract
    impact_cost: float = 0.0
    queue_loss: float = 0.0
    adverse_selection: float = 0.0


@dataclass
class Trade:
    """A round trip: open fill(s) matched against close fill(s) by FIFO."""

    symbol: str
    system: SystemName
    side: Side  # direction of the open
    open_time: pd.Timestamp
    close_time: pd.Timestamp
    quantity: float
    open_price: float  # quantity-weighted across open fills
    close_price: float
    gross_pnl: float  # before any costs
    total_cost: float  # spread + impact + queue + adverse, summed over fills
    spread_cost: float = 0.0
    impact_cost: float = 0.0
    queue_loss: float = 0.0
    adverse_selection: float = 0.0
    open_reason: Reason = "entry_s1"
    close_reason: Reason = "exit"

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.total_cost

    @property
    def duration_bars(self) -> pd.Timedelta:
        return self.close_time - self.open_time


# ---------------------------------------------------------------------------
# Bar panel schema. We do not enforce a class here because bar data is
# typically held in a pandas DataFrame for vectorised operations; instead
# we provide a validator.
# ---------------------------------------------------------------------------

REQUIRED_BAR_COLUMNS = ["open", "high", "low", "close", "volume"]


def validate_bar_panel(df: pd.DataFrame, symbol: str = "<unknown>") -> None:
    """Assert that a bar panel meets the canonical schema.

    Raises ValueError on violation. Used at every stage boundary so that
    a bad input is caught at the boundary rather than mid-computation.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"{symbol}: index must be DatetimeIndex, got {type(df.index)}")
    missing = set(REQUIRED_BAR_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{symbol}: missing columns {missing}")
    if not df.index.is_monotonic_increasing:
        raise ValueError(f"{symbol}: index is not monotonically increasing")
    if df[REQUIRED_BAR_COLUMNS].isna().any().any():
        raise ValueError(f"{symbol}: contains NaN in OHLCV")
    bad = df[(df["high"] < df["low"]) | (df["high"] < df["open"]) | (df["high"] < df["close"])
             | (df["low"] > df["open"]) | (df["low"] > df["close"])]
    if len(bad) > 0:
        raise ValueError(f"{symbol}: {len(bad)} bars violate OHLC consistency (e.g. {bad.index[0]})")
