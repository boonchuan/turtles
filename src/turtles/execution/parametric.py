"""Parametric cost execution layer.

Closed-form cost model with three components:
  1. Commission: fixed per-contract or in basis points of notional
  2. Half-spread: paid on every fill, calibrated per asset class per period
  3. Impact: linear (default) or square-root in (order_notional / ADV)

Costs are stored on the Fill in price units per share/contract, NOT in
basis points. This keeps the downstream PnL accounting in price space
and avoids unit-conversion bugs at aggregation time.

Sign convention: spread_cost, impact_cost, queue_loss, and
adverse_selection are all stored as POSITIVE values representing the
dollars per share/contract the order paid. The PnL stage subtracts them
from gross PnL to produce net PnL.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Literal, Optional
import pandas as pd
import numpy as np

from turtles.io.schemas import ParentOrder, Fill


ImpactForm = Literal["linear", "sqrt"]


@dataclass
class ParametricCostConfig:
    """Cost parameters for one asset class.

    Different asset classes use different fee conventions, so we model
    commission flexibly. Exactly one of `commission_per_contract` or
    `commission_bps` should be set per asset class; the other is None.
    """

    # Commission (set ONE of these)
    commission_per_contract: Optional[float] = None  # USD per contract (futures)
    commission_bps: Optional[float] = None  # basis points of notional (crypto, equities)

    # Half-spread (paid on every fill)
    # Specified in price units (so for a $100 stock with a 1-cent half-spread,
    # this is 0.01). Calibration is per asset class per period; the value
    # here is a starting point that the calibration step overrides.
    half_spread_price: float = 0.0

    # Impact coefficient and form
    # Linear:  impact_bps = kappa * (notional / ADV) * 100
    # Sqrt:    impact_bps = kappa * sqrt(notional / ADV) * 100
    impact_kappa: float = 0.10
    impact_form: ImpactForm = "linear"

    # ADV lookback in bars (typically days)
    adv_lookback: int = 20


@dataclass
class ParametricExecutionConfig:
    """Top-level config: per-asset-class cost params plus global settings."""

    by_asset_class: Dict[str, ParametricCostConfig] = field(default_factory=dict)
    default: ParametricCostConfig = field(default_factory=ParametricCostConfig)

    # Mapping from symbol -> asset class for cost lookup.
    # If a symbol is missing, the default config applies.
    symbol_to_asset_class: Dict[str, str] = field(default_factory=dict)

    # Per-symbol overrides (typically populated by calibration). Takes
    # precedence over by_asset_class. The half-spread and impact kappa
    # in these overrides are the calibrated values; commission falls
    # back to the asset-class default if not set on the override.
    by_symbol: Dict[str, ParametricCostConfig] = field(default_factory=dict)

    def get(self, symbol: str) -> ParametricCostConfig:
        # Per-symbol override wins
        if symbol in self.by_symbol:
            return self.by_symbol[symbol]
        ac = self.symbol_to_asset_class.get(symbol)
        if ac is None:
            return self.default
        return self.by_asset_class.get(ac, self.default)

    def apply_calibration(self, artifact) -> None:
        """Populate by_symbol from a CalibrationArtifact.

        Imported lazily to avoid a circular import; calibration lives
        in pipeline/ and depends on this module via the executor.
        """
        for sym, cal in artifact.symbols.items():
            base = self.get(sym)  # inherit commission, impact form, etc.
            self.by_symbol[sym] = ParametricCostConfig(
                commission_per_contract=base.commission_per_contract,
                commission_bps=base.commission_bps,
                half_spread_price=cal.half_spread_price,
                impact_kappa=cal.impact_kappa,
                impact_form=cal.impact_form,
                adv_lookback=base.adv_lookback,
            )


def _compute_adv(bars: pd.DataFrame, lookback: int) -> pd.Series:
    """Trailing average daily dollar volume in price * volume units."""
    dollar_vol = bars["close"] * bars["volume"]
    return dollar_vol.rolling(lookback, min_periods=max(1, lookback // 2)).mean()


def execute_parametric(
    parent_orders: List[ParentOrder],
    panels: Dict[str, pd.DataFrame],
    cost_config: ParametricExecutionConfig,
    venue: str = "synthetic",
) -> List[Fill]:
    """Fill each parent order at next-bar open, applying the cost model.

    The realised execution price is:
        buy:  next_open + half_spread + impact_per_share + commission_per_share
        sell: next_open - half_spread - impact_per_share - commission_per_share

    Costs are stored as positive values; the sign of how they affect PnL
    is handled in the PnL stage via `gross_pnl - total_cost`.
    """
    fills: List[Fill] = []

    # Pre-compute ADV per panel so we don't recompute per order
    adv_by_symbol: Dict[str, pd.Series] = {}
    for sym, df in panels.items():
        cfg = cost_config.get(sym)
        adv_by_symbol[sym] = _compute_adv(df, cfg.adv_lookback)

    indexed = {sym: df.index for sym, df in panels.items()}

    for idx, po in enumerate(parent_orders):
        bars = panels.get(po.symbol)
        if bars is None:
            continue
        index = indexed[po.symbol]
        pos = index.searchsorted(po.timestamp, side="right")
        if pos >= len(index):
            continue

        next_bar = bars.iloc[pos]
        ref_price = float(next_bar["open"])
        cfg = cost_config.get(po.symbol)

        # ---- Half-spread (per share, in price units) ------------------
        spread_per_share = cfg.half_spread_price

        # ---- Impact (per share, in price units) -----------------------
        notional = po.quantity * ref_price
        adv = adv_by_symbol[po.symbol].iloc[pos]
        if not np.isfinite(adv) or adv <= 0:
            # Without ADV we cannot compute impact; treat it as zero and
            # carry on. The decomposition will reflect this.
            impact_bps = 0.0
        else:
            ratio = notional / adv
            if cfg.impact_form == "linear":
                impact_bps = cfg.impact_kappa * ratio * 100.0
            elif cfg.impact_form == "sqrt":
                impact_bps = cfg.impact_kappa * np.sqrt(ratio) * 100.0
            else:
                raise ValueError(f"unknown impact_form: {cfg.impact_form!r}")
        impact_per_share = (impact_bps / 10000.0) * ref_price

        # ---- Commission (per share, in price units) -------------------
        if cfg.commission_per_contract is not None:
            commission_per_share = cfg.commission_per_contract
        elif cfg.commission_bps is not None:
            commission_per_share = (cfg.commission_bps / 10000.0) * ref_price
        else:
            commission_per_share = 0.0

        # Effective fill price: costs push the price against the order
        if po.side == "buy":
            fill_price = ref_price + spread_per_share + impact_per_share + commission_per_share
        else:
            fill_price = ref_price - spread_per_share - impact_per_share - commission_per_share

        # Stash commission inside spread_cost for accounting parity with
        # the matching-engine regime, which does not have a separate
        # commission channel. The four-channel decomposition (spread,
        # impact, queue, adverse) is what the paper reports; commissions
        # in the parametric regime are folded into the spread channel
        # because they are paid per fill and have the same first-order
        # behaviour. This is a documented choice; the alternative would
        # be a fifth channel for commission, which we may add in v2.
        fills.append(Fill(
            parent_order_idx=idx,
            timestamp=index[pos],
            symbol=po.symbol,
            side=po.side,
            quantity=po.quantity,
            price=fill_price,
            venue=venue,
            regime="parametric",
            spread_cost=spread_per_share + commission_per_share,
            impact_cost=impact_per_share,
            queue_loss=0.0,         # mechanically zero in this regime
            adverse_selection=0.0,  # mechanically zero in this regime
        ))

    return fills


# ---------------------------------------------------------------------------
# Default cost configurations matching the spec's TOML reference
# ---------------------------------------------------------------------------

def default_cost_config() -> ParametricExecutionConfig:
    """Starting-point cost parameters mirroring configs/main.toml.

    Real numbers come from the calibration stage. These defaults exist
    so a fresh checkout produces a reasonable cost model without any
    additional setup.
    """
    cfg = ParametricExecutionConfig()
    cfg.by_asset_class = {
        "futures_equity": ParametricCostConfig(
            commission_per_contract=1.50,
            half_spread_price=0.25,  # ES tick is 0.25
            impact_kappa=0.10,
            impact_form="linear",
        ),
        "futures_commodity": ParametricCostConfig(
            commission_per_contract=2.00,
            half_spread_price=0.01,
            impact_kappa=0.15,
            impact_form="linear",
        ),
        "fx": ParametricCostConfig(
            commission_bps=0.5,  # 0.5 bps round trip
            half_spread_price=0.00002,  # 0.2 pips on EURUSD-like
            impact_kappa=0.05,
            impact_form="linear",
        ),
        "crypto": ParametricCostConfig(
            commission_bps=5.0,  # Bitfinex tier-0 taker
            half_spread_price=0.0,  # spread captured via half_spread_bps; for crypto we use bps
            impact_kappa=0.50,
            impact_form="linear",
        ),
    }
    return cfg
