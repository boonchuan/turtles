"""Performance metrics computed from an equity curve and trade list."""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List
import numpy as np
import pandas as pd

from turtles.io.schemas import Trade


@dataclass
class Metrics:
    annualised_return: float
    annualised_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    hit_rate: float
    avg_win_loss_ratio: float
    n_trades: int
    total_return: float
    final_equity: float
    initial_equity: float

    def as_dict(self) -> dict:
        return asdict(self)


def _annualisation_factor(timeline: pd.DatetimeIndex) -> float:
    """Infer trading periods per year from the timeline frequency."""
    if len(timeline) < 2:
        return 252.0
    dt = (timeline[-1] - timeline[0]).total_seconds() / max(1, len(timeline) - 1)
    seconds_per_year = 365.25 * 24 * 3600
    return seconds_per_year / dt


def compute_metrics(equity: pd.Series, trades: List[Trade]) -> Metrics:
    if len(equity) < 2:
        return Metrics(
            annualised_return=0.0, annualised_volatility=0.0, sharpe_ratio=0.0,
            sortino_ratio=0.0, max_drawdown=0.0, calmar_ratio=0.0, hit_rate=0.0,
            avg_win_loss_ratio=0.0, n_trades=len(trades), total_return=0.0,
            final_equity=float(equity.iloc[-1]) if len(equity) else 0.0,
            initial_equity=float(equity.iloc[0]) if len(equity) else 0.0,
        )

    initial = float(equity.iloc[0])
    final = float(equity.iloc[-1])
    total_return = (final / initial) - 1.0

    # Daily returns from the equity curve
    rets = equity.pct_change().fillna(0.0)
    apy_factor = _annualisation_factor(equity.index)

    if rets.std() > 0:
        sharpe = float(rets.mean() / rets.std() * np.sqrt(apy_factor))
    else:
        sharpe = 0.0

    downside = rets[rets < 0]
    if len(downside) > 0 and downside.std() > 0:
        sortino = float(rets.mean() / downside.std() * np.sqrt(apy_factor))
    else:
        sortino = 0.0

    n_periods = len(rets)
    if n_periods > 0:
        ann_ret = (1.0 + total_return) ** (apy_factor / n_periods) - 1.0
    else:
        ann_ret = 0.0
    ann_vol = float(rets.std() * np.sqrt(apy_factor))

    # Drawdown
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    max_dd = float(drawdown.min())  # negative
    calmar = (ann_ret / abs(max_dd)) if max_dd < 0 else 0.0

    # Trade-level stats
    if trades:
        wins = [t for t in trades if t.net_pnl > 0]
        losses = [t for t in trades if t.net_pnl < 0]
        hit_rate = len(wins) / len(trades)
        if losses:
            avg_win = np.mean([t.net_pnl for t in wins]) if wins else 0.0
            avg_loss = np.mean([t.net_pnl for t in losses])
            wl = float(abs(avg_win / avg_loss)) if avg_loss != 0 else 0.0
        else:
            wl = 0.0
    else:
        hit_rate = 0.0
        wl = 0.0

    return Metrics(
        annualised_return=float(ann_ret),
        annualised_volatility=ann_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        calmar_ratio=float(calmar),
        hit_rate=float(hit_rate),
        avg_win_loss_ratio=float(wl),
        n_trades=len(trades),
        total_return=float(total_return),
        final_equity=final,
        initial_equity=initial,
    )
