"""Average True Range (N) computation.

Follows Faith (2007). True range is the standard Wilder definition:
    TR_t = max(high - low, |high - prev_close|, |low - prev_close|)

N is a Wilder exponentially weighted moving average of TR with smoothing
parameter lambda = 1/L. The recursion is:
    N_t = (1 - lambda) * N_{t-1} + lambda * TR_t
    N_L = mean(TR_1, ..., TR_L)   (initialisation)
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def true_range(df: pd.DataFrame) -> pd.Series:
    """Compute true range per bar.

    The first bar has no prev_close so its true range is high - low.
    """
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    # First bar: no prev_close, fall back to tr1
    tr.iloc[0] = tr1.iloc[0]
    return tr


def compute_n(df: pd.DataFrame, lookback: int = 20, method: str = "wilder") -> pd.Series:
    """Compute N (Wilder ATR by default).

    method = "wilder": Wilder's EWMA with lambda = 1/lookback,
        initialised to the simple mean of the first `lookback` true ranges.
    method = "sma":    plain rolling mean over `lookback`.

    Returns a Series aligned with df.index. Values before the lookback
    is satisfied are NaN.
    """
    tr = true_range(df)

    if method == "sma":
        return tr.rolling(lookback, min_periods=lookback).mean()

    if method != "wilder":
        raise ValueError(f"unknown method {method!r}; use 'wilder' or 'sma'")

    n = pd.Series(np.nan, index=df.index)
    if len(tr) < lookback:
        return n

    # Initialisation: simple mean of the first `lookback` TR values
    init_value = tr.iloc[:lookback].mean()
    n.iloc[lookback - 1] = init_value

    # Wilder recursion: N_t = (1 - 1/L) * N_{t-1} + (1/L) * TR_t
    lam = 1.0 / lookback
    one_minus_lam = 1.0 - lam
    tr_values = tr.to_numpy()
    n_values = n.to_numpy().copy()  # pd.Series.values can be read-only in newer pandas
    for i in range(lookback, len(tr)):
        n_values[i] = one_minus_lam * n_values[i - 1] + lam * tr_values[i]

    return pd.Series(n_values, index=df.index)
