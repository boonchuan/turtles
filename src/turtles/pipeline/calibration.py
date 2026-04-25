"""Cost-parameter estimation from historical data.

Two estimators are implemented:

1. Corwin-Schultz (2012) high-low spread estimator.
   Estimates the proportional bid-ask spread from daily high/low
   prices. Works on the kind of data we actually have for the
   historical sample. Returns a half-spread in price units.

2. Linear impact regression.
   When fill-level data is available (parent order size, realised
   execution price, prevailing mid at submission), regress the
   realised displacement on (notional / ADV). The slope is the
   linear impact coefficient kappa. When fill-level data is NOT
   available, this falls back to a literature default and flags
   the parameter as un-calibrated in the output artifact.

The output of calibration is a CalibrationArtifact: a per-symbol record
of estimated parameters with provenance metadata. Both the parametric
executor and the engine's parametric book read from this artifact at
runtime.

References:
  - Corwin, S. A., and Schultz, P. (2012). A simple way to estimate
    bid-ask spreads from daily high and low prices. Journal of Finance.
  - Roll, R. (1984). A simple implicit measure of the effective
    bid-ask spread. Journal of Finance. (Implemented for completeness.)
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Corwin-Schultz half-spread estimator
# ---------------------------------------------------------------------------

def _cs_beta_gamma(highs: np.ndarray, lows: np.ndarray) -> tuple[float, float]:
    """Compute the beta and gamma intermediate quantities from CS 2012.

    beta_t = (ln(H_t / L_t))^2 + (ln(H_{t+1} / L_{t+1}))^2
    gamma_t = (ln(H_{t,t+1} / L_{t,t+1}))^2
    """
    log_hl = np.log(highs / lows) ** 2
    # beta_t uses two consecutive single-day log_hl's
    beta_t = log_hl[:-1] + log_hl[1:]
    # gamma_t uses the high and low across two consecutive days combined
    h_two = np.maximum(highs[:-1], highs[1:])
    l_two = np.minimum(lows[:-1], lows[1:])
    gamma_t = np.log(h_two / l_two) ** 2
    return beta_t, gamma_t


def corwin_schultz_spread(
    bars: pd.DataFrame,
    *,
    cap_negative: bool = True,
    min_observations: int = 30,
) -> float:
    """Estimate the proportional bid-ask spread from daily H/L.

    Returns the proportional spread S (e.g. 0.001 means 10 bps round
    trip). The HALF-spread in price units is then 0.5 * S * mid_price.

    The estimator can produce negative values on quiet bars; following
    standard practice these are set to zero before averaging when
    cap_negative is True.

    Parameters
    ----------
    bars : DataFrame with 'high' and 'low' columns
    cap_negative : if True, set negative S_t to 0 before averaging
    min_observations : require at least this many usable pairs

    Returns
    -------
    Proportional spread (unitless). Zero if data is insufficient.
    """
    highs = bars["high"].to_numpy(dtype=float)
    lows = bars["low"].to_numpy(dtype=float)
    if len(highs) < min_observations + 1:
        return 0.0

    beta, gamma = _cs_beta_gamma(highs, lows)

    # CS 2012 formulae:
    #   alpha = (sqrt(2*beta) - sqrt(beta)) / (3 - 2*sqrt(2))
    #         - sqrt(gamma / (3 - 2*sqrt(2)))
    #   S = 2 * (exp(alpha) - 1) / (1 + exp(alpha))
    denom = 3.0 - 2.0 * np.sqrt(2.0)
    # Avoid sqrt of negative beta/gamma (rare; protects against bad data)
    beta = np.maximum(beta, 0.0)
    gamma = np.maximum(gamma, 0.0)

    alpha = (
        (np.sqrt(2.0 * beta) - np.sqrt(beta)) / denom
        - np.sqrt(gamma / denom)
    )
    S_t = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))

    # Drop NaN / inf
    mask = np.isfinite(S_t)
    S_t = S_t[mask]
    if len(S_t) < min_observations:
        return 0.0

    if cap_negative:
        S_t = np.maximum(S_t, 0.0)

    return float(np.mean(S_t))


# ---------------------------------------------------------------------------
# Roll (1984) effective spread estimator (kept for comparison)
# ---------------------------------------------------------------------------

def roll_spread(closes: pd.Series) -> float:
    """Roll (1984) effective spread from serial covariance of returns.

    Returns the proportional spread. Zero when the serial covariance
    is positive (Roll's model is undefined in that case)."""
    rets = closes.pct_change().dropna().to_numpy(dtype=float)
    if len(rets) < 30:
        return 0.0
    cov = float(np.cov(rets[:-1], rets[1:])[0, 1])
    if cov >= 0:
        return 0.0
    spread_squared = -4.0 * cov
    return float(np.sqrt(spread_squared))


# ---------------------------------------------------------------------------
# Linear impact estimator (regress displacement on notional/ADV)
# ---------------------------------------------------------------------------

@dataclass
class ImpactRegressionResult:
    kappa: float           # impact coefficient
    intercept: float       # should be near zero in a clean fit
    n_observations: int
    r_squared: float
    se_kappa: float        # standard error of kappa


def estimate_linear_impact(
    notional: np.ndarray,
    adv: np.ndarray,
    realised_displacement_bps: np.ndarray,
) -> ImpactRegressionResult:
    """OLS regression of realised displacement (bps) on (notional / ADV).

    For each fill, displacement_bps is the signed displacement of the
    realised execution price from the prevailing mid at submission,
    expressed in basis points and signed against the order direction
    (so positive = paid more for buys, received less for sells).

    Returns kappa such that:  displacement_bps ≈ kappa * (notional / ADV) * 100
    where the *100 inside the model matches the impact formula in
    parametric.py.
    """
    notional = np.asarray(notional, dtype=float)
    adv = np.asarray(adv, dtype=float)
    y = np.asarray(realised_displacement_bps, dtype=float)

    mask = np.isfinite(notional) & np.isfinite(adv) & np.isfinite(y) & (adv > 0)
    notional, adv, y = notional[mask], adv[mask], y[mask]
    if len(y) < 5:
        return ImpactRegressionResult(kappa=0.0, intercept=0.0,
                                      n_observations=int(len(y)),
                                      r_squared=0.0, se_kappa=float("inf"))

    x = (notional / adv) * 100.0  # match the *100 in parametric.py
    # OLS: y = a + b * x
    n = len(x)
    x_mean, y_mean = float(np.mean(x)), float(np.mean(y))
    xx = float(np.sum((x - x_mean) ** 2))
    if xx <= 0:
        return ImpactRegressionResult(kappa=0.0, intercept=y_mean,
                                      n_observations=n, r_squared=0.0,
                                      se_kappa=float("inf"))
    xy = float(np.sum((x - x_mean) * (y - y_mean)))
    b = xy / xx
    a = y_mean - b * x_mean
    yhat = a + b * x
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    # Standard error of the slope
    sigma2 = ss_res / max(1, n - 2)
    se_b = float(np.sqrt(sigma2 / xx))
    return ImpactRegressionResult(kappa=float(b), intercept=float(a),
                                  n_observations=n, r_squared=float(r2),
                                  se_kappa=se_b)


# ---------------------------------------------------------------------------
# Calibration artifact: per-symbol parameters with provenance
# ---------------------------------------------------------------------------

@dataclass
class SymbolCalibration:
    """Calibrated cost parameters for one symbol."""

    symbol: str
    asset_class: str
    half_spread_price: float       # in price units (NOT bps)
    impact_kappa: float
    impact_form: str = "linear"
    impact_se: float = 0.0
    impact_n_obs: int = 0
    impact_r_squared: float = 0.0
    spread_method: str = "corwin_schultz"
    spread_n_obs: int = 0
    fitted_on_start: str = ""
    fitted_on_end: str = ""
    flagged_uncalibrated: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict:
        return asdict(self)


@dataclass
class CalibrationArtifact:
    """Complete calibration output: per-symbol records + global metadata."""

    symbols: Dict[str, SymbolCalibration] = field(default_factory=dict)
    config_used: Dict = field(default_factory=dict)
    fitted_at: str = ""

    def as_dict(self) -> Dict:
        return {
            "symbols": {k: v.as_dict() for k, v in self.symbols.items()},
            "config_used": self.config_used,
            "fitted_at": self.fitted_at,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "CalibrationArtifact":
        out = cls(config_used=d.get("config_used", {}),
                  fitted_at=d.get("fitted_at", ""))
        for k, v in d.get("symbols", {}).items():
            out.symbols[k] = SymbolCalibration(**v)
        return out


# ---------------------------------------------------------------------------
# Top-level: calibrate one symbol from bar data alone
# ---------------------------------------------------------------------------

def calibrate_symbol_from_bars(
    symbol: str,
    bars: pd.DataFrame,
    *,
    asset_class: str = "unknown",
    fallback_impact_kappa: float = 0.10,
) -> SymbolCalibration:
    """Fit cost parameters for one symbol from bar data.

    Spread comes from Corwin-Schultz on daily H/L. Impact is set to a
    fallback constant and flagged as un-calibrated, because we have no
    fill-level data here. When the matching engine is run with the real
    fills it produces, a second calibration pass can update the impact
    coefficient by calling estimate_linear_impact directly.
    """
    if len(bars) < 31:
        return SymbolCalibration(
            symbol=symbol, asset_class=asset_class,
            half_spread_price=0.0, impact_kappa=fallback_impact_kappa,
            spread_n_obs=int(len(bars)),
            fitted_on_start=str(bars.index[0]) if len(bars) else "",
            fitted_on_end=str(bars.index[-1]) if len(bars) else "",
            flagged_uncalibrated=["spread_insufficient_data",
                                  "impact_no_fill_data"],
        )

    S = corwin_schultz_spread(bars)
    mid = float((bars["high"] + bars["low"]).mean() / 2.0)
    half_spread_price = 0.5 * S * mid

    return SymbolCalibration(
        symbol=symbol, asset_class=asset_class,
        half_spread_price=half_spread_price,
        impact_kappa=fallback_impact_kappa,
        impact_form="linear",
        spread_method="corwin_schultz",
        spread_n_obs=int(len(bars) - 1),
        fitted_on_start=str(bars.index[0]),
        fitted_on_end=str(bars.index[-1]),
        flagged_uncalibrated=["impact_no_fill_data"],
    )


def calibrate_panel(
    panels: Dict[str, pd.DataFrame],
    *,
    asset_class_map: Optional[Dict[str, str]] = None,
    fallback_impact_kappa: float = 0.10,
    config_used: Optional[Dict] = None,
) -> CalibrationArtifact:
    """Calibrate a multi-symbol panel and return the artifact."""
    asset_class_map = asset_class_map or {}
    artifact = CalibrationArtifact(
        config_used=config_used or {},
        fitted_at=pd.Timestamp.now("UTC").isoformat(),
    )
    for sym, bars in panels.items():
        artifact.symbols[sym] = calibrate_symbol_from_bars(
            sym, bars,
            asset_class=asset_class_map.get(sym, "unknown"),
            fallback_impact_kappa=fallback_impact_kappa,
        )
    return artifact
