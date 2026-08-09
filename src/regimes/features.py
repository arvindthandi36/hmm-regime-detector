"""Feature layer. PREREGISTRATION.md section 3.

**The invariant this module exists to hold:** the feature vector for day *t* uses only
information available at the close of day *t*.

Every construction below is a trailing window ending at *t*, so no explicit `.shift()` is
needed to make the features causal -- and adding one would silently discard a day of genuine
information. The execution lag that keeps the *strategy* honest is a separate concern and
lives in :mod:`regimes.strategy`; conflating the two is how projects end up either
look-ahead or needlessly handicapped.

``tests/test_lookahead.py`` enforces the invariant by perturbing a future price and asserting
past feature rows are bit-identical.

No standardisation, winsorisation or outlier removal happens here. Those are fitted
quantities and belong to a training fold; see :mod:`regimes.model`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FeatureConfig

PRIMARY_FEATURES = ("log_return", "realised_vol", "autocorr_1", "momentum")
EXTENDED_FEATURES = ("parkinson_vol", "volume_z")


def autocorr_standard_error(n: int) -> float:
    """Approximate standard error of a lag-1 autocorrelation under H0 of no autocorrelation.

    Bartlett's formula reduces to 1/sqrt(n) at lag 1 when the series is white noise. At the
    pre-registered window of 60 this is 0.129, so a 95% band is roughly +/-0.253: any
    estimate smaller than that in absolute value is indistinguishable from zero. This is
    stated in the pre-registration and computed here so the claim is checkable rather than
    asserted.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    return 1.0 / np.sqrt(n)


def log_returns(prices: pd.Series) -> pd.Series:
    """Continuously compounded returns from the adjusted close.

    Adjusted throughout, so this is a total-return series (PREREGISTRATION.md section 2).
    """
    if (prices <= 0).any():
        raise ValueError("non-positive prices: log returns undefined")
    return np.log(prices / prices.shift(1)).rename("log_return")


def realised_vol(rets: pd.Series, window: int, trading_days: int) -> pd.Series:
    """Annualised trailing realised volatility.

    Sample standard deviation (ddof=1) over the trailing `window` returns ending at t,
    scaled by sqrt(trading_days). The sqrt-of-time scaling assumes serially uncorrelated
    returns; that assumption is false in the tails and is recorded in LIMITATIONS.md. It is
    used anyway because the alternative -- a regime-dependent scaling -- would make the
    feature depend on the very states being inferred.
    """
    return (rets.rolling(window).std(ddof=1) * np.sqrt(trading_days)).rename("realised_vol")


def rolling_autocorr(rets: pd.Series, window: int) -> pd.Series:
    """Trailing lag-1 autocorrelation over `window` observation pairs.

    Computed as the Pearson correlation between r_t and r_{t-1} across the trailing window,
    which is what `pandas.Series.autocorr` does. At index t it reaches back to t-window, so
    it remains strictly backward-looking.

    This estimator is noisy by construction: see :func:`autocorr_standard_error`. It is in
    the primary feature set because the pre-registration commits to it, and the fitted state
    means for it are reported so a reader can see whether it separates the states at all.
    """
    return rets.rolling(window).corr(rets.shift(1)).rename("autocorr_1")


def momentum(prices: pd.Series, window: int) -> pd.Series:
    """Cumulative log return over the trailing `window` days: log(C_t / C_{t-window})."""
    return np.log(prices / prices.shift(window)).rename("momentum")


def parkinson_vol(high: pd.Series, low: pd.Series, window: int, trading_days: int) -> pd.Series:
    """Annualised Parkinson high-low range volatility. Extended feature set only.

    sigma = sqrt( mean( log(H/L)^2 ) / (4 ln 2) ), annualised. More efficient than the
    close-to-close estimator under geometric Brownian motion, and biased downward in
    practice because it cannot see overnight gaps.
    """
    hl = np.log(high / low) ** 2
    var = hl.rolling(window).mean() / (4.0 * np.log(2.0))
    return (np.sqrt(var) * np.sqrt(trading_days)).rename("parkinson_vol")


def volume_z(volume: pd.Series, window: int) -> pd.Series:
    """Trailing z-score of log volume. Extended feature set only.

    Log scale because raw share volume is right-skewed and trends upward over decades; the
    trailing z-score removes the level so the feature carries surprise rather than era.
    """
    lv = np.log(volume.replace(0, np.nan))
    mean = lv.rolling(window).mean()
    sd = lv.rolling(window).std(ddof=1)
    return ((lv - mean) / sd).rename("volume_z")


def build_features(panel: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Assemble the feature panel.

    Returns rows only where every feature is defined -- the warm-up period is dropped, never
    imputed. Forward-filling a warm-up would fabricate information the model would then treat
    as real.
    """
    prices = panel["adj_close"]
    rets = log_returns(prices)

    cols = {
        "log_return": rets,
        "realised_vol": realised_vol(rets, cfg.vol_window, cfg.trading_days),
        "autocorr_1": rolling_autocorr(rets, cfg.autocorr_window),
        "momentum": momentum(prices, cfg.momentum_window),
    }
    if cfg.extended:
        cols["parkinson_vol"] = parkinson_vol(
            panel["high"], panel["low"], cfg.range_window, cfg.trading_days
        )
        cols["volume_z"] = volume_z(panel["volume"], cfg.volume_z_window)

    out = pd.DataFrame(cols)
    out = out.loc[:, list(feature_names(cfg))]
    out.index.name = "date"
    return out.dropna(how="any")


def feature_names(cfg: FeatureConfig) -> tuple[str, ...]:
    """Column order for the feature matrix. Fixed, because state-ordering indexes into it."""
    return PRIMARY_FEATURES + (EXTENDED_FEATURES if cfg.extended else ())


def vol_feature_index(cfg: FeatureConfig) -> int:
    """Position of `realised_vol`, the feature the state-ordering rule sorts on.

    PREREGISTRATION.md section 4.1. Resolved by name rather than hardcoded, so adding a
    feature cannot silently repoint the permutation rule at a different column.
    """
    return feature_names(cfg).index("realised_vol")


def forward_return(panel: pd.DataFrame, index: pd.Index) -> pd.Series:
    """Next-day log return aligned to `index`. Used by tests and reporting, never as a feature."""
    rets = log_returns(panel["adj_close"])
    return rets.shift(-1).reindex(index).rename("next_day_return")
