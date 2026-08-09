"""Shared fixtures.

The tests run against the *real* cached panel where one exists, because the invariants under
test (no look-ahead, label stability, cost accounting) are properties of this study's actual
pipeline. Where the cache is absent -- a fresh clone, or CI without network -- fixtures fall
back to a synthetic two-regime series so the suite still runs and still has teeth.

Everything is sized down (short windows, few EM restarts) so the whole suite stays fast. The
scientific run uses the pre-registered settings; the tests check structure, not results.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from regimes import data as data_mod
from regimes import features as feat_mod
from regimes.config import PRIMARY, Config


def synthetic_panel(n: int = 2200, seed: int = 7) -> pd.DataFrame:
    """A two-regime OHLCV panel with genuinely persistent states.

    Built from an explicit Markov chain so that a correct HMM *should* recover something, and
    the state ordering rule has a real low-vol/high-vol distinction to sort on.

    **The state volatilities are deliberately calibrated to the real fit, not chosen for
    convenience.** The fitted SPY states have annualised return volatilities of about 10.9%
    and 25.5%, a ratio of roughly 2.3. An earlier version of this fixture used a ratio of 3.7,
    which made the states so cleanly separable that the inference was never in doubt -- and a
    test suite that only ever runs against easy data proves very little. In particular,
    Viterbi decoding coincided with causal decoding on it, hiding the fact that Viterbi looks
    ahead at all.
    """
    rng = np.random.default_rng(seed)
    trans = np.array([[0.98, 0.02], [0.04, 0.96]])
    # Daily sd: 0.109/sqrt(252) ~ 0.0069 and 0.255/sqrt(252) ~ 0.0161.
    vols = np.array([0.0069, 0.0161])
    drifts = np.array([0.0006, -0.0002])

    state = 0
    rets = np.empty(n)
    for t in range(n):
        state = rng.choice(2, p=trans[state])
        rets[t] = rng.normal(drifts[state], vols[state])

    close = 100.0 * np.exp(np.cumsum(rets))
    dates = pd.bdate_range("2000-01-03", periods=n, name="date")
    spread = np.abs(rng.normal(0.004, 0.002, n))
    return pd.DataFrame(
        {
            "open": close * (1 + rng.normal(0, 0.001, n)),
            "high": close * (1 + spread),
            "low": close * (1 - spread),
            "close": close,
            "adj_close": close,
            "volume": rng.lognormal(18.0, 0.4, n).round(),
        },
        index=dates,
    )


@pytest.fixture(scope="session")
def panel() -> pd.DataFrame:
    """Real cached SPY panel if present, else the synthetic fallback."""
    try:
        return data_mod.load_panel(PRIMARY)
    except data_mod.DataError:
        return synthetic_panel()


@pytest.fixture(scope="session")
def has_real_cache() -> bool:
    try:
        data_mod.load_panel(PRIMARY)
        return True
    except data_mod.DataError:
        return False


@pytest.fixture(scope="session")
def fast_cfg() -> Config:
    """Pre-registered structure, reduced cost. Windows are unchanged: they are what is tested."""
    return replace(
        PRIMARY,
        name="_test",
        model=replace(PRIMARY.model, n_init=2, n_iter=40),
        walkforward=replace(PRIMARY.walkforward, min_train=400, refit_every=60),
        bootstrap=replace(PRIMARY.bootstrap, n_boot=200),
    )


@pytest.fixture(scope="session")
def feature_panel(panel: pd.DataFrame, fast_cfg: Config) -> pd.DataFrame:
    return feat_mod.build_features(panel, fast_cfg.features)


@pytest.fixture(scope="session")
def short_features(feature_panel: pd.DataFrame) -> pd.DataFrame:
    """A slice long enough to fit on and short enough to keep the suite quick."""
    return feature_panel.iloc[:1200]
