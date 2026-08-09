"""Arm D: a persistence-matched regime that carries no information. DECISIONS.md D-31.

Arms A, B and C answer "does the model work", "does it beat a trivial filter", and "does
timing help at all". One question is left open, and it is the one a sceptic asks first:

    **Is the HMM contributing regime information, or just slow switching?**

An in/out signal that flips roughly every hundred days is not a neutral thing to overlay on an
equity series. It changes the return distribution on its own -- it samples long contiguous
stretches of the market, so its Sharpe has a wide sampling distribution, and some draws of it
will look good for no reason at all. Comparing Arm A against a *single* alternative cannot
separate that from genuine information.

Arm D is the control. A two-state Markov chain is calibrated to the HMM's own fitted
transition matrix, so it matches the model on persistence, on expected state durations and
(via the chain's stationary distribution) on average time invested. What it does not have is
any relationship to returns: the state path is drawn from the chain alone and never sees the
price series.

Many draws are taken and the whole **distribution** of Sharpe is reported, not one path. The
question then has a precise answer: where does Arm A fall in that distribution? If it sits in
the bulk, the HMM's contribution is persistence rather than information, and that is the
honest headline regardless of what the A-vs-B comparison says.

This mirrors the signal-free arm in the companion trend-following study, which isolated
*direction* at matched exposure. This one isolates *timing structure* at matched persistence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .strategy import TRADING_DAYS, sharpe_ratio


def stationary_distribution(transmat: np.ndarray) -> np.ndarray:
    """Long-run state frequencies: the left eigenvector of A for eigenvalue 1."""
    vals, vecs = np.linalg.eig(np.asarray(transmat, dtype=float).T)
    v = np.abs(np.real(vecs[:, np.argmin(np.abs(vals - 1.0))]))
    return v / v.sum()


def simulate_markov_paths(
    transmat: np.ndarray, n_steps: int, n_paths: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw `n_paths` independent state paths of length `n_steps`. Shape (n_paths, n_steps).

    Vectorised across paths rather than across time -- a Markov chain is sequential by
    definition, but every path can take its step simultaneously, which turns a
    paths x steps Python loop into a loop over steps alone.

    Paths start from the chain's stationary distribution rather than a fixed state, so no draw
    carries a burn-in artefact that the real filtered series does not have.
    """
    A = np.asarray(transmat, dtype=float)
    k = A.shape[0]
    cumulative = np.cumsum(A, axis=1)

    states = np.empty((n_paths, n_steps), dtype=np.int8)
    current = rng.choice(k, size=n_paths, p=stationary_distribution(A))
    states[:, 0] = current
    for t in range(1, n_steps):
        u = rng.random(n_paths)
        # Inverse-CDF sampling: count how many cumulative thresholds the draw exceeds.
        current = (u[:, None] > cumulative[current]).sum(axis=1)
        states[:, t] = current
    return states


@dataclass(frozen=True)
class NullArmResult:
    """The distribution of outcomes achievable with persistence but no information."""

    sharpes: np.ndarray = field(repr=False)
    time_invested: np.ndarray = field(repr=False)
    turnover_pa: np.ndarray = field(repr=False)
    observed_sharpe: float
    observed_time_invested: float
    n_draws: int
    transmat: np.ndarray = field(repr=False)

    def p_value_for(self, value: float) -> float:
        """P(a persistence-matched, information-free arm matches or beats `value`).

        The ``(1 + count) / (1 + n)`` form keeps it strictly positive: `n` draws cannot
        resolve a probability below about 1/n, and reporting zero would overstate.
        """
        beat = int(np.sum(self.sharpes >= value))
        return (1.0 + beat) / (1.0 + len(self.sharpes))

    def percentile_of(self, value: float) -> float:
        """Where `value` sits in the null distribution, 0-100."""
        return float((self.sharpes < value).mean() * 100.0)

    @property
    def p_value(self) -> float:
        return self.p_value_for(self.observed_sharpe)

    @property
    def percentile(self) -> float:
        return self.percentile_of(self.observed_sharpe)

    def summary(self) -> dict:
        q = np.percentile(self.sharpes, [1, 5, 25, 50, 75, 95, 99])
        return {
            "n_draws": self.n_draws,
            "transmat": np.asarray(self.transmat).tolist(),
            "expected_durations_days": (
                1.0 / (1.0 - np.clip(np.diag(self.transmat), 0, 1 - 1e-12))
            ).tolist(),
            "stationary_distribution": stationary_distribution(self.transmat).tolist(),
            "null_sharpe_mean": float(self.sharpes.mean()),
            "null_sharpe_sd": float(self.sharpes.std(ddof=1)),
            "null_sharpe_min": float(self.sharpes.min()),
            "null_sharpe_max": float(self.sharpes.max()),
            "null_sharpe_percentiles": {
                "p1": float(q[0]), "p5": float(q[1]), "p25": float(q[2]), "p50": float(q[3]),
                "p75": float(q[4]), "p95": float(q[5]), "p99": float(q[6]),
            },
            "null_time_invested_mean": float(self.time_invested.mean()),
            "null_turnover_pa_mean": float(self.turnover_pa.mean()),
            "observed_sharpe_arm_A": self.observed_sharpe,
            "observed_time_invested_arm_A": self.observed_time_invested,
            "arm_A_percentile_in_null": self.percentile,
            "p_value_null_beats_arm_A": self.p_value,
            "arm_A_beats_null_at_5pct": bool(self.p_value < 0.05),
        }


def run_persistence_matched_null(
    *,
    feature_index: pd.DatetimeIndex,
    trade_index: pd.DatetimeIndex,
    scalar: pd.Series,
    simple_returns: pd.Series,
    transmat: np.ndarray,
    cfg: Config,
    observed_sharpe: float,
    observed_time_invested: float,
    n_draws: int = 1000,
    seed: int | None = None,
) -> NullArmResult:
    """Build `n_draws` information-free arms and return the distribution of their Sharpes.

    Every draw goes through exactly the same machinery as Arm A -- same volatility-target
    scalar, same execution lag, same cost rate, same trading dates -- so the *only* difference
    between Arm A and any draw of Arm D is where the state path came from.

    The arithmetic is done in numpy rather than by calling :func:`regimes.strategy.build_arm`
    a thousand times, because the pandas path costs about a second per draw. The two are
    asserted to agree exactly in ``tests/test_null_models.py``; the fast path is an
    optimisation, not a second implementation of the rules.
    """
    seed = cfg.bootstrap.seed if seed is None else seed
    rng = np.random.default_rng(seed)
    lag = cfg.strategy.execution_lag
    rate = cfg.strategy.cost_bps / 1e4

    n_full = len(feature_index)
    states = simulate_markov_paths(transmat, n_full, n_draws, rng)

    # Position for trade date d is the target formed `lag` rows earlier in the feature index.
    positions_in_full = feature_index.get_indexer(trade_index)
    if (positions_in_full < 0).any():
        raise ValueError("trade_index is not contained in feature_index")
    source = positions_in_full - lag
    if source.min() < 0:
        raise ValueError("execution lag reaches before the start of the feature index")

    target_scalar = scalar.to_numpy(dtype=float)[source]  # (T_trade,)
    returns = simple_returns.reindex(trade_index).to_numpy(dtype=float)  # (T_trade,)

    signal = (states[:, source] == 0).astype(float)  # (n_draws, T_trade)
    position = signal * target_scalar[None, :]

    previous = np.concatenate([np.zeros((n_draws, 1)), position[:, :-1]], axis=1)
    turnover = np.abs(position - previous)
    net = position * returns[None, :] - turnover * rate

    years = len(trade_index) / TRADING_DAYS
    sd = net.std(axis=1, ddof=1)
    sharpes = np.where(sd > 0, net.mean(axis=1) / sd * np.sqrt(TRADING_DAYS), np.nan)

    return NullArmResult(
        sharpes=sharpes,
        time_invested=(position > 0).mean(axis=1),
        turnover_pa=turnover.sum(axis=1) / years,
        observed_sharpe=float(observed_sharpe),
        observed_time_invested=float(observed_time_invested),
        n_draws=int(n_draws),
        transmat=np.asarray(transmat, dtype=float),
    )


def sharpe_of_single_path(
    states: np.ndarray,
    *,
    feature_index: pd.DatetimeIndex,
    trade_index: pd.DatetimeIndex,
    scalar: pd.Series,
    simple_returns: pd.Series,
    cfg: Config,
) -> float:
    """Sharpe of one supplied state path, via the canonical pandas machinery.

    Used by the tests to verify the vectorised path above against
    :func:`regimes.strategy.build_arm`.
    """
    from .strategy import build_arm

    signal = pd.Series((np.asarray(states) == 0).astype(float), index=feature_index)
    arm = build_arm(
        "D_null", "persistence-matched null", signal, scalar, simple_returns, cfg,
        trade_index=trade_index,
    )
    return sharpe_ratio(arm.net_return.to_numpy())
