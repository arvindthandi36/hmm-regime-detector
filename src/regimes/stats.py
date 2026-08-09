"""Inference for the primary endpoint. PREREGISTRATION.md section 8.

The endpoint is a *difference* of Sharpe ratios between two arms that trade the same dates
and are highly correlated. Two consequences shape everything in this module:

* **The resample must be paired.** One index is drawn per replicate and applied to both arms.
  Resampling the arms independently would destroy the correlation that makes the difference
  estimable and would inflate the interval to uselessness.
* **The resample must be blocked.** Daily returns are serially dependent -- volatility
  clusters, and both signals are functions of trailing volatility. An i.i.d. bootstrap would
  understate the standard error. The stationary bootstrap (Politis & Romano, 1994) resamples
  geometric-length blocks, so the expected block length is a single declared parameter rather
  than a hard window, and the resampled series is stationary by construction.

A point estimate is never returned without an interval.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .strategy import TRADING_DAYS, sharpe_ratio


@dataclass(frozen=True)
class BootstrapResult:
    """A point estimate with the interval that makes it a result."""

    label: str
    point: float
    ci_low: float
    ci_high: float
    p_value: float
    std_error: float
    n_boot: int
    block_length: int
    alpha: float
    replicates: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))

    @property
    def excludes_zero(self) -> bool:
        return (self.ci_low > 0.0) or (self.ci_high < 0.0)

    @property
    def ci_width(self) -> float:
        return self.ci_high - self.ci_low

    def verdict(self, meaningful: float = 0.2) -> str:
        """Apply the decision rule fixed in PREREGISTRATION.md section 8.

        `meaningful` is the pre-registered economically meaningful effect size: an interval
        spanning +/-`meaningful` means the study cannot distinguish "no difference" from "a
        difference worth caring about", which is a statement about power, not about the sign
        of the point estimate.
        """
        level = int(round((1 - self.alpha) * 100))
        underpowered = self.ci_low <= -meaningful and self.ci_high >= meaningful
        if not self.excludes_zero:
            verdict = f"INCONCLUSIVE: the {level}% interval contains zero"
            if underpowered:
                verdict += (
                    f" and spans +/-{meaningful:.2f}, so the study is underpowered to detect"
                    " an economically meaningful difference"
                )
            return verdict
        direction = "positive" if self.point > 0 else "negative"
        return f"SIGNIFICANT at the {level}% level, {direction}"

    def summary(self) -> str:
        return (
            f"{self.label}: {self.point:+.4f} "
            f"[{self.ci_low:+.4f}, {self.ci_high:+.4f}] "
            f"(p={self.p_value:.3f}, se={self.std_error:.4f})"
        )


def stationary_bootstrap_index(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    """One stationary-bootstrap resampling index of length `n`.

    Blocks have i.i.d. Geometric(1/block_length) lengths and uniform random starts, and wrap
    around the end of the sample. Wrapping is what makes every observation equally likely to
    appear, which a plain moving-block bootstrap does not achieve at the edges.
    """
    if block_length < 1:
        raise ValueError("block_length must be >= 1")
    p = 1.0 / block_length
    # Draw generously so the concatenated blocks reach n without a second round-trip.
    n_blocks = int(n / block_length) + 16
    lengths = rng.geometric(p, size=n_blocks)
    while lengths.sum() < n:
        lengths = np.concatenate([lengths, rng.geometric(p, size=n_blocks)])
    starts = rng.integers(0, n, size=len(lengths))

    total = int(lengths.sum())
    block_starts = np.cumsum(lengths) - lengths
    offsets = np.arange(total) - np.repeat(block_starts, lengths)
    idx = (np.repeat(starts, lengths) + offsets) % n
    return idx[:n].astype(np.int64)


def paired_bootstrap_sharpe_difference(
    returns_a: np.ndarray,
    returns_b: np.ndarray,
    *,
    n_boot: int,
    block_length: int,
    seed: int,
    alpha: float = 0.05,
    label: str = "delta_sharpe",
    periods: int = TRADING_DAYS,
) -> BootstrapResult:
    """95% interval and p-value for Sharpe(A) - Sharpe(B) on identical dates.

    Each replicate draws **one** index and applies it to both arms, preserving the day-by-day
    pairing. The p-value follows Hall & Wilson: the replicate distribution is recentred on
    the observed estimate so that it represents the null, and the two-sided p-value is the
    proportion of recentred replicates at least as extreme as the observation. The
    ``(1 + count) / (1 + n_boot)`` form keeps the p-value strictly positive, which is honest
    -- a bootstrap with 10,000 replicates cannot resolve p below about 1e-4.
    """
    a = np.asarray(returns_a, dtype=float)
    b = np.asarray(returns_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"arms must be on identical dates: got {a.shape} and {b.shape}")
    finite = np.isfinite(a) & np.isfinite(b)
    a, b = a[finite], b[finite]
    n = len(a)
    if n < 2 * block_length:
        raise ValueError(f"sample of {n} too short for block length {block_length}")

    point = sharpe_ratio(a, periods) - sharpe_ratio(b, periods)

    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = stationary_bootstrap_index(n, block_length, rng)
        reps[i] = sharpe_ratio(a[idx], periods) - sharpe_ratio(b[idx], periods)

    reps = reps[np.isfinite(reps)]
    lo, hi = np.percentile(reps, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    centred = reps - point
    p_value = (1.0 + np.sum(np.abs(centred) >= abs(point))) / (1.0 + len(reps))

    return BootstrapResult(
        label=label,
        point=float(point),
        ci_low=float(lo),
        ci_high=float(hi),
        p_value=float(p_value),
        std_error=float(reps.std(ddof=1)),
        n_boot=int(len(reps)),
        block_length=block_length,
        alpha=alpha,
        replicates=reps,
    )


def bootstrap_sharpe(
    returns: np.ndarray,
    *,
    n_boot: int,
    block_length: int,
    seed: int,
    alpha: float = 0.05,
    label: str = "sharpe",
    periods: int = TRADING_DAYS,
) -> BootstrapResult:
    """Interval for a single arm's Sharpe. Secondary; the endpoint is the paired difference.

    The p-value here tests Sharpe = 0, which is a much weaker and less interesting question
    than the primary endpoint, and is reported only for context.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    point = sharpe_ratio(r, periods)
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        reps[i] = sharpe_ratio(r[stationary_bootstrap_index(len(r), block_length, rng)], periods)
    reps = reps[np.isfinite(reps)]
    lo, hi = np.percentile(reps, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    centred = reps - point
    p_value = (1.0 + np.sum(np.abs(centred) >= abs(point))) / (1.0 + len(reps))
    return BootstrapResult(
        label=label,
        point=float(point),
        ci_low=float(lo),
        ci_high=float(hi),
        p_value=float(p_value),
        std_error=float(reps.std(ddof=1)),
        n_boot=int(len(reps)),
        block_length=block_length,
        alpha=alpha,
        replicates=reps,
    )


def analytic_sharpe_se(sharpe: float, n_years: float) -> float:
    """Lo (2002) i.i.d. standard error of an annualised Sharpe: sqrt((1 + SR^2/2)/T).

    Reported alongside the bootstrap as a sanity check. It assumes i.i.d. normal returns,
    which daily equity returns are not, so it is expected to be optimistic; a bootstrap
    interval materially wider than this is evidence the serial dependence matters.
    """
    return float(np.sqrt((1.0 + 0.5 * sharpe**2) / n_years))


def return_correlation(returns_a: np.ndarray, returns_b: np.ndarray) -> float:
    """Correlation between two arms' daily net returns.

    High correlation is precisely why the paired design has any power: the variance of the
    difference of two Sharpes falls with the correlation between the underlying streams.
    """
    a, b = np.asarray(returns_a, float), np.asarray(returns_b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])
