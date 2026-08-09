"""Inference: the bootstrap must be blocked, paired, and calibrated.

An interval is worse than no interval if it is wrong, so the properties are checked directly:
the block length is what it claims, the resample is paired rather than independent, and the
nominal coverage is close to the realised coverage on data whose answer is known.
"""

from __future__ import annotations

import numpy as np
import pytest

from regimes import stats as stats_mod
from regimes.strategy import sharpe_ratio


def test_bootstrap_index_is_in_range_and_the_right_length():
    rng = np.random.default_rng(0)
    idx = stats_mod.stationary_bootstrap_index(500, 21, rng)
    assert len(idx) == 500
    assert idx.min() >= 0 and idx.max() < 500


def test_mean_block_length_matches_the_configuration():
    """The declared expected block length must be the realised one.

    Measured as the mean run of consecutive indices, allowing for the wrap-around that makes
    every observation equally likely to be drawn.
    """
    rng = np.random.default_rng(1)
    n, target = 20_000, 21
    idx = stats_mod.stationary_bootstrap_index(n, target, rng)
    breaks = np.flatnonzero(idx[1:] != (idx[:-1] + 1) % n)
    n_runs = len(breaks) + 1
    assert n / n_runs == pytest.approx(target, rel=0.15)


def test_block_length_one_is_the_iid_bootstrap():
    """With mean block length 1 almost every step is a fresh draw."""
    rng = np.random.default_rng(2)
    n = 5000
    idx = stats_mod.stationary_bootstrap_index(n, 1, rng)
    consecutive = np.mean(idx[1:] == (idx[:-1] + 1) % n)
    assert consecutive < 0.05


def test_longer_blocks_widen_the_interval_on_autocorrelated_data():
    """The reason for blocking at all: an i.i.d. bootstrap understates the standard error.

    Built on a strongly autocorrelated series so the effect is unambiguous rather than
    marginal.
    """
    rng = np.random.default_rng(5)
    n = 3000
    e = rng.normal(0, 0.01, n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = 0.85 * x[t - 1] + e[t]  # heavily persistent
    y = rng.normal(0, 0.01, n)

    narrow = stats_mod.paired_bootstrap_sharpe_difference(
        x, y, n_boot=400, block_length=1, seed=11
    )
    wide = stats_mod.paired_bootstrap_sharpe_difference(
        x, y, n_boot=400, block_length=60, seed=11
    )
    assert wide.std_error > narrow.std_error


def test_resampling_is_paired_not_independent():
    """Both arms must be indexed by the *same* draw.

    If the arms were resampled independently, two identical inputs could produce a non-zero
    difference in some replicate. Paired resampling makes every replicate exactly zero.
    """
    a = np.random.default_rng(6).normal(0.0005, 0.012, 1200)
    result = stats_mod.paired_bootstrap_sharpe_difference(
        a, a.copy(), n_boot=150, block_length=21, seed=3
    )
    assert result.point == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(result.replicates, 0.0, atol=1e-9)
    assert result.std_error == pytest.approx(0.0, abs=1e-9)


def test_pairing_survives_a_constant_offset():
    """Adding a constant to one arm changes the difference in a predictable direction."""
    a = np.random.default_rng(7).normal(0.0004, 0.01, 2000)
    b = a - 0.0002
    res = stats_mod.paired_bootstrap_sharpe_difference(
        a, b, n_boot=300, block_length=21, seed=4
    )
    assert res.point > 0
    assert (res.replicates > 0).mean() > 0.9


def test_interval_covers_the_truth_at_about_the_nominal_rate():
    """Calibration check on data where the true difference is exactly zero."""
    covered = 0
    trials = 120
    for s in range(trials):
        rng = np.random.default_rng(500 + s)
        shared = rng.normal(0.0004, 0.009, 1500)
        a = shared + rng.normal(0, 0.003, 1500)
        b = shared + rng.normal(0, 0.003, 1500)
        r = stats_mod.paired_bootstrap_sharpe_difference(
            a, b, n_boot=200, block_length=21, seed=s
        )
        covered += r.ci_low <= 0.0 <= r.ci_high
    rate = covered / trials
    # Wide tolerance: with 120 trials the Monte Carlo standard error is about 2 points.
    assert 0.86 <= rate <= 1.0, f"coverage {rate:.2%} is far from the nominal 95%"


def test_mismatched_lengths_are_rejected():
    """Arms on different dates are not comparable and must not silently align."""
    with pytest.raises(ValueError, match="identical dates"):
        stats_mod.paired_bootstrap_sharpe_difference(
            np.zeros(100), np.zeros(90), n_boot=10, block_length=5, seed=1
        )


def test_sample_too_short_for_the_block_length_is_rejected():
    with pytest.raises(ValueError, match="too short"):
        stats_mod.paired_bootstrap_sharpe_difference(
            np.random.default_rng(0).normal(size=30),
            np.random.default_rng(1).normal(size=30),
            n_boot=10,
            block_length=21,
            seed=1,
        )


def test_p_value_is_bounded_and_never_exactly_zero():
    """10,000 replicates cannot resolve p below about 1e-4; claiming p = 0 would overstate."""
    a = np.random.default_rng(8).normal(0.01, 0.001, 800)  # an enormous effect
    b = np.random.default_rng(9).normal(-0.01, 0.001, 800)
    r = stats_mod.paired_bootstrap_sharpe_difference(
        a, b, n_boot=200, block_length=21, seed=2
    )
    assert 0.0 < r.p_value <= 1.0
    assert r.p_value == pytest.approx(1.0 / (1.0 + r.n_boot), rel=0.5)


def test_verdict_language_follows_the_preregistered_decision_rule():
    """PREREGISTRATION.md section 8: three outcomes, and an explicit underpowered case."""
    wide = stats_mod.BootstrapResult(
        "d", 0.05, -0.4, 0.5, 0.8, 0.2, 1000, 21, 0.05, np.array([0.0])
    )
    assert "INCONCLUSIVE" in wide.verdict()
    assert "underpowered" in wide.verdict()

    tight_null = stats_mod.BootstrapResult(
        "d", 0.01, -0.05, 0.07, 0.7, 0.03, 1000, 21, 0.05, np.array([0.0])
    )
    assert "INCONCLUSIVE" in tight_null.verdict()
    assert "underpowered" not in tight_null.verdict()

    positive = stats_mod.BootstrapResult(
        "d", 0.30, 0.10, 0.50, 0.01, 0.1, 1000, 21, 0.05, np.array([0.0])
    )
    assert "SIGNIFICANT" in positive.verdict() and "positive" in positive.verdict()

    negative = stats_mod.BootstrapResult(
        "d", -0.30, -0.50, -0.10, 0.01, 0.1, 1000, 21, 0.05, np.array([0.0])
    )
    assert "negative" in negative.verdict()


def test_analytic_sharpe_se_matches_its_formula():
    """Lo (2002): sqrt((1 + SR^2/2)/T). Verified against a hand computation."""
    assert stats_mod.analytic_sharpe_se(0.5, 28.0) == pytest.approx(
        np.sqrt((1 + 0.5 * 0.25) / 28.0), rel=1e-12
    )
    # More years must mean a smaller standard error.
    assert stats_mod.analytic_sharpe_se(0.5, 50.0) < stats_mod.analytic_sharpe_se(0.5, 10.0)


def test_bootstrap_sharpe_point_estimate_matches_the_direct_calculation():
    r = np.random.default_rng(12).normal(0.0005, 0.01, 1200)
    res = stats_mod.bootstrap_sharpe(r, n_boot=100, block_length=21, seed=1)
    assert res.point == pytest.approx(sharpe_ratio(r), rel=1e-12)
    assert res.ci_low < res.point < res.ci_high


def test_return_correlation_handles_the_obvious_cases():
    a = np.random.default_rng(13).normal(size=500)
    assert stats_mod.return_correlation(a, a) == pytest.approx(1.0)
    assert stats_mod.return_correlation(a, -a) == pytest.approx(-1.0)
