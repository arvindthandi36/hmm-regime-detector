"""Arm D: the persistence-matched, information-free control.

The control is only meaningful if two things hold: the simulated chain really does match the
HMM's persistence, and each draw is costed and executed by exactly the same rules as Arm A.
The second is the one worth guarding hardest, because Arm D is built through a fast numpy path
rather than by calling :func:`regimes.strategy.build_arm` a thousand times. If those two ever
diverged, the comparison would be against a differently-costed strategy and the whole argument
would collapse.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regimes import null_models as nm
from regimes import strategy as strat_mod


@pytest.fixture(scope="module")
def setup(panel, feature_panel, fast_cfg):
    """A trade window and the shared machinery every arm uses."""
    idx = feature_panel.index
    trade_index = idx[300:1500]
    scalar = strat_mod.vol_target_scalar(feature_panel["realised_vol"], fast_cfg)
    simple = panel["adj_close"] / panel["adj_close"].shift(1) - 1.0
    return idx, trade_index, scalar, simple


TRANSMAT = np.array([[0.991, 0.009], [0.012, 0.988]])


# -- the chain itself --------------------------------------------------------------------


def test_stationary_distribution_is_invariant():
    pi = nm.stationary_distribution(TRANSMAT)
    np.testing.assert_allclose(pi @ TRANSMAT, pi, atol=1e-10)
    assert pi.sum() == pytest.approx(1.0)
    # Closed form for a two-state chain: pi_0 = p10 / (p01 + p10).
    assert pi[0] == pytest.approx(0.012 / (0.009 + 0.012), rel=1e-9)


def test_simulated_paths_have_the_requested_shape_and_support():
    rng = np.random.default_rng(0)
    paths = nm.simulate_markov_paths(TRANSMAT, n_steps=500, n_paths=40, rng=rng)
    assert paths.shape == (40, 500)
    assert set(np.unique(paths)).issubset({0, 1})


def test_simulated_persistence_matches_the_transition_matrix():
    """The whole point of the arm: it must actually be persistence-matched.

    Checked on the realised switch rate rather than the fitted matrix, because that is the
    property the comparison relies on.
    """
    rng = np.random.default_rng(1)
    paths = nm.simulate_markov_paths(TRANSMAT, n_steps=40_000, n_paths=8, rng=rng)
    switch_rate = (paths[:, 1:] != paths[:, :-1]).mean()
    pi = nm.stationary_distribution(TRANSMAT)
    expected = pi[0] * TRANSMAT[0, 1] + pi[1] * TRANSMAT[1, 0]
    assert switch_rate == pytest.approx(expected, rel=0.15)


def test_simulated_occupancy_matches_the_stationary_distribution():
    rng = np.random.default_rng(2)
    paths = nm.simulate_markov_paths(TRANSMAT, n_steps=40_000, n_paths=8, rng=rng)
    pi = nm.stationary_distribution(TRANSMAT)
    assert (paths == 0).mean() == pytest.approx(pi[0], abs=0.05)


def test_simulation_is_reproducible_and_seed_sensitive():
    a = nm.simulate_markov_paths(TRANSMAT, 300, 10, np.random.default_rng(7))
    b = nm.simulate_markov_paths(TRANSMAT, 300, 10, np.random.default_rng(7))
    c = nm.simulate_markov_paths(TRANSMAT, 300, 10, np.random.default_rng(8))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


# -- the arm is built by the same rules as Arm A -----------------------------------------


def test_fast_path_matches_the_canonical_build_arm_exactly(setup, fast_cfg):
    """The load-bearing test.

    Arm D's Sharpes come from a vectorised numpy implementation for speed. This asserts that
    implementation against :func:`regimes.strategy.build_arm` -- the same function that builds
    Arms A, B and C -- on the same state path. If this fails, Arm D is not a like-for-like
    control and no comparison against it means anything.
    """
    idx, trade_index, scalar, simple = setup
    rng = np.random.default_rng(11)
    n_draws = 5
    states = nm.simulate_markov_paths(TRANSMAT, len(idx), n_draws, rng)

    result = nm.run_persistence_matched_null(
        feature_index=idx, trade_index=trade_index, scalar=scalar, simple_returns=simple,
        transmat=TRANSMAT, cfg=fast_cfg, observed_sharpe=0.0, observed_time_invested=0.0,
        n_draws=n_draws, seed=11,
    )
    for i in range(n_draws):
        canonical = nm.sharpe_of_single_path(
            states[i], feature_index=idx, trade_index=trade_index, scalar=scalar,
            simple_returns=simple, cfg=fast_cfg,
        )
        assert result.sharpes[i] == pytest.approx(canonical, rel=1e-12), f"draw {i}"


def test_null_arm_respects_the_execution_lag(setup, fast_cfg):
    """Changing the lag must change the result, or the lag is not being applied."""
    from dataclasses import replace

    idx, trade_index, scalar, simple = setup
    kwargs = dict(
        feature_index=idx, trade_index=trade_index, scalar=scalar, simple_returns=simple,
        transmat=TRANSMAT, observed_sharpe=0.0, observed_time_invested=0.0, n_draws=20, seed=3,
    )
    lagged = nm.run_persistence_matched_null(cfg=fast_cfg, **kwargs)
    unlagged = nm.run_persistence_matched_null(
        cfg=replace(fast_cfg, strategy=replace(fast_cfg.strategy, execution_lag=1)), **kwargs
    )
    assert not np.allclose(lagged.sharpes, unlagged.sharpes)


def test_null_arm_pays_costs(setup, fast_cfg):
    """Higher costs must lower the whole null distribution."""
    from dataclasses import replace

    idx, trade_index, scalar, simple = setup
    kwargs = dict(
        feature_index=idx, trade_index=trade_index, scalar=scalar, simple_returns=simple,
        transmat=TRANSMAT, observed_sharpe=0.0, observed_time_invested=0.0, n_draws=50, seed=4,
    )
    cheap = nm.run_persistence_matched_null(cfg=fast_cfg, **kwargs)
    dear = nm.run_persistence_matched_null(
        cfg=replace(fast_cfg, strategy=replace(fast_cfg.strategy, cost_bps=60.0)), **kwargs
    )
    assert dear.sharpes.mean() < cheap.sharpes.mean()


def test_null_arm_time_invested_tracks_the_stationary_distribution(setup, fast_cfg):
    """Matched persistence should also mean matched average exposure, not just matched dwell."""
    idx, trade_index, scalar, simple = setup
    result = nm.run_persistence_matched_null(
        feature_index=idx, trade_index=trade_index, scalar=scalar, simple_returns=simple,
        transmat=TRANSMAT, cfg=fast_cfg, observed_sharpe=0.0, observed_time_invested=0.0,
        n_draws=200, seed=5,
    )
    pi0 = nm.stationary_distribution(TRANSMAT)[0]
    assert result.time_invested.mean() == pytest.approx(pi0, abs=0.08)


# -- the reported statistics -------------------------------------------------------------


def test_percentile_and_p_value_are_consistent(setup, fast_cfg):
    idx, trade_index, scalar, simple = setup
    result = nm.run_persistence_matched_null(
        feature_index=idx, trade_index=trade_index, scalar=scalar, simple_returns=simple,
        transmat=TRANSMAT, cfg=fast_cfg, observed_sharpe=0.0, observed_time_invested=0.0,
        n_draws=100, seed=6,
    )
    median = float(np.median(result.sharpes))
    assert result.percentile_of(median) == pytest.approx(50.0, abs=2.0)
    assert result.p_value_for(median) == pytest.approx(0.5, abs=0.05)

    # Monotone: a better arm must sit higher and be harder for the null to beat.
    lo, hi = np.percentile(result.sharpes, [10, 90])
    assert result.percentile_of(lo) < result.percentile_of(hi)
    assert result.p_value_for(lo) > result.p_value_for(hi)


def test_p_value_is_never_zero(setup, fast_cfg):
    """1,000 draws cannot resolve a probability below ~1/1000; claiming zero would overstate."""
    idx, trade_index, scalar, simple = setup
    result = nm.run_persistence_matched_null(
        feature_index=idx, trade_index=trade_index, scalar=scalar, simple_returns=simple,
        transmat=TRANSMAT, cfg=fast_cfg, observed_sharpe=0.0, observed_time_invested=0.0,
        n_draws=50, seed=9,
    )
    assert result.p_value_for(1e9) == pytest.approx(1.0 / 51.0)
    assert result.p_value_for(-1e9) == pytest.approx(1.0)


def test_summary_is_json_serialisable_and_complete(setup, fast_cfg):
    import json

    idx, trade_index, scalar, simple = setup
    result = nm.run_persistence_matched_null(
        feature_index=idx, trade_index=trade_index, scalar=scalar, simple_returns=simple,
        transmat=TRANSMAT, cfg=fast_cfg, observed_sharpe=0.5, observed_time_invested=0.55,
        n_draws=30, seed=10,
    )
    payload = result.summary()
    json.dumps(payload)  # must not raise
    for key in (
        "null_sharpe_mean", "null_sharpe_percentiles", "arm_A_percentile_in_null",
        "p_value_null_beats_arm_A", "expected_durations_days", "stationary_distribution",
    ):
        assert key in payload


def test_trade_index_outside_the_feature_index_is_rejected(setup, fast_cfg):
    idx, _, scalar, simple = setup
    bogus = pd.DatetimeIndex(["1900-01-02", "1900-01-03"])
    with pytest.raises(ValueError, match="not contained"):
        nm.run_persistence_matched_null(
            feature_index=idx, trade_index=bogus, scalar=scalar, simple_returns=simple,
            transmat=TRANSMAT, cfg=fast_cfg, observed_sharpe=0.0, observed_time_invested=0.0,
            n_draws=2, seed=1,
        )
