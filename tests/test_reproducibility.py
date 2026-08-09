"""Reproducibility: a fixed seed must give identical results, every time and every way.

Reproducibility here is stronger than "the seed is set". EM is sensitive to initialisation,
the walk-forward can run in parallel, and the bootstrap draws tens of millions of random
numbers -- each is a route by which two runs of the same specification could disagree. These
tests close all three.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regimes import features as feat_mod
from regimes import stats as stats_mod
from regimes import strategy as strat_mod
from regimes.model import fit_hmm
from regimes.walkforward import run_walk_forward


def test_repeated_fits_are_bit_identical(short_features, fast_cfg):
    kwargs = {
        "feature_names": feat_mod.feature_names(fast_cfg.features),
        "vol_index": feat_mod.vol_feature_index(fast_cfg.features),
    }
    a = fit_hmm(short_features.to_numpy(), fast_cfg.model, **kwargs)
    b = fit_hmm(short_features.to_numpy(), fast_cfg.model, **kwargs)

    np.testing.assert_array_equal(a.transmat, b.transmat)
    np.testing.assert_array_equal(a.means, b.means)
    np.testing.assert_array_equal(a.covars, b.covars)
    np.testing.assert_array_equal(a.startprob, b.startprob)
    assert a.train_loglik == b.train_loglik
    assert a.permutation == b.permutation
    assert a.restart_logliks == b.restart_logliks


def test_a_different_seed_gives_a_different_fit(short_features, fast_cfg):
    """Confirms the seed is actually wired into EM initialisation.

    Without this, the test above would also pass if the seed were ignored and the fit were
    deterministic for some unrelated reason.
    """
    from dataclasses import replace

    kwargs = {
        "feature_names": feat_mod.feature_names(fast_cfg.features),
        "vol_index": feat_mod.vol_feature_index(fast_cfg.features),
    }
    a = fit_hmm(short_features.to_numpy(), fast_cfg.model, **kwargs)
    b = fit_hmm(
        short_features.to_numpy(), replace(fast_cfg.model, seed=fast_cfg.model.seed + 991), **kwargs
    )
    # The optima may coincide, but the restart trajectory must not be identical.
    assert a.restart_logliks != b.restart_logliks or not np.array_equal(a.means, b.means)


def test_walk_forward_is_reproducible(short_features, fast_cfg):
    a = run_walk_forward(short_features, fast_cfg)
    b = run_walk_forward(short_features, fast_cfg)
    pd.testing.assert_frame_equal(a.filtered_prob, b.filtered_prob, check_exact=True)
    pd.testing.assert_frame_equal(a.smoothed_prob, b.smoothed_prob, check_exact=True)
    pd.testing.assert_series_equal(a.viterbi_state, b.viterbi_state, check_exact=True)


def test_parallel_and_serial_walk_forward_agree_to_numerical_tolerance(
    short_features, fast_cfg
):
    """Parallelism is an optimisation and must not be able to change a published number.

    Asserted to a tolerance rather than bit-identity, and the reason is worth stating
    precisely. Within one process the fits are bit-identical (the test above). Across
    processes they are not: on this platform numpy dispatches to Apple Accelerate, whose
    reduction order depends on runtime decisions made per process, so a worker and the parent
    can differ in the last few significant figures. Measured at order 1e-11.

    The tolerance here is 1e-8 -- seven orders of magnitude below anything that could change a
    reported figure, but still tight enough to catch a real defect: a mis-seeded worker, a
    fold assigned to the wrong slice, or a scaler fitted on the wrong window would all move
    results by far more than this.
    """
    serial = run_walk_forward(short_features, fast_cfg, n_jobs=1)
    parallel = run_walk_forward(short_features, fast_cfg, n_jobs=2)

    np.testing.assert_allclose(
        serial.filtered_prob.to_numpy(), parallel.filtered_prob.to_numpy(), atol=1e-8
    )
    pd.testing.assert_index_equal(serial.filtered_prob.index, parallel.filtered_prob.index)
    for fs, fp in zip(serial.folds, parallel.folds, strict=True):
        np.testing.assert_allclose(fs.model.transmat, fp.model.transmat, atol=1e-8)
        np.testing.assert_allclose(fs.model.means, fp.model.means, atol=1e-8)
        assert fs.model.train_loglik == pytest.approx(fp.model.train_loglik, abs=1e-6)
        assert fs.model.permutation == fp.model.permutation


def test_parallelism_cannot_change_a_reported_number(panel, feature_panel, fast_cfg):
    """The property that actually matters, checked on the output rather than the intermediate.

    A 1e-11 difference in a posterior could in principle flip a signal if a probability sat
    exactly on the 0.5 entry threshold. This asserts it does not happen: the arms' Sharpe
    ratios agree to 12 significant figures whichever way the walk-forward was executed.
    """
    out = []
    for jobs in (1, 2):
        wf = run_walk_forward(feature_panel.iloc[:1400], fast_cfg, n_jobs=jobs)
        arms = strat_mod.run_arms(panel, feature_panel, wf.filtered_prob, fast_cfg)
        out.append({n: strat_mod.sharpe_ratio(a.net_return.to_numpy()) for n, a in arms.items()})
    for name in out[0]:
        assert out[0][name] == pytest.approx(out[1][name], rel=1e-12), name


def test_bootstrap_is_reproducible():
    rng_returns = np.random.default_rng(3).normal(0.0004, 0.01, (2, 1500))
    a, b = rng_returns
    kwargs = {"n_boot": 200, "block_length": 21, "seed": 20260809}
    r1 = stats_mod.paired_bootstrap_sharpe_difference(a, b, **kwargs)
    r2 = stats_mod.paired_bootstrap_sharpe_difference(a, b, **kwargs)
    assert r1.point == r2.point
    assert r1.ci_low == r2.ci_low and r1.ci_high == r2.ci_high
    assert r1.p_value == r2.p_value
    np.testing.assert_array_equal(r1.replicates, r2.replicates)


def test_bootstrap_seed_changes_the_replicates():
    rng_returns = np.random.default_rng(4).normal(0.0004, 0.01, (2, 1500))
    a, b = rng_returns
    base = {"n_boot": 200, "block_length": 21}
    r1 = stats_mod.paired_bootstrap_sharpe_difference(a, b, seed=1, **base)
    r2 = stats_mod.paired_bootstrap_sharpe_difference(a, b, seed=2, **base)
    assert r1.point == r2.point  # the point estimate does not depend on the resampling
    assert not np.array_equal(r1.replicates, r2.replicates)


def test_end_to_end_arms_are_reproducible(panel, feature_panel, fast_cfg):
    """The property that matters: two runs of the study produce the same return streams."""
    out = []
    for _ in range(2):
        wf = run_walk_forward(feature_panel.iloc[:1400], fast_cfg)
        out.append(strat_mod.run_arms(panel, feature_panel, wf.filtered_prob, fast_cfg))
    for name in out[0]:
        pd.testing.assert_series_equal(
            out[0][name].net_return, out[1][name].net_return, check_exact=True, obj=name
        )
        assert out[0][name].metrics() == out[1][name].metrics()
