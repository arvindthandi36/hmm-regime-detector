"""No look-ahead. The test the whole repository stands on.

The technique throughout: **perturb a future observation and assert the past did not move.**
That is a structural check, not a statistical one -- it fails on a construction error
regardless of what the data happens to look like.

Every no-look-ahead test here is paired with a **power check** asserting that something
downstream of the perturbation *did* change. Without that, a test asserting "nothing changed"
would also pass if the perturbation silently did nothing, if the arrays were empty, or if the
comparison were vacuous. A test that cannot fail is not evidence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regimes import features as feat_mod
from regimes.model import fit_hmm
from regimes.walkforward import make_folds, run_walk_forward


@pytest.fixture(scope="module")
def fitted(short_features, fast_cfg):
    return fit_hmm(
        short_features.to_numpy(),
        fast_cfg.model,
        feature_names=feat_mod.feature_names(fast_cfg.features),
        vol_index=feat_mod.vol_feature_index(fast_cfg.features),
    )


# -- the core invariant ------------------------------------------------------------------


def test_filtered_inference_ignores_future_observations(fitted, short_features):
    """Perturbing observation j leaves every filtered posterior before j bit-identical."""
    X = short_features.to_numpy().copy()
    j = 900
    base = fitted.filtered(X)

    X_perturbed = X.copy()
    X_perturbed[j] = X_perturbed[j] + 25.0  # an implausibly large shock, so it cannot be missed

    perturbed = fitted.filtered(X_perturbed)

    np.testing.assert_array_equal(
        base[:j],
        perturbed[:j],
        err_msg="a future observation changed a past filtered posterior: look-ahead",
    )


def test_filtered_lookahead_test_has_power(fitted, short_features):
    """The perturbation must actually move something, or the test above proves nothing."""
    X = short_features.to_numpy().copy()
    j = 900
    base = fitted.filtered(X)
    X_perturbed = X.copy()
    X_perturbed[j] = X_perturbed[j] + 25.0
    perturbed = fitted.filtered(X_perturbed)

    assert not np.array_equal(base[j:], perturbed[j:]), (
        "the perturbation changed nothing at or after j, so the no-look-ahead assertion is "
        "vacuous"
    )


def test_smoothed_inference_does_use_the_future(fitted, short_features):
    """The contrast that makes the distinction real.

    Smoothing conditions on the whole sequence, so a future shock *must* propagate backwards.
    If this ever passed, `smoothed` would secretly be causal and the look-ahead diagnostic in
    the README would be measuring nothing.
    """
    X = short_features.to_numpy().copy()
    j = 900
    base = fitted.smoothed(X)
    X_perturbed = X.copy()
    X_perturbed[j] = X_perturbed[j] + 25.0
    perturbed = fitted.smoothed(X_perturbed)

    assert not np.allclose(base[:j], perturbed[:j]), (
        "smoothed inference did not react to a future observation; the filtered/smoothed "
        "distinction the study reports would be meaningless"
    )


def test_viterbi_is_not_prefix_consistent(fitted, short_features):
    """Same contrast for the MAP path, which is what `hmmlearn.predict` returns.

    Tested by prefix consistency rather than by perturbation, and the distinction matters. A
    single perturbed observation need not move a *hard* MAP path at all -- when the transition
    prior is strong the path can absorb an outlier without switching -- so a perturbation test
    here is flaky on well-separated data even though Viterbi is definitively non-causal.

    Prefix consistency tests the property directly. ``filtered`` satisfies it
    (``test_filtered_is_prefix_consistent``); Viterbi must not, because decoding the whole
    sequence lets later observations revise earlier labels. Finding *any* prefix where the two
    disagree is proof the future is being used.
    """
    X = short_features.to_numpy()
    full = fitted.viterbi(X)
    disagrees = any(
        not np.array_equal(fitted.viterbi(X[:cut]), full[:cut])
        for cut in range(50, len(X), 37)
    )
    assert disagrees, (
        "the Viterbi path is prefix-consistent, which would make it causal. Either the "
        "implementation is not Viterbi, or the look-ahead diagnostic measures nothing."
    )


# -- features ----------------------------------------------------------------------------


def test_features_never_reach_forward(panel, fast_cfg):
    """A future price cannot change a past feature row."""
    j = 800
    base = feat_mod.build_features(panel, fast_cfg.features)

    perturbed_panel = panel.copy()
    for col in ("open", "high", "low", "close", "adj_close"):
        perturbed_panel.iloc[j, perturbed_panel.columns.get_loc(col)] *= 1.35

    perturbed = feat_mod.build_features(perturbed_panel, fast_cfg.features)
    # The cutoff must come from the PRICE index: the feature panel drops a warm-up period, so
    # position j in one frame is a different date from position j in the other.
    cutoff = panel.index[j - 1]

    pd.testing.assert_frame_equal(
        base.loc[:cutoff],
        perturbed.loc[:cutoff],
        check_exact=True,
        obj="feature rows at or before the perturbation",
    )
    assert len(base.loc[:cutoff]) > 100, "cutoff left too few rows to be a real check"
    assert not base.loc[cutoff:].equals(perturbed.loc[cutoff:]), "perturbation had no effect"


@pytest.mark.parametrize("column", ["log_return", "realised_vol", "autocorr_1", "momentum"])
def test_each_feature_individually_is_backward_looking(panel, fast_cfg, column):
    """Checked per feature, so a single leaking column cannot hide behind three clean ones."""
    j = 700
    base = feat_mod.build_features(panel, fast_cfg.features)[column]
    perturbed_panel = panel.copy()
    perturbed_panel.iloc[j, perturbed_panel.columns.get_loc("adj_close")] *= 1.4
    perturbed = feat_mod.build_features(perturbed_panel, fast_cfg.features)[column]

    cutoff = panel.index[j - 1]  # price-frame position, not feature-frame position
    pd.testing.assert_series_equal(
        base.loc[:cutoff], perturbed.loc[:cutoff], check_exact=True, obj=column
    )
    assert not base.loc[cutoff:].equals(perturbed.loc[cutoff:]), f"{column}: no effect"


def test_no_feature_is_a_shifted_future_return(panel, fast_cfg):
    """Guards the specific construction error of building a feature from a forward return.

    A feature accidentally defined as tomorrow's return would correlate with it at ~1.0. This
    is a coarse net -- it cannot detect subtle leakage, and the perturbation tests above are
    the real defence -- but it catches the single most damaging mistake outright.
    """
    F = feat_mod.build_features(panel, fast_cfg.features)
    nxt = feat_mod.forward_return(panel, F.index)
    joined = pd.concat([F, nxt], axis=1).dropna()
    for col in F.columns:
        rho = abs(joined[col].corr(joined["next_day_return"]))
        assert rho < 0.5, f"{col} correlates {rho:.3f} with the next day's return"


# -- the walk-forward as a whole ---------------------------------------------------------


def test_walk_forward_oos_inference_ignores_later_data(short_features, fast_cfg):
    """The end-to-end version, on the object the strategy actually consumes.

    Perturb a feature row inside a late fold. Every out-of-sample row belonging to a fold that
    both trained and inferred strictly before that row must be untouched -- the fold's
    training slice excludes it and the fold's filter never reaches it.
    """
    X = short_features
    folds = make_folds(len(X), fast_cfg)
    assert len(folds) >= 4, "need several folds for this test to mean anything"

    target_fold = folds[len(folds) // 2 + 1]
    j = target_fold.oos_start + 3  # inside that fold's out-of-sample block

    base = run_walk_forward(X, fast_cfg)
    perturbed_panel = X.copy()
    # A large but physically plausible shock: five column standard deviations. An arbitrarily
    # huge value would instead drive EM to a degenerate covariance and test the numerics
    # rather than the causality.
    perturbed_panel.iloc[j] = perturbed_panel.iloc[j] + 5.0 * X.std(axis=0)
    perturbed = run_walk_forward(perturbed_panel, fast_cfg)

    # Rows from folds that finish before j are unaffected by construction.
    safe = target_fold.oos_start - folds[0].oos_start
    np.testing.assert_array_equal(
        base.filtered_prob.to_numpy()[:safe],
        perturbed.filtered_prob.to_numpy()[:safe],
        err_msg="a later observation changed earlier out-of-sample filtered inference",
    )
    assert not np.array_equal(
        base.filtered_prob.to_numpy()[safe:], perturbed.filtered_prob.to_numpy()[safe:]
    ), "perturbation had no effect anywhere: the assertion above is vacuous"


def test_training_slices_never_overlap_their_own_oos_block(short_features, fast_cfg):
    """Structural: no fold may train on a row it then predicts."""
    folds = make_folds(len(short_features), fast_cfg)
    for f in folds:
        assert f.train_end <= f.oos_start, f"fold {f.index} trains past its own OOS start"
        assert f.train_start < f.train_end
        assert f.oos_start < f.oos_end


def test_oos_blocks_tile_the_sample_without_overlap(short_features, fast_cfg):
    """Every out-of-sample day appears exactly once, so nothing is double counted or dropped."""
    folds = make_folds(len(short_features), fast_cfg)
    covered = np.concatenate([np.arange(f.oos_start, f.oos_end) for f in folds])
    assert len(covered) == len(set(covered.tolist())), "out-of-sample blocks overlap"
    assert covered.min() == fast_cfg.walkforward.min_train
    assert covered.max() == len(short_features) - 1
    np.testing.assert_array_equal(covered, np.arange(covered.min(), covered.max() + 1))


def test_scaler_is_fitted_on_training_data_only(short_features, fast_cfg):
    """The quietest look-ahead route: standardising with statistics from the full sample."""
    X = short_features.to_numpy()
    train = X[:600]
    model = fit_hmm(
        train,
        fast_cfg.model,
        feature_names=feat_mod.feature_names(fast_cfg.features),
        vol_index=feat_mod.vol_feature_index(fast_cfg.features),
    )
    np.testing.assert_allclose(model.scaler.mean, train.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(model.scaler.scale, train.std(axis=0, ddof=1), rtol=1e-12)
    # And it must NOT match the full-sample statistics.
    assert not np.allclose(model.scaler.mean, X.mean(axis=0)), (
        "scaler statistics match the full sample: it was fitted out of sample"
    )
