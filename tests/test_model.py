"""Model layer: state identification, and the hand-written inference against hmmlearn.

The permutation tests matter more than they look. Without a fixed ordering rule, state 0 in
one refit is unrelated to state 0 in the next, the concatenated regime series is noise, and
every performance number downstream is an artefact of arbitrary labelling.
"""

from __future__ import annotations

import numpy as np
import pytest
from hmmlearn.hmm import GaussianHMM

from regimes import features as feat_mod
from regimes.model import (
    FittedHMM,
    Standardiser,
    _apply_permutation,
    _permutation,
    fit_hmm,
    n_parameters,
)
from regimes.walkforward import run_walk_forward


@pytest.fixture(scope="module")
def fitted(short_features, fast_cfg) -> FittedHMM:
    return fit_hmm(
        short_features.to_numpy(),
        fast_cfg.model,
        feature_names=feat_mod.feature_names(fast_cfg.features),
        vol_index=feat_mod.vol_feature_index(fast_cfg.features),
    )


# -- state identification ----------------------------------------------------------------


def test_states_are_ordered_by_volatility_ascending(fitted, fast_cfg):
    """The pre-registered rule: state 0 is the calmest (PREREGISTRATION.md section 4.1)."""
    vol_idx = feat_mod.vol_feature_index(fast_cfg.features)
    vol_means = fitted.means[:, vol_idx]
    assert np.all(np.diff(vol_means) > 0), f"states not ordered by volatility: {vol_means}"


def test_ordering_is_identical_in_original_units(fitted, fast_cfg):
    """Standardisation is a positive affine map, so it cannot reorder the states.

    Asserted rather than assumed, because if it ever failed the permutation applied to the
    fitted parameters would not match the interpretation given in the README.
    """
    vol_idx = feat_mod.vol_feature_index(fast_cfg.features)
    orig = fitted.means_original_units()[:, vol_idx]
    assert np.all(np.diff(orig) > 0), f"ordering differs in original units: {orig}"


def test_permutation_rule_is_deterministic_and_total():
    """Same input, same permutation; ties broken by index so the rule always returns one answer."""
    means = np.array([[0.0, 3.0], [0.0, 1.0], [0.0, 2.0]])
    np.testing.assert_array_equal(_permutation(means, 1), np.array([1, 2, 0]))
    tied = np.array([[0.0, 1.0], [0.0, 1.0]])
    np.testing.assert_array_equal(_permutation(tied, 1), np.array([0, 1]))
    for _ in range(5):
        np.testing.assert_array_equal(_permutation(means, 1), _permutation(means, 1))


def test_permutation_is_applied_consistently_to_every_parameter():
    """A relabelling that touched the means but not the transition matrix would be silent.

    Constructed so the correct answer is known by hand: state 1 has the lower volatility, so
    the rule must swap the two states everywhere, including *both* axes of the transition
    matrix.
    """
    startprob = np.array([0.3, 0.7])
    transmat = np.array([[0.9, 0.1], [0.2, 0.8]])
    means = np.array([[0.0, 5.0], [0.0, 1.0]])  # state 1 is calmer
    covars = np.array([np.diag([4.0, 4.0]), np.diag([1.0, 1.0])])

    perm = _permutation(means, 1)
    np.testing.assert_array_equal(perm, np.array([1, 0]))
    sp, tm, mu, cv = _apply_permutation(perm, startprob, transmat, means, covars)

    np.testing.assert_allclose(sp, [0.7, 0.3])
    np.testing.assert_allclose(tm, [[0.8, 0.2], [0.1, 0.9]])
    np.testing.assert_allclose(mu, [[0.0, 1.0], [0.0, 5.0]])
    np.testing.assert_allclose(cv[0], np.diag([1.0, 1.0]))
    # Rows must still be a valid stochastic matrix after relabelling.
    np.testing.assert_allclose(tm.sum(axis=1), 1.0)
    np.testing.assert_allclose(sp.sum(), 1.0)


def test_label_ordering_holds_across_every_refit(short_features, fast_cfg):
    """Label stability across the walk-forward: the property the concatenated series needs."""
    wf = run_walk_forward(short_features, fast_cfg)
    vol_idx = feat_mod.vol_feature_index(fast_cfg.features)
    assert len(wf.folds) >= 3
    for fr in wf.folds:
        vols = fr.model.means[:, vol_idx]
        assert np.all(np.diff(vols) > 0), (
            f"fold {fr.spec.index} violates the state ordering rule: {vols}"
        )
        assert np.all(np.diff(fr.model.state_return_vol()) != 0)


def test_transition_matrix_stays_a_valid_stochastic_matrix(short_features, fast_cfg):
    wf = run_walk_forward(short_features, fast_cfg)
    for fr in wf.folds:
        m = fr.model
        np.testing.assert_allclose(m.transmat.sum(axis=1), 1.0, atol=1e-10)
        np.testing.assert_allclose(m.startprob.sum(), 1.0, atol=1e-10)
        assert (m.transmat >= 0).all()


# -- inference cross-checks --------------------------------------------------------------


def test_emission_logprob_matches_hmmlearn(fitted, short_features):
    """Our Gaussian density equals hmmlearn's, so using public parameters costs nothing.

    This is what licenses avoiding hmmlearn's private `_compute_log_likelihood` in the
    inference path: the dependency is checked rather than trusted.
    """
    X = short_features.to_numpy()
    ref = GaussianHMM(n_components=fitted.n_states, covariance_type="full")
    ref.startprob_, ref.transmat_ = fitted.startprob, fitted.transmat
    ref.means_, ref.covars_ = fitted.means, fitted.covars

    ours = fitted.emission_logprob(X)
    theirs = ref._compute_log_likelihood(fitted.scaler.transform(X))
    np.testing.assert_allclose(ours, theirs, rtol=1e-10, atol=1e-10)


def test_smoothed_matches_hmmlearn_posterior(fitted, short_features):
    X = short_features.to_numpy()
    ref = GaussianHMM(n_components=fitted.n_states, covariance_type="full")
    ref.startprob_, ref.transmat_ = fitted.startprob, fitted.transmat
    ref.means_, ref.covars_ = fitted.means, fitted.covars
    _, theirs = ref.score_samples(fitted.scaler.transform(X))
    np.testing.assert_allclose(fitted.smoothed(X), theirs, rtol=1e-8, atol=1e-10)


def test_viterbi_matches_hmmlearn(fitted, short_features):
    X = short_features.to_numpy()
    ref = GaussianHMM(n_components=fitted.n_states, covariance_type="full")
    ref.startprob_, ref.transmat_ = fitted.startprob, fitted.transmat
    ref.means_, ref.covars_ = fitted.means, fitted.covars
    np.testing.assert_array_equal(fitted.viterbi(X), ref.predict(fitted.scaler.transform(X)))


def test_loglikelihood_matches_hmmlearn(fitted, short_features):
    X = short_features.to_numpy()
    ref = GaussianHMM(n_components=fitted.n_states, covariance_type="full")
    ref.startprob_, ref.transmat_ = fitted.startprob, fitted.transmat
    ref.means_, ref.covars_ = fitted.means, fitted.covars
    assert fitted.loglikelihood(X) == pytest.approx(
        ref.score(fitted.scaler.transform(X)), rel=1e-10
    )


def test_posteriors_are_probability_distributions(fitted, short_features):
    X = short_features.to_numpy()
    for name, post in (("filtered", fitted.filtered(X)), ("smoothed", fitted.smoothed(X))):
        np.testing.assert_allclose(post.sum(axis=1), 1.0, atol=1e-9, err_msg=name)
        assert (post >= -1e-12).all(), name
        assert (post <= 1.0 + 1e-12).all(), name


def test_filtered_and_smoothed_are_not_the_same_object(fitted, short_features):
    """If these ever agreed everywhere, the look-ahead diagnostic would be measuring nothing."""
    X = short_features.to_numpy()
    assert not np.allclose(fitted.filtered(X), fitted.smoothed(X))


def test_filtered_first_row_uses_only_the_first_observation(fitted, short_features):
    """The forward recursion's base case: alpha_1 depends on pi and b(x_1) alone."""
    X = short_features.to_numpy()
    full = fitted.filtered(X)[0]
    single = fitted.filtered(X[:1])[0]
    np.testing.assert_allclose(full, single, rtol=1e-12)


def test_filtered_is_prefix_consistent(fitted, short_features):
    """Filtering a prefix gives the same answers as filtering the whole series and truncating.

    This is the property that makes the walk-forward's "filter from train start through the
    OOS block" construction legitimate.
    """
    X = short_features.to_numpy()
    for cut in (50, 300, 811):
        np.testing.assert_allclose(
            fitted.filtered(X[:cut]), fitted.filtered(X)[:cut], rtol=1e-10, atol=1e-12
        )


# -- fit mechanics -----------------------------------------------------------------------


def test_parameter_count_matches_the_preregistration():
    """PREREGISTRATION.md section 4 states 31 for K=2, d=4, full; and 50 for K=3."""
    assert n_parameters(2, 4, "full") == 31
    assert n_parameters(3, 4, "full") == 50
    assert n_parameters(2, 4, "diag") == 8 + 8 + 2 + 1
    # Full covariance must always cost more than diagonal for d > 1.
    assert n_parameters(2, 4, "full") > n_parameters(2, 4, "diag")


def test_bic_matches_its_definition(fitted):
    expected = -2.0 * fitted.train_loglik + fitted.n_params * np.log(fitted.train_n)
    assert fitted.bic == pytest.approx(expected, rel=1e-12)


def test_multiple_restarts_keep_the_best_likelihood(fitted):
    """The retained fit must be the best of the restarts, not merely the last one."""
    assert fitted.restart_logliks, "no restart log-likelihoods recorded"
    assert fitted.train_loglik == pytest.approx(max(fitted.restart_logliks), rel=1e-12)


def test_expected_durations_follow_from_the_transition_matrix(fitted):
    """Duration is geometric with mean 1/(1 - A_kk); asserted so the README figure is checkable."""
    expected = 1.0 / (1.0 - np.diag(fitted.transmat))
    np.testing.assert_allclose(fitted.expected_durations(), expected, rtol=1e-9)


def test_stationary_distribution_is_invariant_under_the_transition_matrix(fitted):
    pi = fitted.stationary_distribution()
    np.testing.assert_allclose(pi @ fitted.transmat, pi, atol=1e-8)
    assert pi.sum() == pytest.approx(1.0)


def test_standardiser_round_trips_and_survives_a_constant_column():
    """A zero-variance feature within a fold must not produce infinities."""
    X = np.column_stack([np.arange(50.0), np.full(50, 3.0)])
    s = Standardiser.fit(X)
    Z = s.transform(X)
    assert np.isfinite(Z).all()
    np.testing.assert_allclose(Z[:, 1], 0.0)
    np.testing.assert_allclose(Z[:, 0].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(Z[:, 0].std(ddof=1), 1.0, rtol=1e-12)
