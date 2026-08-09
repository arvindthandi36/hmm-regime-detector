"""Emission diagnostics and mixture emissions. DECISIONS.md D-32.

The residual diagnostic only means something if the whitening is correct: if `L_k^{-1}(x-mu_k)`
were computed wrongly, a correctly specified model would look misspecified and vice versa. So
the tests here check the whitening against data whose answer is known by construction, rather
than only checking that the numbers come out.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from regimes import diagnostics as diag
from regimes import features as feat_mod
from regimes.model import fit_gmm_hmm, fit_hmm, n_parameters, n_parameters_mixture
from regimes.walkforward import run_walk_forward


@pytest.fixture(scope="module")
def wf(short_features, fast_cfg):
    return run_walk_forward(short_features, fast_cfg)


# -- whitening is correct ----------------------------------------------------------------


def test_whitening_recovers_standard_normal_from_a_known_gaussian():
    """The calibration check: correctly specified data must whiten to excess kurtosis ~0.

    Draws from an explicit multivariate normal, whitens with the true parameters, and asserts
    the result is standard. If this failed, every kurtosis number the study reports would be
    measuring the whitening rather than the model.
    """
    rng = np.random.default_rng(0)
    d = 3
    A = rng.normal(size=(d, d))
    cov = A @ A.T + np.eye(d)
    mean = rng.normal(size=d)
    X = rng.multivariate_normal(mean, cov, size=60_000)

    L = np.linalg.cholesky(cov)
    Z = np.linalg.solve(L, (X - mean).T).T

    np.testing.assert_allclose(Z.mean(axis=0), 0.0, atol=0.03)
    np.testing.assert_allclose(Z.std(axis=0, ddof=1), 1.0, atol=0.03)
    from scipy import stats

    assert abs(stats.kurtosis(Z[:, 0], fisher=True)) < 0.1
    # And the components must be uncorrelated after whitening.
    assert abs(np.corrcoef(Z[:, 0], Z[:, 1])[0, 1]) < 0.03


def test_whitening_detects_a_fat_tail_it_should_detect():
    """Power check: mis-specified data must show up as excess kurtosis."""
    from scipy import stats

    rng = np.random.default_rng(1)
    heavy = rng.standard_t(4, size=40_000)
    assert stats.kurtosis(heavy / heavy.std(), fisher=True) > 1.0


def test_residuals_cover_every_out_of_sample_day(wf, short_features):
    residuals = diag.whitened_residuals(wf, short_features)
    assert len(residuals) == len(wf.filtered_prob)
    assert residuals.index.equals(wf.filtered_prob.index.sort_values())
    assert set(residuals["state"].unique()) <= set(range(wf.n_states))


def test_residual_scale_is_sane(wf, short_features):
    """The scale must be of order 1, or the whitening itself is broken.

    Only the *scale* is asserted. The residual mean is deliberately not required to be zero:
    observations are grouped by the state the filter assigned, and the filter is sticky by
    design -- it carries a prior belief from the transition matrix and will hold an
    observation in a state whose mean is some distance away. A location offset is a property
    of filtered assignment, not a defect, and it cannot affect the reported excess kurtosis,
    which is computed about the sample mean.
    """
    residuals = diag.whitened_residuals(wf, short_features)
    features = [c for c in residuals.columns if c != "state"]
    for f in features:
        assert 0.4 < residuals[f].std(ddof=1) < 3.0, f
        assert np.isfinite(residuals[f]).all(), f


def test_excess_kurtosis_is_invariant_to_a_location_shift(wf, short_features):
    """Guards the claim in the test above: an offset cannot move the headline statistic."""
    from scipy import stats

    residuals = diag.whitened_residuals(wf, short_features)
    column = residuals["log_return"].to_numpy()
    assert stats.kurtosis(column, fisher=True) == pytest.approx(
        stats.kurtosis(column + 5.0, fisher=True), rel=1e-9
    )


def test_normality_report_is_complete_and_serialisable(wf, short_features):
    import json

    report = diag.normality_report(diag.whitened_residuals(wf, short_features))
    json.dumps(report)
    assert report["n_observations"] > 0
    assert "pooled" in report and "by_state" in report
    for f, stats_block in report["pooled"].items():
        assert {"excess_kurtosis", "skewness", "jarque_bera_p", "n"} <= set(stats_block), f


def test_raw_return_kurtosis_is_positive_for_equities(feature_panel, wf):
    """Daily equity returns are leptokurtic; if this were ~0 the comparison would be moot."""
    raw = diag.raw_return_kurtosis(feature_panel, wf.filtered_prob.index)
    assert raw["excess_kurtosis"] > 0.5


def test_mixture_covariance_matches_the_law_of_total_covariance():
    """Mixture covariance must include the between-component spread, not just the within.

    Checked against a case where the components have identical covariance but different means,
    so the entire answer is the between-component term.
    """
    weights = np.array([0.5, 0.5])
    means = np.array([[-2.0, 0.0], [2.0, 0.0]])
    covars = np.array([np.eye(2), np.eye(2)])
    cov = diag._mixture_covariance(weights, means, covars)
    # Var = within (1) + between (mean +/- 2 about 0 => variance 4) = 5 on the first axis.
    assert cov[0, 0] == pytest.approx(5.0)
    assert cov[1, 1] == pytest.approx(1.0)
    np.testing.assert_allclose(cov, cov.T)


# -- mixture emissions --------------------------------------------------------------------


@pytest.fixture(scope="module")
def mixture_model(short_features, fast_cfg):
    return fit_gmm_hmm(
        short_features.to_numpy(),
        replace(fast_cfg.model, n_init=2, n_iter=40),
        feature_names=feat_mod.feature_names(fast_cfg.features),
        vol_index=feat_mod.vol_feature_index(fast_cfg.features),
        n_mix=2,
    )


def test_mixture_model_reports_itself_as_a_mixture(mixture_model):
    assert mixture_model.is_mixture
    assert mixture_model.n_mix == 2
    assert mixture_model.means.shape == (2, 2, 4)
    assert mixture_model.covars.shape == (2, 2, 4, 4)
    np.testing.assert_allclose(np.asarray(mixture_model.mix_weights).sum(axis=1), 1.0)


def test_mixture_emissions_match_hmmlearn(mixture_model, short_features):
    """Same cross-check as the single-Gaussian path: a checked dependency, not a trusted one."""
    from hmmlearn.hmm import GMMHMM

    X = short_features.to_numpy()
    ref = GMMHMM(n_components=2, n_mix=2, covariance_type="full")
    ref.startprob_, ref.transmat_ = mixture_model.startprob, mixture_model.transmat
    ref.means_, ref.covars_ = mixture_model.means, mixture_model.covars
    ref.weights_ = mixture_model.mix_weights
    np.testing.assert_allclose(
        mixture_model.emission_logprob(X),
        ref._compute_log_likelihood(mixture_model.scaler.transform(X)),
        rtol=1e-9,
        atol=1e-9,
    )


def test_mixture_obeys_the_same_state_ordering_rule(mixture_model, fast_cfg):
    """The permutation rule is unchanged in substance: ascending state mean of realised vol.

    For a mixture the state mean is the weighted mean of its components, so this also checks
    that the collapse is being applied before the sort.
    """
    vol_idx = feat_mod.vol_feature_index(fast_cfg.features)
    assert np.all(np.diff(mixture_model.state_means()[:, vol_idx]) > 0)
    assert np.all(np.diff(mixture_model.means_original_units()[:, vol_idx]) > 0)


def test_mixture_posteriors_are_valid(mixture_model, short_features):
    X = short_features.to_numpy()
    for post in (mixture_model.filtered(X), mixture_model.smoothed(X)):
        np.testing.assert_allclose(post.sum(axis=1), 1.0, atol=1e-9)
        assert (post >= -1e-12).all()


def test_mixture_filtered_inference_is_still_causal(mixture_model, short_features):
    """The whole no-look-ahead argument must survive the change of emission family."""
    X = short_features.to_numpy().copy()
    j = 900
    base = mixture_model.filtered(X)
    perturbed = X.copy()
    perturbed[j] = perturbed[j] + 20.0
    np.testing.assert_array_equal(base[:j], mixture_model.filtered(perturbed)[:j])


def test_mixture_parameter_count_matches_its_formula():
    """K=2, M=2, d=4, full: 2*2*4 means + 2*2*10 covars + 2*1 weights + 2 trans + 1 start."""
    assert n_parameters_mixture(2, 2, 4, "full") == 16 + 40 + 2 + 2 + 1
    # A mixture must always cost more than the single-Gaussian model it generalises.
    assert n_parameters_mixture(2, 2, 4, "full") > n_parameters(2, 4, "full")
    assert n_parameters_mixture(2, 1, 4, "full") == n_parameters(2, 4, "full")


def test_single_gaussian_model_is_not_flagged_as_a_mixture(short_features, fast_cfg):
    model = fit_hmm(
        short_features.to_numpy(),
        fast_cfg.model,
        feature_names=feat_mod.feature_names(fast_cfg.features),
        vol_index=feat_mod.vol_feature_index(fast_cfg.features),
    )
    assert not model.is_mixture
    assert model.n_mix == 1
    # The collapse helpers must be identity for a non-mixture.
    np.testing.assert_array_equal(model.state_means(), model.means)
    np.testing.assert_array_equal(model.state_covariances(), model.covars)


# -- the EM warning counter (D-33) --------------------------------------------------------


def test_em_warning_counter_captures_and_suppresses(caplog):
    """hmmlearn's non-monotone warning must be counted, and must not reach the console."""
    import logging

    from regimes.model import _count_em_warnings

    logger = logging.getLogger("hmmlearn.base")
    with _count_em_warnings() as counter:
        logger.warning("Model is not converging.  Current: -1.0 is not greater than -0.5. "
                       "Delta is -0.5")
        logger.warning("something else entirely")
    assert counter.count == 1
    assert counter.max_abs_delta == pytest.approx(0.5)


def test_em_warning_counts_are_recorded_on_the_fit(short_features, fast_cfg):
    model = fit_hmm(
        short_features.to_numpy(),
        fast_cfg.model,
        feature_names=feat_mod.feature_names(fast_cfg.features),
        vol_index=feat_mod.vol_feature_index(fast_cfg.features),
    )
    assert model.n_nonmonotone_em_steps >= 0
    assert model.max_nonmonotone_em_delta >= 0.0
    # Whatever was observed, the fit must still be reported as converged or not on its own
    # terms -- the counter is a diagnostic and must not change the fit.
    assert isinstance(model.converged, bool)
