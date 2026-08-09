"""Gaussian HMM: fitting, state identification, and causal inference.

PREREGISTRATION.md section 4.

Three things here are load-bearing for the honesty of the study:

**1. The forward recursion is implemented here, not delegated.**
``hmmlearn``'s ``predict`` is Viterbi and ``predict_proba`` is the forward-backward
posterior. Both condition on the entire sequence, including observations after *t*. Neither
is usable for a strategy. The filtered recursion -- ``P(s_t | x_1..x_t)`` -- is written out
in log space in :meth:`FittedHMM.filtered` so it can be tested rather than trusted, and so a
reader can verify by inspection that no backward pass touches it.

**2. Emission likelihoods are computed from public parameters.**
Rather than calling ``hmmlearn``'s private ``_compute_log_likelihood``, the Gaussian density
is evaluated here from ``means_`` and ``covars_`` via a Cholesky factorisation.
``tests/test_model.py`` asserts agreement with hmmlearn to floating-point tolerance, which
turns a hidden dependency into a checked one.

**3. States are relabelled by a rule fixed before any result was seen.**
An HMM identifies states only up to permutation. Without :func:`_permutation`, state 0 in
one fold has nothing to do with state 0 in the next and the concatenated regime series is
noise. See PREREGISTRATION.md section 4.1.
"""

from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

from .config import ModelConfig

LOG_ZERO = -1e300  # stands in for log(0) without producing NaN in sums


class _NonMonotoneEMCounter(logging.Handler):
    """Counts hmmlearn's "Model is not converging" warnings instead of printing them.

    DECISIONS.md D-33. EM is monotone in exact arithmetic, so hmmlearn warns whenever a step
    lowers the log-likelihood by more than sqrt(eps). At the optimum, floating-point error in
    the E-step accumulation routinely produces decreases of order 1e-6 against log-likelihoods
    of order 1e4 -- a *relative* change around 1e-10. That is numerical noise, not a failure
    to converge, and the fold's own `converged` flag is unaffected.

    Silently swallowing the warning would be worse than printing it, so it is counted and the
    largest decrease is retained. Both are persisted per fold, which turns console noise into
    a number a reader can check.
    """

    _DELTA = re.compile(r"Delta is (-?[\d.eE+-]+)")

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.count = 0
        self.max_abs_delta = 0.0

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if "not converging" not in message:
            return
        self.count += 1
        found = self._DELTA.search(message)
        if found:
            self.max_abs_delta = max(self.max_abs_delta, abs(float(found.group(1))))


@contextmanager
def _count_em_warnings():
    """Route hmmlearn's convergence warnings to a counter for the duration of a fit."""
    logger = logging.getLogger("hmmlearn")
    handler = _NonMonotoneEMCounter()
    propagate = logger.propagate
    logger.addHandler(handler)
    logger.propagate = False  # keep them off the console; they are counted, not lost
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.propagate = propagate


@dataclass(frozen=True)
class Standardiser:
    """z-score scaler whose statistics come from one training fold and never move.

    Deliberately not ``sklearn.preprocessing.StandardScaler``: this is the single most
    common place look-ahead enters a walk-forward study, so it is written out in full where
    it can be read in ten seconds.
    """

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> Standardiser:
        X = np.asarray(X, dtype=float)
        mean = X.mean(axis=0)
        scale = X.std(axis=0, ddof=1)
        # A constant feature within a fold carries no information; scaling by 1 leaves it at
        # zero after centring rather than producing infinities.
        scale = np.where(scale <= 0.0, 1.0, scale)
        return cls(mean=mean, scale=scale)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean) / self.scale


def n_parameters(n_states: int, n_features: int, covariance_type: str) -> int:
    """Free parameter count, used for BIC.

    means + covariances + transition rows + initial distribution, each counted with its
    identifiability constraints applied (rows of a stochastic matrix sum to one).
    """
    k, d = n_states, n_features
    if covariance_type == "full":
        cov = k * d * (d + 1) // 2
    elif covariance_type == "diag":
        cov = k * d
    elif covariance_type == "spherical":
        cov = k
    elif covariance_type == "tied":
        cov = d * (d + 1) // 2
    else:
        raise ValueError(f"unknown covariance_type {covariance_type!r}")
    return k * d + cov + k * (k - 1) + (k - 1)


@dataclass(frozen=True)
class FittedHMM:
    """A fitted, state-aligned HMM plus everything needed to audit the fit.

    All parameters are in *standardised* feature space; :attr:`scaler` carries the mapping
    back to original units.
    """

    startprob: np.ndarray  # (K,)
    transmat: np.ndarray  # (K, K)
    means: np.ndarray  # (K, d), standardised space
    covars: np.ndarray  # (K, d, d), standardised space
    scaler: Standardiser
    feature_names: tuple[str, ...]
    train_loglik: float
    train_n: int
    n_params: int
    bic: float
    converged: bool
    permutation: tuple[int, ...]  # applied to hmmlearn's raw state labels
    restart_logliks: tuple[float, ...] = field(default=())
    # Set only for mixture emissions (D-32). When present, `means` is (K, M, d), `covars` is
    # (K, M, d, d) and this is (K, M). Everything downstream reads state-level quantities
    # through `state_means` / `state_covariances`, so the two cases stay interchangeable.
    mix_weights: np.ndarray | None = None
    # D-33: non-monotone EM steps observed while fitting this fold, and the largest such
    # decrease. Benign at these magnitudes; recorded so that is checkable rather than claimed.
    n_nonmonotone_em_steps: int = 0
    max_nonmonotone_em_delta: float = 0.0

    # -- geometry ---------------------------------------------------------------------
    @property
    def n_states(self) -> int:
        return int(self.transmat.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.means.shape[-1])

    @property
    def is_mixture(self) -> bool:
        return self.mix_weights is not None

    @property
    def n_mix(self) -> int:
        return 1 if self.mix_weights is None else int(np.asarray(self.mix_weights).shape[1])

    def state_means(self) -> np.ndarray:
        """State means in standardised space, collapsing any mixture. Shape (K, d)."""
        if not self.is_mixture:
            return self.means
        return np.einsum("km,kmd->kd", np.asarray(self.mix_weights), self.means)

    def state_covariances(self) -> np.ndarray:
        """State covariances in standardised space, collapsing any mixture. Shape (K, d, d).

        For a mixture this is the law of total covariance: the weighted within-component
        covariance plus the spread *between* component means. Dropping the second term would
        understate a fat-tailed state's variance, which is the whole reason the mixture is
        being fitted.
        """
        if not self.is_mixture:
            return self.covars
        w = np.asarray(self.mix_weights)
        out = np.empty((self.n_states, self.n_features, self.n_features))
        for k in range(self.n_states):
            mu = w[k] @ self.means[k]
            second = np.einsum("m,mij->ij", w[k], self.covars[k]) + np.einsum(
                "m,mi,mj->ij", w[k], self.means[k], self.means[k]
            )
            out[k] = second - np.outer(mu, mu)
        return out

    def means_original_units(self) -> np.ndarray:
        """State means mapped back through the training-fold scaler, for interpretation."""
        return self.state_means() * self.scaler.scale + self.scaler.mean

    def state_return_vol(self, trading_days: int = 252) -> np.ndarray:
        """Annualised conditional volatility of the return feature within each state.

        Feature 0 is ``log_return`` by construction (see ``features.PRIMARY_FEATURES``), so
        the (0,0) entry of each state covariance, rescaled, is that state's daily return
        variance.
        """
        cov = self.state_covariances()
        var_std = np.array([cov[k][0, 0] for k in range(self.n_states)])
        return np.sqrt(var_std) * self.scaler.scale[0] * np.sqrt(trading_days)

    def expected_durations(self) -> np.ndarray:
        """Expected dwell time in each state, in trading days.

        Time in a state is geometric with success probability 1 - A_kk, so the mean is
        1/(1 - A_kk). A model reporting durations of a few days is fitting noise rather than
        detecting regimes -- PREREGISTRATION.md section 10 registers that as falsifying.
        """
        diag = np.clip(np.diag(self.transmat), 0.0, 1.0 - 1e-12)
        return 1.0 / (1.0 - diag)

    def stationary_distribution(self) -> np.ndarray:
        """Long-run state frequencies: the left eigenvector of A for eigenvalue 1."""
        vals, vecs = np.linalg.eig(self.transmat.T)
        v = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
        v = np.abs(v)
        return v / v.sum()

    # -- inference --------------------------------------------------------------------
    def emission_logprob(self, X: np.ndarray) -> np.ndarray:
        """log p(x_t | s_t = k) for every t, k. Shape (T, K).

        Cholesky rather than an explicit inverse: it is numerically stable and gives the log
        determinant for free as twice the sum of the log diagonal.
        """
        Z = self.scaler.transform(X)
        out = np.empty((len(Z), self.n_states))
        for k in range(self.n_states):
            if not self.is_mixture:
                out[:, k] = _gaussian_logpdf(Z, self.means[k], self.covars[k], state=k)
                continue
            # Mixture: log b_k(x) = logsumexp_m [ log w_km + log N(x; mu_km, Sigma_km) ]
            weights = np.asarray(self.mix_weights)[k]
            comp = np.empty((len(Z), len(weights)))
            for m, w in enumerate(weights):
                comp[:, m] = _safe_log(np.array([w]))[0] + _gaussian_logpdf(
                    Z, self.means[k][m], self.covars[k][m], state=k
                )
            out[:, k] = logsumexp(comp, axis=1)
        return out

    def filtered(self, X: np.ndarray) -> np.ndarray:
        """P(s_t = k | x_1 .. x_t). Shape (T, K). **Causal.**

        Forward recursion only. The posterior at index t is a function of rows 0..t of `X`
        and of nothing after t. This is what the strategy trades on.

            log a_1(k) = log pi_k + log b_k(x_1)
            log a_t(k) = log b_k(x_t) + logsumexp_j [ log a_{t-1}(j) + log A_jk ]
        """
        return np.exp(self._log_alpha(X, normalise=True))

    def smoothed(self, X: np.ndarray) -> np.ndarray:
        """P(s_t = k | x_1 .. x_T). Shape (T, K). **Uses the whole sequence.**

        Forward-backward. Reported as a look-ahead diagnostic only: the gap between this and
        :meth:`filtered` measures how much of a naively-built version of this study would not
        have existed live. It drives no position anywhere in this repository.
        """
        log_b = self.emission_logprob(X)
        log_alpha = self._forward(log_b)
        log_beta = self._backward(log_b)
        log_gamma = log_alpha + log_beta
        return np.exp(log_gamma - logsumexp(log_gamma, axis=1, keepdims=True))

    def viterbi(self, X: np.ndarray) -> np.ndarray:
        """Most likely state *path* over the whole sequence. Shape (T,). **Uses the future.**

        This is what ``hmmlearn.predict`` returns. Diagnostic only, for the same reason as
        :meth:`smoothed`.
        """
        log_b = self.emission_logprob(X)
        T, K = log_b.shape
        log_A = _safe_log(self.transmat)
        delta = _safe_log(self.startprob) + log_b[0]
        psi = np.zeros((T, K), dtype=int)
        for t in range(1, T):
            scores = delta[:, None] + log_A  # (K_prev, K_next)
            psi[t] = np.argmax(scores, axis=0)
            delta = scores[psi[t], np.arange(K)] + log_b[t]
        path = np.empty(T, dtype=int)
        path[-1] = int(np.argmax(delta))
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

    def loglikelihood(self, X: np.ndarray) -> float:
        """Sequence log-likelihood log p(x_1..x_T), from the terminal forward variable."""
        return float(logsumexp(self._forward(self.emission_logprob(X))[-1]))

    # -- internals --------------------------------------------------------------------
    def _log_alpha(self, X: np.ndarray, *, normalise: bool) -> np.ndarray:
        log_alpha = self._forward(self.emission_logprob(X))
        if normalise:
            log_alpha = log_alpha - logsumexp(log_alpha, axis=1, keepdims=True)
        return log_alpha

    def _forward(self, log_b: np.ndarray) -> np.ndarray:
        T, K = log_b.shape
        log_A = _safe_log(self.transmat)
        log_alpha = np.empty((T, K))
        log_alpha[0] = _safe_log(self.startprob) + log_b[0]
        for t in range(1, T):
            log_alpha[t] = log_b[t] + logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0)
        return log_alpha

    def _backward(self, log_b: np.ndarray) -> np.ndarray:
        T, K = log_b.shape
        log_A = _safe_log(self.transmat)
        log_beta = np.zeros((T, K))
        for t in range(T - 2, -1, -1):
            log_beta[t] = logsumexp(log_A + (log_b[t + 1] + log_beta[t + 1])[None, :], axis=1)
        return log_beta


def _gaussian_logpdf(
    Z: np.ndarray, mean: np.ndarray, cov: np.ndarray, *, state: int = -1
) -> np.ndarray:
    """log N(z; mean, cov) for every row of Z.

    Cholesky rather than an explicit inverse: it is numerically stable and gives the log
    determinant for free as twice the sum of the log diagonal.
    """
    L = _safe_cholesky(cov, state=state)
    sol = _tri_solve(L, Z - mean)
    maha = np.einsum("ij,ij->i", sol, sol)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (Z.shape[1] * np.log(2.0 * np.pi) + logdet + maha)


def _safe_cholesky(cov: np.ndarray, *, state: int = -1) -> np.ndarray:
    """Cholesky factor of a fitted state covariance, robust to near-singularity.

    Two distinct problems are handled, and they are not the same thing:

    1. **Asymmetry.** A covariance is symmetric by definition; any asymmetry in an EM output
       is accumulated floating-point error. Symmetrising is free and exactly correct.
    2. **Near-singularity.** EM can drive a state's covariance to the edge of positive
       definiteness when a fold contains a near-degenerate cluster. ``np.linalg.cholesky``
       then raises, which would abort a walk-forward part way through -- a far worse outcome
       than a documented, minimal regularisation.

    The fallback lifts the diagonal by the smallest multiple of the covariance's own scale
    that restores factorisation, and **warns**, because a silent numerical repair is a
    modelling change nobody can audit. In a healthy fit it never triggers.
    """
    cov = 0.5 * (np.asarray(cov, dtype=float) + np.asarray(cov, dtype=float).T)
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        pass

    import warnings

    scale = float(np.trace(cov)) / len(cov)
    for exponent in range(-12, 1):
        jitter = scale * 10.0**exponent
        try:
            L = np.linalg.cholesky(cov + np.eye(len(cov)) * jitter)
        except np.linalg.LinAlgError:
            continue
        warnings.warn(
            f"state {state} covariance was not positive definite; regularised with jitter "
            f"{jitter:.3e} (relative {10.0**exponent:.0e}). The fit is degenerate -- check "
            "the fold before using its output.",
            RuntimeWarning,
            stacklevel=2,
        )
        return L
    raise np.linalg.LinAlgError(
        f"state {state} covariance could not be factorised even with heavy regularisation"
    )


def _tri_solve(L: np.ndarray, dev: np.ndarray) -> np.ndarray:
    """Solve L y = dev^T for each row of `dev`, returning shape (T, d)."""
    from scipy.linalg import solve_triangular

    return solve_triangular(L, dev.T, lower=True).T


def _safe_log(p: np.ndarray) -> np.ndarray:
    """log with zeros mapped to a large negative number instead of -inf.

    Keeps ``logsumexp`` free of ``-inf + inf`` NaNs when a transition probability is exactly
    zero, which EM can produce for an absorbing state.
    """
    out = np.full(np.shape(p), LOG_ZERO, dtype=float)
    positive = np.asarray(p) > 0
    out[positive] = np.log(np.asarray(p)[positive])
    return out


def _permutation(means_std: np.ndarray, vol_index: int) -> np.ndarray:
    """PREREGISTRATION.md section 4.1: ascending fitted state mean of `realised_vol`.

    Standardisation is a positive affine map applied identically to every state, so ordering
    in standardised space is identical to ordering in original units.

    Ties are broken by state index, so the rule is total and deterministic.
    """
    keys = means_std[:, vol_index]
    return np.lexsort((np.arange(len(keys)), keys))


def _apply_permutation(
    perm: np.ndarray,
    startprob: np.ndarray,
    transmat: np.ndarray,
    means: np.ndarray,
    covars: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Relabel every parameter consistently. The transition matrix needs both axes."""
    return (
        startprob[perm],
        transmat[np.ix_(perm, perm)],
        means[perm],
        covars[perm],
    )


def fit_hmm(
    X_train: np.ndarray,
    cfg: ModelConfig,
    *,
    feature_names: tuple[str, ...],
    vol_index: int,
) -> FittedHMM:
    """Fit on one training fold: standardise, multi-restart EM, relabel.

    ``n_init`` restarts are run from deterministically distinct seeds and the highest
    training log-likelihood is kept. EM only reaches a local optimum, so a single fit lands
    on an arbitrary point of the likelihood surface; the restart count is pre-registered so
    that it cannot be tuned after seeing results. Every restart's log-likelihood is retained
    on the returned object, which makes the spread of the optima visible instead of implied.
    """
    from hmmlearn.hmm import GaussianHMM

    X_train = np.asarray(X_train, dtype=float)
    if X_train.ndim != 2:
        raise ValueError("X_train must be 2-D (T, d)")

    scaler = Standardiser.fit(X_train)
    Z = scaler.transform(X_train)

    best = None
    best_ll = -np.inf
    logliks: list[float] = []

    em_warnings = _NonMonotoneEMCounter()
    for i in range(cfg.n_init):
        hmm = GaussianHMM(
            n_components=cfg.n_states,
            covariance_type=cfg.covariance_type,
            n_iter=cfg.n_iter,
            tol=cfg.tol,
            # Deterministic, distinct per restart: reproducible without being identical.
            random_state=cfg.seed + i,
            init_params="stmc",
            params="stmc",
        )
        try:
            with _count_em_warnings() as counter:
                hmm.fit(Z)
            em_warnings.count += counter.count
            em_warnings.max_abs_delta = max(em_warnings.max_abs_delta, counter.max_abs_delta)
            ll = float(hmm.score(Z))
        except (ValueError, np.linalg.LinAlgError):
            # A degenerate restart (singular covariance, empty state) is discarded rather
            # than repaired; repairing it would be an undeclared modelling choice.
            continue
        if not np.isfinite(ll):
            continue
        logliks.append(ll)
        if ll > best_ll:
            best_ll, best = ll, hmm

    if best is None:
        raise RuntimeError(
            f"all {cfg.n_init} EM restarts failed on a training fold of {len(X_train)} rows"
        )

    startprob = np.asarray(best.startprob_, dtype=float)
    transmat = np.asarray(best.transmat_, dtype=float)
    means = np.asarray(best.means_, dtype=float)
    covars = np.asarray(best.covars_, dtype=float)  # hmmlearn expands to (K, d, d)

    perm = _permutation(means, vol_index)
    startprob, transmat, means, covars = _apply_permutation(
        perm, startprob, transmat, means, covars
    )


    n_params = n_parameters(cfg.n_states, X_train.shape[1], cfg.covariance_type)
    bic = -2.0 * best_ll + n_params * np.log(len(X_train))

    return FittedHMM(
        startprob=startprob,
        transmat=transmat,
        means=means,
        covars=covars,
        scaler=scaler,
        feature_names=tuple(feature_names),
        train_loglik=best_ll,
        train_n=int(len(X_train)),
        n_params=n_params,
        bic=float(bic),
        converged=bool(best.monitor_.converged),
        permutation=tuple(int(p) for p in perm),
        restart_logliks=tuple(sorted(logliks, reverse=True)),
        n_nonmonotone_em_steps=em_warnings.count,
        max_nonmonotone_em_delta=em_warnings.max_abs_delta,
    )


def n_parameters_mixture(
    n_states: int, n_mix: int, n_features: int, covariance_type: str
) -> int:
    """Free parameter count for mixture emissions, used for BIC.

    Adds the per-state mixture weights (each row constrained to sum to one) and multiplies
    the emission parameters by the number of components.
    """
    k, m, d = n_states, n_mix, n_features
    if covariance_type == "full":
        per_component_cov = d * (d + 1) // 2
    elif covariance_type == "diag":
        per_component_cov = d
    else:
        raise ValueError(f"unsupported covariance_type for a mixture: {covariance_type!r}")
    return (
        k * m * d  # component means
        + k * m * per_component_cov  # component covariances
        + k * (m - 1)  # mixture weights
        + k * (k - 1)  # transitions
        + (k - 1)  # initial distribution
    )


def fit_gmm_hmm(
    X_train: np.ndarray,
    cfg: ModelConfig,
    *,
    feature_names: tuple[str, ...],
    vol_index: int,
    n_mix: int = 2,
) -> FittedHMM:
    """Fit an HMM with **Gaussian-mixture emissions**. DECISIONS.md D-32.

    The robustness variant for the fat-tail objection. A single Gaussian per state cannot
    represent a leptokurtic conditional distribution, so it expresses outliers as *state
    transitions* instead -- which inflates the apparent evidence for regime structure. A
    two-component mixture per state can absorb the tail within a state, so if the regime
    result survives it, the result is not an artefact of that misspecification.

    Returns the same :class:`FittedHMM` as :func:`fit_hmm`, with :attr:`FittedHMM.mix_weights`
    populated. Every downstream consumer -- the filter, the permutation rule, the strategy --
    reads state-level quantities and does not need to know which emission model produced them.
    """
    from hmmlearn.hmm import GMMHMM

    X_train = np.asarray(X_train, dtype=float)
    scaler = Standardiser.fit(X_train)
    Z = scaler.transform(X_train)

    best, best_ll, logliks = None, -np.inf, []
    em_warnings = _NonMonotoneEMCounter()
    for i in range(cfg.n_init):
        hmm = GMMHMM(
            n_components=cfg.n_states,
            n_mix=n_mix,
            covariance_type=cfg.covariance_type,
            n_iter=cfg.n_iter,
            tol=cfg.tol,
            random_state=cfg.seed + i,
            init_params="stmcw",
            params="stmcw",
        )
        try:
            with _count_em_warnings() as counter:
                hmm.fit(Z)
            em_warnings.count += counter.count
            em_warnings.max_abs_delta = max(em_warnings.max_abs_delta, counter.max_abs_delta)
            ll = float(hmm.score(Z))
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not np.isfinite(ll):
            continue
        logliks.append(ll)
        if ll > best_ll:
            best_ll, best = ll, hmm

    if best is None:
        raise RuntimeError(f"all {cfg.n_init} mixture EM restarts failed on a training fold")

    startprob = np.asarray(best.startprob_, dtype=float)
    transmat = np.asarray(best.transmat_, dtype=float)
    means = np.asarray(best.means_, dtype=float)  # (K, M, d)
    covars = np.asarray(best.covars_, dtype=float)  # (K, M, d, d)
    weights = np.asarray(best.weights_, dtype=float)  # (K, M)

    # The ordering rule is unchanged in substance -- ascending state mean of realised vol --
    # but the state mean is now the mixture-weighted mean of its components.
    collapsed = np.einsum("km,kmd->kd", weights, means)
    perm = _permutation(collapsed, vol_index)
    startprob = startprob[perm]
    transmat = transmat[np.ix_(perm, perm)]
    means, covars, weights = means[perm], covars[perm], weights[perm]

    n_params = n_parameters_mixture(
        cfg.n_states, n_mix, X_train.shape[1], cfg.covariance_type
    )
    return FittedHMM(
        startprob=startprob,
        transmat=transmat,
        means=means,
        covars=covars,
        scaler=scaler,
        feature_names=tuple(feature_names),
        train_loglik=best_ll,
        train_n=int(len(X_train)),
        n_params=n_params,
        bic=float(-2.0 * best_ll + n_params * np.log(len(X_train))),
        converged=bool(best.monitor_.converged),
        permutation=tuple(int(p) for p in perm),
        restart_logliks=tuple(sorted(logliks, reverse=True)),
        mix_weights=weights,
        n_nonmonotone_em_steps=em_warnings.count,
        max_nonmonotone_em_delta=em_warnings.max_abs_delta,
    )
