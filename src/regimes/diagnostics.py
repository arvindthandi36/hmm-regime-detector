"""Does the Gaussian emission assumption hold? DECISIONS.md D-32.

LIMITATIONS.md always noted that a Gaussian HMM misspecifies fat-tailed returns. A caveat
that is never measured is just a disclaimer, so this module measures it.

**The test.** If the emissions are correctly specified, then for an observation assigned to
state *k*, the whitened residual

    z = L_k^{-1} (x - mu_k),   where  Sigma_k = L_k L_k'

has independent standard normal components. Excess kurtosis should be 0. Whatever it actually
is, is the size of the misspecification.

**On the normality test.** With ~7,000 observations a formal normality test rejects on
deviations far too small to matter -- a Jarque-Bera p-value here is a statement about sample
size, not about severity. The **excess kurtosis is the effect size and is the number to read**;
the test statistic is reported alongside it as context and is deliberately not the headline.

Residuals are computed **out of sample**, each fold's rows whitened by that fold's own fitted
parameters, so this measures misspecification on data the model had not seen.

Two things this diagnostic is *not*, both of which would be easy to misread:

* **The residual mean is not expected to be zero.** Observations are grouped by the state the
  *filter* assigned, and the filter is deliberately sticky -- it carries a prior belief from
  the transition matrix, so it will hold an observation in a state whose mean is some distance
  away. A systematic location offset is therefore a property of filtered assignment, not
  evidence of a broken fit. It does not contaminate the headline number: excess kurtosis is
  computed about the sample mean and is invariant to location.
* **It is not comparable across emission families.** Whitening uses each state's first two
  moments, so for a *mixture* model it collapses a deliberately non-Gaussian conditional
  density to a single Gaussian. A well-fitting mixture will therefore leave a leptokurtic
  residual by construction, and its residual kurtosis must not be read as "fits worse than the
  single Gaussian". For the mixture the meaningful robustness output is the effect on the
  primary endpoint, not this statistic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .walkforward import WalkForwardResult


def whitened_residuals(wf: WalkForwardResult, feature_panel: pd.DataFrame) -> pd.DataFrame:
    """Out-of-sample whitened residuals, one row per out-of-sample day.

    Each row is whitened using the parameters of the fold that produced it and the state the
    *causal filter* assigned it — not the smoothed or Viterbi label, so the diagnostic
    describes the model as it was actually used.
    """
    X = feature_panel.to_numpy(dtype=float)
    names = list(feature_panel.columns)
    filtered = wf.filtered_prob.to_numpy()

    rows: list[np.ndarray] = []
    states: list[int] = []
    dates: list[pd.Timestamp] = []
    offset = 0

    for fold in wf.folds:
        spec = fold.spec
        model = fold.model
        block = X[spec.oos_start : spec.oos_end]
        n = len(block)
        assigned = filtered[offset : offset + n].argmax(axis=1)
        offset += n

        Z = model.scaler.transform(block)
        for k in range(model.n_states):
            mask = assigned == k
            if not mask.any():
                continue
            cov = model.covars[k]
            if cov.ndim == 3:  # mixture: whiten by the state's collapsed covariance
                cov = _mixture_covariance(model.mix_weights[k], model.means[k], cov)
            mean = model.means[k]
            if mean.ndim == 2:
                mean = np.asarray(model.mix_weights[k]) @ mean
            L = np.linalg.cholesky(0.5 * (cov + cov.T))
            rows.append(np.linalg.solve(L, (Z[mask] - mean).T).T)
            states.extend([k] * int(mask.sum()))
            dates.extend(fold.dates[mask])

    out = pd.DataFrame(np.vstack(rows), columns=names, index=pd.DatetimeIndex(dates))
    out["state"] = states
    return out.sort_index()


def _mixture_covariance(
    weights: np.ndarray, means: np.ndarray, covars: np.ndarray
) -> np.ndarray:
    """Covariance of a Gaussian mixture: within-component plus between-component spread.

    Sigma = sum_m w_m (Sigma_m + mu_m mu_m') - mu mu',  with mu = sum_m w_m mu_m.
    """
    w = np.asarray(weights, dtype=float)
    mu = w @ means
    second = np.einsum("m,mij->ij", w, covars) + np.einsum("m,mi,mj->ij", w, means, means)
    return second - np.outer(mu, mu)


def normality_report(residuals: pd.DataFrame) -> dict:
    """Excess kurtosis, skewness and Jarque-Bera per state and per feature.

    Excess kurtosis is Fisher's definition, so 0 is Gaussian. Read that column; the
    Jarque-Bera figures are context, for the reason in the module docstring.
    """
    features = [c for c in residuals.columns if c != "state"]
    report: dict[str, object] = {
        "n_observations": int(len(residuals)),
        "note": (
            "Excess kurtosis is the effect size and is the number to read. With this many "
            "observations a Jarque-Bera test rejects normality on deviations far too small "
            "to matter, so its p-value describes the sample size, not the severity."
        ),
        "by_state": {},
        "pooled": {},
    }

    def _stats(column: np.ndarray) -> dict:
        jb_stat, jb_p = stats.jarque_bera(column)
        return {
            "n": int(len(column)),
            "mean": float(column.mean()),
            "sd": float(column.std(ddof=1)),
            "skewness": float(stats.skew(column)),
            "excess_kurtosis": float(stats.kurtosis(column, fisher=True)),
            "jarque_bera_stat": float(jb_stat),
            "jarque_bera_p": float(jb_p),
        }

    for state, group in residuals.groupby("state"):
        report["by_state"][int(state)] = {f: _stats(group[f].to_numpy()) for f in features}
    for f in features:
        report["pooled"][f] = _stats(residuals[f].to_numpy())

    kurts = [report["pooled"][f]["excess_kurtosis"] for f in features]
    report["max_pooled_excess_kurtosis"] = float(np.max(kurts))
    report["return_feature_excess_kurtosis"] = float(
        report["pooled"][features[0]]["excess_kurtosis"]
    )
    # A whitened residual from a correctly specified Gaussian has excess kurtosis 0. Anything
    # beyond ~1 is a visible fat tail; the threshold is a reporting convenience, not a test.
    report["gaussian_assumption_visibly_violated"] = bool(np.max(kurts) > 1.0)
    return report


def raw_return_kurtosis(feature_panel: pd.DataFrame, index: pd.Index) -> dict:
    """Excess kurtosis of the raw daily return over the same window, for comparison.

    The interesting quantity is not that returns are fat-tailed — they always are — but how
    much of that the two-state mixture actually absorbs. This is the "before" number.
    """
    r = feature_panel["log_return"].reindex(index).dropna().to_numpy()
    jb_stat, jb_p = stats.jarque_bera(r)
    return {
        "n": int(len(r)),
        "excess_kurtosis": float(stats.kurtosis(r, fisher=True)),
        "skewness": float(stats.skew(r)),
        "jarque_bera_stat": float(jb_stat),
        "jarque_bera_p": float(jb_p),
    }
