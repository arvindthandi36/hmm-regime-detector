"""Expanding-window walk-forward validation. PREREGISTRATION.md section 5.

The contract: **fold f's model sees only rows strictly before fold f's out-of-sample block.**
Everything that is fitted -- the standardiser, the emission parameters, the transition matrix
-- is fitted inside :func:`regimes.model.fit_hmm` on the training slice alone, so there is no
route by which an out-of-sample row can influence its own inference.

Out-of-sample inference for each fold is produced by running the filter from the *start of
that fold's training window* through the end of its out-of-sample block. That is still
strictly causal at every index -- the forward recursion at index t has consumed rows 0..t and
nothing else -- and it means the state belief entering the out-of-sample block is properly
burned in rather than reset to the fitted initial distribution every 21 days.

Concatenating the out-of-sample blocks gives one continuous regime series. Every performance
number in the README comes from that series and from nothing else.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .features import feature_names, vol_feature_index
from .model import FittedHMM, fit_gmm_hmm, fit_hmm


@dataclass(frozen=True)
class FoldSpec:
    """Index boundaries of one refit. All half-open: [start, end)."""

    index: int
    train_start: int
    train_end: int
    oos_start: int
    oos_end: int

    @property
    def n_train(self) -> int:
        return self.train_end - self.train_start

    @property
    def n_oos(self) -> int:
        return self.oos_end - self.oos_start


def make_folds(n_obs: int, cfg: Config) -> list[FoldSpec]:
    """Enumerate refits: train on everything available, predict the next `refit_every` days.

    The final fold is truncated to the end of the sample rather than dropped, so no
    out-of-sample day is silently discarded.
    """
    wf = cfg.walkforward
    if n_obs <= wf.min_train:
        raise ValueError(f"need more than {wf.min_train} observations, got {n_obs}")

    folds: list[FoldSpec] = []
    train_end = wf.min_train
    i = 0
    while train_end < n_obs:
        if wf.scheme == "expanding":
            train_start = 0
        elif wf.scheme == "rolling":
            train_start = max(0, train_end - wf.rolling_window)
        else:
            raise ValueError(f"unknown walk-forward scheme {wf.scheme!r}")

        oos_end = min(train_end + wf.refit_every, n_obs)
        folds.append(
            FoldSpec(
                index=i,
                train_start=train_start,
                train_end=train_end,
                oos_start=train_end,
                oos_end=oos_end,
            )
        )
        train_end = oos_end
        i += 1
    return folds


@dataclass
class FoldResult:
    spec: FoldSpec
    model: FittedHMM
    dates: pd.DatetimeIndex  # out-of-sample dates only


@dataclass
class WalkForwardResult:
    """Concatenated out-of-sample inference plus the per-fold audit trail."""

    filtered_prob: pd.DataFrame  # (T_oos, K) causal -- drives the strategy
    smoothed_prob: pd.DataFrame  # (T_oos, K) look-ahead diagnostic only
    viterbi_state: pd.Series  # look-ahead diagnostic only
    fold_id: pd.Series  # which refit produced each row
    folds: list[FoldResult]
    config: Config

    @property
    def n_states(self) -> int:
        return self.filtered_prob.shape[1]

    @property
    def filtered_state(self) -> pd.Series:
        """MAP state under the causal filter."""
        return pd.Series(
            self.filtered_prob.to_numpy().argmax(axis=1).astype(int),
            index=self.filtered_prob.index,
            name="filtered_state",
        )

    @property
    def smoothed_state(self) -> pd.Series:
        return pd.Series(
            self.smoothed_prob.to_numpy().argmax(axis=1).astype(int),
            index=self.smoothed_prob.index,
            name="smoothed_state",
        )

    def index(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.filtered_prob.index)

    # -- audit ------------------------------------------------------------------------
    def fold_table(self) -> pd.DataFrame:
        """One row per refit: boundaries, fit quality, and the fitted regime geometry."""
        rows = []
        for fr in self.folds:
            m = fr.model
            row: dict[str, object] = {
                "fold": fr.spec.index,
                "train_start": fr.spec.train_start,
                "n_train": fr.spec.n_train,
                "oos_start_date": fr.dates[0].strftime("%Y-%m-%d"),
                "oos_end_date": fr.dates[-1].strftime("%Y-%m-%d"),
                "n_oos": fr.spec.n_oos,
                "loglik": m.train_loglik,
                "bic": m.bic,
                "converged": m.converged,
                "permutation": "".join(str(p) for p in m.permutation),
                "n_nonmonotone_em_steps": m.n_nonmonotone_em_steps,
                "max_nonmonotone_em_delta": m.max_nonmonotone_em_delta,
                "restart_ll_spread": (
                    max(m.restart_logliks) - min(m.restart_logliks) if m.restart_logliks else 0.0
                ),
            }
            for k in range(m.n_states):
                row[f"dur_{k}"] = m.expected_durations()[k]
                row[f"volmean_{k}"] = m.means_original_units()[k, 1]
                row[f"retvol_{k}"] = m.state_return_vol()[k]
            rows.append(row)
        return pd.DataFrame(rows).set_index("fold")

    def mean_transition_matrix(self) -> np.ndarray:
        """Average fitted transition matrix across refits, weighted equally per fold."""
        return np.mean([fr.model.transmat for fr in self.folds], axis=0)

    def mean_expected_durations(self) -> np.ndarray:
        return np.mean([fr.model.expected_durations() for fr in self.folds], axis=0)

    def to_json(self, path: Path) -> None:
        """Persist every fold's fitted parameters so the results can be audited offline."""
        payload = {
            "config": self.config.describe(),
            "n_folds": len(self.folds),
            "oos_start": str(self.index()[0].date()),
            "oos_end": str(self.index()[-1].date()),
            "n_oos": int(len(self.index())),
            "folds": [
                {
                    "fold": fr.spec.index,
                    "train_start": fr.spec.train_start,
                    "train_end": fr.spec.train_end,
                    "oos_start_date": fr.dates[0].strftime("%Y-%m-%d"),
                    "oos_end_date": fr.dates[-1].strftime("%Y-%m-%d"),
                    "startprob": fr.model.startprob.tolist(),
                    "transmat": fr.model.transmat.tolist(),
                    "means_standardised": fr.model.means.tolist(),
                    "means_original_units": fr.model.means_original_units().tolist(),
                    "covars_standardised": fr.model.covars.tolist(),
                    "scaler_mean": fr.model.scaler.mean.tolist(),
                    "scaler_scale": fr.model.scaler.scale.tolist(),
                    "expected_durations": fr.model.expected_durations().tolist(),
                    "state_return_vol": fr.model.state_return_vol().tolist(),
                    "stationary_distribution": fr.model.stationary_distribution().tolist(),
                    "train_loglik": fr.model.train_loglik,
                    "bic": fr.model.bic,
                    "n_params": fr.model.n_params,
                    "converged": fr.model.converged,
                    "permutation": list(fr.model.permutation),
                    "restart_logliks": list(fr.model.restart_logliks),
                }
                for fr in self.folds
            ],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n")


def run_walk_forward(
    feature_panel: pd.DataFrame,
    cfg: Config,
    *,
    n_jobs: int = 1,
    verbose: bool = False,
) -> WalkForwardResult:
    """Fit, infer and concatenate across every refit.

    ``n_jobs`` parallelises across folds. Folds are independent and each carries its own
    deterministic seed, so parallelism cannot change any number -- ``tests/test_reproducibility``
    asserts a serial and a parallel run agree exactly.
    """
    X = feature_panel.to_numpy(dtype=float)
    dates = pd.DatetimeIndex(feature_panel.index)
    names = feature_names(cfg.features)
    vol_idx = vol_feature_index(cfg.features)
    folds = make_folds(len(X), cfg)

    def _one(spec: FoldSpec) -> FoldResult:
        train = X[spec.train_start : spec.train_end]
        if cfg.model.emission == "mixture":
            model = fit_gmm_hmm(
                train, cfg.model, feature_names=names, vol_index=vol_idx,
                n_mix=cfg.model.n_mix,
            )
        elif cfg.model.emission == "gaussian":
            model = fit_hmm(train, cfg.model, feature_names=names, vol_index=vol_idx)
        else:
            raise ValueError(f"unknown emission family {cfg.model.emission!r}")
        return FoldResult(spec=spec, model=model, dates=dates[spec.oos_start : spec.oos_end])

    if n_jobs == 1:
        results = []
        for spec in folds:
            if verbose and spec.index % 25 == 0:
                print(f"  fold {spec.index:>3}/{len(folds)}  train={spec.n_train:>5}", flush=True)
            results.append(_one(spec))
    else:
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=n_jobs, verbose=5 if verbose else 0)(
            delayed(_one)(spec) for spec in folds
        )

    filt_blocks, smooth_blocks, vit_blocks, fold_ids, idx_blocks = [], [], [], [], []
    for fr in results:
        spec = fr.spec
        # Filter/smooth over the fold's training window plus its OOS block, then keep only
        # the OOS rows. Causal at every index: the forward recursion at t has seen 0..t.
        window = X[spec.train_start : spec.oos_end]
        keep = slice(spec.oos_start - spec.train_start, spec.oos_end - spec.train_start)

        filt_blocks.append(fr.model.filtered(window)[keep])
        smooth_blocks.append(fr.model.smoothed(window)[keep])
        vit_blocks.append(fr.model.viterbi(window)[keep])
        fold_ids.append(np.full(spec.n_oos, spec.index, dtype=int))
        idx_blocks.append(fr.dates)

    oos_index = pd.DatetimeIndex(np.concatenate([i.to_numpy() for i in idx_blocks]), name="date")
    k = cfg.model.n_states
    cols = [f"p_state_{i}" for i in range(k)]

    return WalkForwardResult(
        filtered_prob=pd.DataFrame(np.vstack(filt_blocks), index=oos_index, columns=cols),
        smoothed_prob=pd.DataFrame(np.vstack(smooth_blocks), index=oos_index, columns=cols),
        viterbi_state=pd.Series(
            np.concatenate(vit_blocks), index=oos_index, name="viterbi_state"
        ),
        fold_id=pd.Series(np.concatenate(fold_ids), index=oos_index, name="fold_id"),
        folds=results,
        config=cfg,
    )
