"""End-to-end run: data -> features -> walk-forward -> arms -> inference -> outputs.

Everything the README reports is produced here, from the concatenated out-of-sample series
only. The single entry point is :func:`run_study`; :func:`run_sensitivities` re-runs it under
each pre-registered variation from PREREGISTRATION.md section 9.

The `summary.json` written by :func:`write_outputs` is the canonical record. The README quotes
it and ``tests/test_reproducibility.py`` re-derives it, so a claim in the prose that is not in
the JSON is a claim with nothing behind it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as data_mod
from . import diagnostics as diag_mod
from . import features as feat_mod
from . import null_models as null_mod
from . import report as report_mod
from . import stats as stats_mod
from . import strategy as strat_mod
from .config import PRIMARY, REUSES_PRIMARY_FIT, SENSITIVITIES, Config
from .walkforward import WalkForwardResult, run_walk_forward

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results"

# D-18: the pre-registration did not specify what an arm earns while flat. Resolved as a zero
# risk-free rate for the headline, with this constant-cash rate reported as a sensitivity.
CASH_RATE_SENSITIVITY = 0.02

# D-31: draws for the persistence-matched null arm. Fixed at 1000 before the arm was first
# run, and deliberately left there -- raising it after seeing the p-value would be tuning.
NULL_ARM_DRAWS = 1000


@dataclass
class StudyResult:
    cfg: Config
    panel: pd.DataFrame
    feature_panel: pd.DataFrame
    wf: WalkForwardResult
    arms: dict[str, strat_mod.ArmResult]
    reference: strat_mod.ArmResult
    lookahead: dict[str, strat_mod.ArmResult]
    primary: stats_mod.BootstrapResult
    secondary: dict[str, stats_mod.BootstrapResult]
    arm_sharpe: dict[str, stats_mod.BootstrapResult]
    null_arm: null_mod.NullArmResult

    @property
    def trade_index(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.arms["A_hmm"].net_return.index)


def _hard_state_prob(states: np.ndarray, n_states: int, index: pd.Index) -> pd.DataFrame:
    """One-hot a hard state path so a Viterbi label can drive the same signal function."""
    onehot = np.zeros((len(states), n_states))
    onehot[np.arange(len(states)), states] = 1.0
    return pd.DataFrame(onehot, index=index, columns=[f"p_state_{i}" for i in range(n_states)])


def run_study(cfg: Config = PRIMARY, *, n_jobs: int = 1, verbose: bool = False) -> StudyResult:
    """Run one complete specification. Reads the cache; never touches the network."""
    panel = data_mod.load_panel(cfg)
    feature_panel = feat_mod.build_features(panel, cfg.features)

    if verbose:
        print(f"[{cfg.name}] features {feature_panel.shape}, walk-forward starting", flush=True)
    wf = run_walk_forward(feature_panel, cfg, n_jobs=n_jobs, verbose=verbose)

    arms = strat_mod.run_arms(panel, feature_panel, wf.filtered_prob, cfg)
    trade_index = pd.DatetimeIndex(arms["A_hmm"].net_return.index)
    reference = strat_mod.buy_and_hold(panel, trade_index)

    # PREREGISTRATION.md section 4.2: the same strategy under three inference regimes. Only
    # `filtered` is causal; the other two exist to price the look-ahead.
    adj = panel["adj_close"]
    simple = (adj / adj.shift(1) - 1.0)
    scalar = strat_mod.vol_target_scalar(feature_panel["realised_vol"], cfg)
    lookahead = {"filtered": arms["A_hmm"]}
    for key, prob in (
        ("smoothed", wf.smoothed_prob),
        (
            "viterbi",
            _hard_state_prob(wf.viterbi_state.to_numpy(), wf.n_states, wf.viterbi_state.index),
        ),
    ):
        sig = strat_mod.signal_hmm(prob, cfg).reindex(feature_panel.index)
        lookahead[key] = strat_mod.build_arm(
            f"A_{key}", f"HMM regime switch, {key} inference", sig, scalar, simple, cfg,
            trade_index=trade_index,
        )

    b = cfg.bootstrap
    a_net = arms["A_hmm"].net_return.to_numpy()
    b_net = arms["B_vol_filter"].net_return.to_numpy()
    c_net = arms["C_always"].net_return.to_numpy()

    primary = stats_mod.paired_bootstrap_sharpe_difference(
        a_net, b_net, n_boot=b.n_boot, block_length=b.block_length, seed=b.seed,
        alpha=b.alpha, label="Sharpe(A_hmm) - Sharpe(B_vol_filter)",
    )
    secondary = {
        "A_vs_C": stats_mod.paired_bootstrap_sharpe_difference(
            a_net, c_net, n_boot=b.n_boot, block_length=b.block_length, seed=b.seed,
            alpha=b.alpha, label="Sharpe(A_hmm) - Sharpe(C_always)",
        ),
        "B_vs_C": stats_mod.paired_bootstrap_sharpe_difference(
            b_net, c_net, n_boot=b.n_boot, block_length=b.block_length, seed=b.seed,
            alpha=b.alpha, label="Sharpe(B_vol_filter) - Sharpe(C_always)",
        ),
        "smoothed_vs_filtered": stats_mod.paired_bootstrap_sharpe_difference(
            lookahead["smoothed"].net_return.to_numpy(), a_net,
            n_boot=b.n_boot, block_length=b.block_length, seed=b.seed, alpha=b.alpha,
            label="Sharpe(A_smoothed) - Sharpe(A_filtered)  [look-ahead premium]",
        ),
    }
    arm_sharpe = {
        name: stats_mod.bootstrap_sharpe(
            arm.net_return.to_numpy(), n_boot=b.n_boot, block_length=b.block_length,
            seed=b.seed, alpha=b.alpha, label=f"Sharpe({name})",
        )
        for name, arm in arms.items()
    }

    # Arm D. Calibrated to the model's *own* fitted persistence, so the only difference from
    # Arm A is that the state path never saw the price series (D-31).
    null_arm = null_mod.run_persistence_matched_null(
        feature_index=feature_panel.index,
        trade_index=trade_index,
        scalar=scalar,
        simple_returns=simple,
        transmat=wf.mean_transition_matrix(),
        cfg=cfg,
        observed_sharpe=strat_mod.sharpe_ratio(a_net),
        observed_time_invested=float((arms["A_hmm"].position > 0).mean()),
        n_draws=NULL_ARM_DRAWS,
    )

    return StudyResult(
        cfg=cfg, panel=panel, feature_panel=feature_panel, wf=wf, arms=arms,
        reference=reference, lookahead=lookahead, primary=primary,
        secondary=secondary, arm_sharpe=arm_sharpe, null_arm=null_arm,
    )


def cash_adjusted_sharpe(arm: strat_mod.ArmResult, simple_returns: pd.Series, rate: float) -> float:
    """Sharpe when the unfunded part of the book earns `rate` and leverage pays it.

    Cash weight is ``1 - position``, so this charges financing when the volatility target
    pushes the position above 1 and credits interest when it is below. Symmetric by
    construction, which a simple "add interest on flat days" adjustment is not.
    """
    daily = (1.0 + rate) ** (1.0 / strat_mod.TRADING_DAYS) - 1.0
    pos = arm.position
    r = simple_returns.reindex(pos.index)
    net = pos * r + (1.0 - pos) * daily - arm.cost
    return strat_mod.sharpe_ratio(net.to_numpy())


def _effective_sample(
    filtered_state: pd.Series, mean_durations: np.ndarray, n_days: int
) -> dict:
    """How many regime events the out-of-sample period actually contains.

    The number of daily observations flatters a regime study badly. Inference about
    regime-conditional performance rests on the number of times the series *changed state*,
    and those events are what the confidence interval is really built from. Reported so the
    reader does not have to derive it, and so the width of the primary interval has a visible
    explanation.

    Two counts are given because they answer different questions: the realised switch count of
    the causal filtered label, and the count implied by the fitted transition matrix. They
    differ because the MAP label makes brief excursions the fitted persistence does not
    anticipate.
    """
    s = filtered_state.to_numpy()
    switches = int((s[1:] != s[:-1]).sum())
    implied = float(n_days / float(np.mean(mean_durations)))
    return {
        "n_oos_days": int(n_days),
        "n_regime_switches_realised": switches,
        "n_complete_cycles_realised": switches / 2.0,
        "days_per_switch_realised": float(n_days / switches) if switches else float("nan"),
        "n_switches_implied_by_transition_matrix": implied,
        "mean_expected_duration_days": float(np.mean(mean_durations)),
        "ratio_days_to_switches": float(n_days / switches) if switches else float("nan"),
    }


def _emission_diagnostics(res: StudyResult) -> dict:
    """Measure the Gaussian-emissions assumption instead of only disclaiming it (D-32).

    Compares the fat-tailedness of the raw return against that of the *whitened residual*: the
    difference is how much of the tail the state structure actually absorbed. If the residual
    is still strongly leptokurtic, the model is expressing outliers as state transitions,
    which inflates the apparent evidence for regime structure.
    """
    residuals = diag_mod.whitened_residuals(res.wf, res.feature_panel)
    report = diag_mod.normality_report(residuals)
    raw = diag_mod.raw_return_kurtosis(res.feature_panel, res.trade_index)
    absorbed = raw["excess_kurtosis"] - report["return_feature_excess_kurtosis"]
    return {
        "raw_return": raw,
        "whitened_residual": report,
        "excess_kurtosis_absorbed_by_state_structure": float(absorbed),
        "fraction_of_raw_excess_kurtosis_absorbed": (
            float(absorbed / raw["excess_kurtosis"]) if raw["excess_kurtosis"] else float("nan")
        ),
    }


def _summarise(res: StudyResult) -> dict:
    """Everything the README is allowed to claim, computed once and written to disk."""
    cfg = res.cfg
    wf = res.wf
    idx = res.trade_index
    n_states = wf.n_states

    mean_T = wf.mean_transition_matrix()
    mean_dur = wf.mean_expected_durations()
    fold_table = wf.fold_table()
    last_model = wf.folds[-1].model
    means_orig = np.mean([f.model.means_original_units() for f in wf.folds], axis=0)

    # PREREGISTRATION.md section 3: is the autocorrelation feature inert? Compare the
    # across-state spread in its fitted mean against its own sampling error.
    ac_idx = list(feat_mod.feature_names(cfg.features)).index("autocorr_1")
    ac_spread = float(np.ptp(means_orig[:, ac_idx]))
    ac_band = 1.96 * feat_mod.autocorr_standard_error(cfg.features.autocorr_window)

    simple = (res.panel["adj_close"] / res.panel["adj_close"].shift(1) - 1.0)
    a_net = res.arms["A_hmm"].net_return.to_numpy()
    b_net = res.arms["B_vol_filter"].net_return.to_numpy()

    filt_state = wf.filtered_state.reindex(idx)
    smooth_state = wf.smoothed_state.reindex(idx)

    return {
        "config": cfg.describe(),
        "data_manifest": data_mod.read_manifest(cfg),
        "data_quality": data_mod.quality_report(res.panel),
        "feature_panel": {
            "n_rows": int(len(res.feature_panel)),
            "columns": list(res.feature_panel.columns),
            "first_date": str(res.feature_panel.index[0].date()),
            "last_date": str(res.feature_panel.index[-1].date()),
        },
        "walk_forward": {
            "n_folds": len(wf.folds),
            "scheme": cfg.walkforward.scheme,
            "min_train": cfg.walkforward.min_train,
            "refit_every": cfg.walkforward.refit_every,
            "all_folds_converged": bool(fold_table["converged"].all()),
            "n_folds_not_converged": int((~fold_table["converged"]).sum()),
            # D-33: non-monotone EM steps are floating-point noise at these magnitudes, not
            # convergence failures. Counted rather than printed, so the claim is checkable.
            "n_folds_with_nonmonotone_em_step": int(
                (fold_table["n_nonmonotone_em_steps"] > 0).sum()
            ),
            "total_nonmonotone_em_steps": int(fold_table["n_nonmonotone_em_steps"].sum()),
            "max_nonmonotone_em_delta": float(fold_table["max_nonmonotone_em_delta"].max()),
            "mean_restart_loglik_spread": float(fold_table["restart_ll_spread"].mean()),
            "max_restart_loglik_spread": float(fold_table["restart_ll_spread"].max()),
            "mean_bic": float(fold_table["bic"].mean()),
            "n_distinct_permutations": int(fold_table["permutation"].nunique()),
            "permutation_counts": fold_table["permutation"].value_counts().to_dict(),
        },
        "oos": {
            "start": str(idx[0].date()),
            "end": str(idx[-1].date()),
            "n_days": int(len(idx)),
            "years": float(len(idx) / strat_mod.TRADING_DAYS),
        },
        # The denominator a hostile reader will compute for themselves. For a regime study the
        # effective sample is the number of regime *changes*, not the number of days: everything
        # the model asserts about transition dynamics rests on this count, and it is two orders
        # of magnitude smaller than the day count.
        "effective_sample": _effective_sample(filt_state, mean_dur, len(idx)),
        "regime_geometry": {
            "mean_transition_matrix": mean_T.tolist(),
            "mean_expected_durations_days": mean_dur.tolist(),
            "min_fold_expected_duration_days": float(
                min(fold_table[f"dur_{k}"].min() for k in range(n_states))
            ),
            "final_fold_transition_matrix": last_model.transmat.tolist(),
            "final_fold_expected_durations_days": last_model.expected_durations().tolist(),
            "mean_state_means_original_units": means_orig.tolist(),
            "feature_names": list(feat_mod.feature_names(cfg.features)),
            "mean_state_return_vol_annualised": np.mean(
                [f.model.state_return_vol() for f in wf.folds], axis=0
            ).tolist(),
            "time_in_each_filtered_state": {
                int(k): float((filt_state == k).mean()) for k in range(n_states)
            },
            "autocorr_feature_state_spread": ac_spread,
            "autocorr_feature_noise_band_95": float(ac_band),
            "autocorr_feature_separates_states": bool(ac_spread > ac_band),
        },
        "arms": {n: a.metrics() for n, a in res.arms.items()},
        "reference_spy_buy_hold": res.reference.metrics(),
        "arm_sharpe_ci": {
            n: {"point": r.point, "ci_low": r.ci_low, "ci_high": r.ci_high, "p_value": r.p_value}
            for n, r in res.arm_sharpe.items()
        },
        "primary_endpoint": {
            "label": res.primary.label,
            "delta_sharpe": res.primary.point,
            "ci_low": res.primary.ci_low,
            "ci_high": res.primary.ci_high,
            "ci_width": res.primary.ci_width,
            "p_value": res.primary.p_value,
            "std_error": res.primary.std_error,
            "excludes_zero": res.primary.excludes_zero,
            "verdict": res.primary.verdict(),
            "n_boot": res.primary.n_boot,
            "block_length": res.primary.block_length,
            "analytic_iid_se_for_comparison": stats_mod.analytic_sharpe_se(
                res.arm_sharpe["A_hmm"].point, len(idx) / strat_mod.TRADING_DAYS
            ),
            "underpowered_for_delta_0.2": bool(
                res.primary.ci_low <= -0.2 and res.primary.ci_high >= 0.2
            ),
        },
        "secondary_endpoints": {
            k: {
                "label": r.label, "point": r.point, "ci_low": r.ci_low,
                "ci_high": r.ci_high, "p_value": r.p_value, "excludes_zero": r.excludes_zero,
            }
            for k, r in res.secondary.items()
        },
        "arm_similarity": {
            "net_return_correlation_A_B": stats_mod.return_correlation(a_net, b_net),
            "signal_agreement_A_B": strat_mod.signal_agreement(
                wf.filtered_prob, res.feature_panel["realised_vol"], cfg
            ),
            "position_correlation_A_B": float(
                res.arms["A_hmm"].position.corr(res.arms["B_vol_filter"].position)
            ),
        },
        "lookahead_diagnostic": {
            "sharpe": {k: strat_mod.sharpe_ratio(a.net_return.to_numpy())
                       for k, a in res.lookahead.items()},
            "metrics": {k: a.metrics() for k, a in res.lookahead.items()},
            "filtered_vs_smoothed_label_disagreement": float(
                (filt_state != smooth_state).mean()
            ),
            "smoothed_minus_filtered_sharpe": res.secondary["smoothed_vs_filtered"].point,
            "smoothed_premium_ci": [
                res.secondary["smoothed_vs_filtered"].ci_low,
                res.secondary["smoothed_vs_filtered"].ci_high,
            ],
        },
        "emission_diagnostics_D32": _emission_diagnostics(res),
        "null_arm_D": {
            **res.null_arm.summary(),
            "percentile_of_each_arm": {
                name: res.null_arm.percentile_of(arm.metrics()["sharpe"])
                for name, arm in res.arms.items()
            },
            "p_value_for_each_arm": {
                name: res.null_arm.p_value_for(arm.metrics()["sharpe"])
                for name, arm in res.arms.items()
            },
        },
        "cash_sensitivity_D18": {
            "rate": CASH_RATE_SENSITIVITY,
            "sharpe_with_cash": {
                n: cash_adjusted_sharpe(a, simple, CASH_RATE_SENSITIVITY)
                for n, a in res.arms.items()
            },
            "delta_A_minus_B_with_cash": (
                cash_adjusted_sharpe(res.arms["A_hmm"], simple, CASH_RATE_SENSITIVITY)
                - cash_adjusted_sharpe(res.arms["B_vol_filter"], simple, CASH_RATE_SENSITIVITY)
            ),
        },
    }


def write_outputs(res: StudyResult, root: Path = RESULTS) -> dict:
    """Write figures, tables, the fold audit trail and summary.json."""
    out = root / res.cfg.name
    (out / "tables").mkdir(parents=True, exist_ok=True)
    figures = root / "figures" if res.cfg.name == "primary" else out / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    summary = _summarise(res)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    res.wf.to_json(out / "walkforward_folds.json")

    fold_table = res.wf.fold_table()
    fold_table.to_csv(out / "tables" / "folds.csv")

    arms_tbl = report_mod.arms_table(res.arms, res.reference)
    arms_tbl.to_csv(out / "tables" / "arms.csv")
    (out / "tables" / "arms.md").write_text(report_mod.to_markdown(arms_tbl) + "\n")

    trans_tbl = report_mod.transition_table(
        res.wf.mean_transition_matrix(), res.wf.mean_expected_durations()
    )
    (out / "tables" / "transition_matrix.md").write_text(
        report_mod.to_markdown(trans_tbl) + "\n"
    )

    pd.DataFrame(
        {n: a.net_return for n, a in res.arms.items()}
        | {"position_A": res.arms["A_hmm"].position,
           "position_B": res.arms["B_vol_filter"].position,
           "filtered_state": res.wf.filtered_state.reindex(res.trade_index)}
    ).to_csv(out / "arm_returns.csv")

    report_mod.plot_regime_overlay(
        res.panel["adj_close"], res.wf.filtered_prob, figures / "regime_overlay.png"
    )
    report_mod.plot_equity_curves(
        res.arms, figures / "equity_curves.png", reference=res.reference
    )
    report_mod.plot_lookahead_diagnostic(
        {k: a.equity for k, a in res.lookahead.items()}, figures / "lookahead_diagnostic.png"
    )
    report_mod.plot_bootstrap(res.primary, figures / "bootstrap_primary.png")
    report_mod.plot_null_arm(
        res.null_arm,
        {n: a.metrics()["sharpe"] for n, a in res.arms.items()},
        figures / "null_arm_distribution.png",
    )
    report_mod.plot_regime_stability(fold_table, res.wf.n_states, figures / "regime_stability.png")
    return summary


def run_sensitivities(
    primary_res: StudyResult, *, n_jobs: int = 1, verbose: bool = False
) -> pd.DataFrame:
    """PREREGISTRATION.md section 9. None of these can change the headline."""
    rows = []
    b = primary_res.cfg.bootstrap

    for name, cfg in SENSITIVITIES.items():
        if verbose:
            print(f"[sensitivity] {name}", flush=True)
        if name in REUSES_PRIMARY_FIT:
            # Only costs or the execution lag change, so the fitted regimes are identical;
            # refitting would burn 20 minutes to reproduce the same models.
            arms = strat_mod.run_arms(
                primary_res.panel, primary_res.feature_panel, primary_res.wf.filtered_prob, cfg
            )
            n_folds = len(primary_res.wf.folds)
            durations = primary_res.wf.mean_expected_durations()
        else:
            res = run_study(cfg, n_jobs=n_jobs, verbose=False)
            arms = res.arms
            n_folds = len(res.wf.folds)
            durations = res.wf.mean_expected_durations()

        a_net = arms["A_hmm"].net_return.to_numpy()
        b_net = arms["B_vol_filter"].net_return.to_numpy()
        boot = stats_mod.paired_bootstrap_sharpe_difference(
            a_net, b_net, n_boot=b.n_boot, block_length=b.block_length,
            seed=b.seed, alpha=b.alpha, label=name,
        )
        rows.append({
            "sensitivity": name,
            "sharpe_A": strat_mod.sharpe_ratio(a_net),
            "sharpe_B": strat_mod.sharpe_ratio(b_net),
            "sharpe_C": strat_mod.sharpe_ratio(arms["C_always"].net_return.to_numpy()),
            "delta_A_minus_B": boot.point,
            "ci_low": boot.ci_low,
            "ci_high": boot.ci_high,
            "p_value": boot.p_value,
            "excludes_zero": boot.excludes_zero,
            "n_days": len(a_net),
            "n_folds": n_folds,
            "min_expected_duration": float(durations.min()),
        })
    return pd.DataFrame(rows).set_index("sensitivity")
