import json
from pathlib import Path
from regimes.config import PRIMARY, SENSITIVITIES
from regimes import pipeline, stats as st, strategy as sg, diagnostics as dg

cfg = SENSITIVITIES["mixture_emissions"]
res = pipeline.run_study(cfg, n_jobs=8)
a = res.arms["A_hmm"].net_return.to_numpy(); b = res.arms["B_vol_filter"].net_return.to_numpy()
bs = PRIMARY.bootstrap
boot = st.paired_bootstrap_sharpe_difference(a, b, n_boot=bs.n_boot, block_length=bs.block_length,
                                             seed=bs.seed, label="mixture_emissions")
resid = dg.whitened_residuals(res.wf, res.feature_panel)
rep = dg.normality_report(resid)
out = {
    "sharpe_A": sg.sharpe_ratio(a), "sharpe_B": sg.sharpe_ratio(b),
    "sharpe_C": sg.sharpe_ratio(res.arms["C_always"].net_return.to_numpy()),
    "delta_A_minus_B": boot.point, "ci_low": boot.ci_low, "ci_high": boot.ci_high,
    "p_value": boot.p_value, "excludes_zero": boot.excludes_zero,
    "mean_expected_durations": res.wf.mean_expected_durations().tolist(),
    "n_mix": cfg.model.n_mix,
    "residual_return_excess_kurtosis": rep["return_feature_excess_kurtosis"],
    "residual_max_excess_kurtosis": rep["max_pooled_excess_kurtosis"],
    "null_arm_percentile_A": res.null_arm.percentile,
}
Path("results/primary/mixture_emissions.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
