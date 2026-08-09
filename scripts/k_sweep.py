"""Run the K sweep: K=2 (primary), 3, 4. Writes the figure and a JSON record."""
import json
from pathlib import Path
import pandas as pd
from regimes.config import PRIMARY, SENSITIVITIES
from regimes import pipeline, stats as st, strategy as sg, report

rows = []
# K=2 comes straight from the committed primary summary; never recomputed differently.
s = json.load(open("results/primary/summary.json"))
p = s["primary_endpoint"]
rows.append({"k": 2, "delta": p["delta_sharpe"], "ci_low": p["ci_low"], "ci_high": p["ci_high"],
             "p_value": p["p_value"], "sharpe_A": s["arms"]["A_hmm"]["sharpe"],
             "min_duration": s["regime_geometry"]["min_fold_expected_duration_days"]})

for k, name in ((3, "k3"), (4, "k4")):
    cfg = SENSITIVITIES[name]
    res = pipeline.run_study(cfg, n_jobs=8)
    a = res.arms["A_hmm"].net_return.to_numpy()
    b = res.arms["B_vol_filter"].net_return.to_numpy()
    bs = PRIMARY.bootstrap
    boot = st.paired_bootstrap_sharpe_difference(
        a, b, n_boot=bs.n_boot, block_length=bs.block_length, seed=bs.seed, label=name)
    rows.append({"k": k, "delta": boot.point, "ci_low": boot.ci_low, "ci_high": boot.ci_high,
                 "p_value": boot.p_value, "sharpe_A": sg.sharpe_ratio(a),
                 "min_duration": float(min(res.wf.fold_table()[f"dur_{j}"].min() for j in range(k)))})
    print(f"K={k}: delta {boot.point:+.4f} [{boot.ci_low:+.4f},{boot.ci_high:+.4f}] p={boot.p_value:.4f}", flush=True)

out = Path("results/primary/k_sweep.json")
out.write_text(json.dumps(rows, indent=2) + "\n")
report.plot_k_sensitivity(rows, Path("results/figures/k_sensitivity.png"))
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
