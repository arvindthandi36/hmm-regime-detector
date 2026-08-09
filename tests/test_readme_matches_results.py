"""Every number quoted in the README must appear in `results/primary/summary.json`.

A README is the part of a study people actually read, and it is the part most likely to drift
from the data — a specification changes, the pipeline is rerun, and the prose keeps the old
figure. This test makes that drift a build failure.

`summary.json` is the canonical record. If it and the README disagree, the README is wrong.

Skipped when the results directory is absent (a fresh clone, or CI without the data cache).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "primary" / "summary.json"
README = ROOT / "README.md"


def _normalise(text: str) -> str:
    """Fold typographic dashes to ASCII so prose formatting cannot break a numeric match."""
    for dash in ("−", "–", "—"):  # minus, en dash, em dash
        text = text.replace(dash, "-")
    return text


@pytest.fixture(scope="module")
def summary() -> dict:
    if not SUMMARY.exists():
        pytest.skip("no results/primary/summary.json; run `make all`")
    return json.loads(SUMMARY.read_text())


@pytest.fixture(scope="module")
def readme() -> str:
    return _normalise(README.read_text())


def _assert_quoted(readme: str, value: str, label: str) -> None:
    """Assert the README quotes `value`, allowing a thousands separator.

    Prose should read naturally ("1,000 draws"), and a test that forced "1000" would be
    dictating formatting rather than checking correctness. Both forms are accepted; anything
    else is drift.
    """
    candidates = {value}
    if value.lstrip("+-").isdigit():
        candidates.add(f"{int(value):,}")
    assert any(c in readme for c in candidates), (
        f"README does not quote the computed {label}: expected one of {sorted(candidates)}"
    )


# -- headline figures --------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["A_hmm", "B_vol_filter", "C_always"])
def test_readme_quotes_each_arms_sharpe(readme, summary, arm):
    _assert_quoted(readme, f"{summary['arms'][arm]['sharpe']:+.3f}", f"{arm} Sharpe")


def test_readme_quotes_the_primary_endpoint(readme, summary):
    p = summary["primary_endpoint"]
    _assert_quoted(readme, f"{p['delta_sharpe']:+.3f}", "primary delta Sharpe")
    _assert_quoted(readme, f"{p['ci_low']:+.3f}", "primary CI lower bound")
    _assert_quoted(readme, f"{p['ci_high']:+.3f}", "primary CI upper bound")
    _assert_quoted(readme, f"{p['p_value']:.3f}", "primary p-value")


def test_readme_states_the_verdict_honestly(readme, summary):
    """If the endpoint is inconclusive, the README must say so — not imply a positive result."""
    p = summary["primary_endpoint"]
    if not p["excludes_zero"]:
        assert "INCONCLUSIVE" in readme.upper(), (
            "the interval contains zero but the README does not say the result is inconclusive"
        )


def test_readme_quotes_the_secondary_endpoints(readme, summary):
    for key in ("A_vs_C", "B_vs_C"):
        s = summary["secondary_endpoints"][key]
        _assert_quoted(readme, f"{s['point']:+.3f}", f"{key} point estimate")


# -- regime geometry ---------------------------------------------------------------------


def test_readme_quotes_the_expected_durations(readme, summary):
    for d in summary["regime_geometry"]["mean_expected_durations_days"]:
        _assert_quoted(readme, f"{d:.1f}", "expected state duration")


def test_readme_quotes_the_shortest_fold_duration(readme, summary):
    value = summary["regime_geometry"]["min_fold_expected_duration_days"]
    _assert_quoted(readme, f"{value:.1f}", "shortest per-fold expected duration")


def test_readme_quotes_the_transition_matrix(readme, summary):
    for row in summary["regime_geometry"]["mean_transition_matrix"]:
        for p in row:
            _assert_quoted(readme, f"{p:.4f}", "transition probability")


def test_readme_quotes_the_autocorrelation_inertness_finding(readme, summary):
    g = summary["regime_geometry"]
    _assert_quoted(readme, f"{g['autocorr_feature_state_spread']:.3f}", "autocorr state spread")
    _assert_quoted(readme, f"{g['autocorr_feature_noise_band_95']:.3f}", "autocorr noise band")
    assert not g["autocorr_feature_separates_states"], (
        "the autocorrelation feature now separates the states; the README claim is stale"
    )


# -- sample and process ------------------------------------------------------------------


def test_readme_quotes_the_out_of_sample_window(readme, summary):
    oos = summary["oos"]
    _assert_quoted(readme, oos["start"], "out-of-sample start date")
    _assert_quoted(readme, oos["end"], "out-of-sample end date")
    _assert_quoted(readme, f"{oos['n_days']:,}", "out-of-sample day count")
    _assert_quoted(readme, f"{oos['years']:.1f}", "out-of-sample years")


def test_readme_quotes_the_refit_count(readme, summary):
    _assert_quoted(readme, str(summary["walk_forward"]["n_folds"]), "number of refits")


def test_readme_quotes_the_permutation_counts(readme, summary):
    """The evidence that the label permutation rule was necessary rather than decorative."""
    counts = summary["walk_forward"]["permutation_counts"]
    assert len(counts) >= 2, "no permutation flips occurred; the README claim is stale"
    for value in counts.values():
        _assert_quoted(readme, str(value), "permutation count")


def test_readme_quotes_the_restart_likelihood_spread(readme, summary):
    w = summary["walk_forward"]
    _assert_quoted(readme, f"{w['mean_restart_loglik_spread']:.1f}", "mean restart LL spread")
    _assert_quoted(readme, f"{w['max_restart_loglik_spread']:.1f}", "max restart LL spread")


def test_readme_quotes_the_data_manifest_hash(readme, summary):
    """Ties the published numbers to one exact download."""
    manifest = summary["data_manifest"]
    _assert_quoted(readme, manifest["frame_sha256"], "data SHA-256")
    _assert_quoted(readme, f"{manifest['n_rows']:,}", "row count")


def test_readme_quotes_the_effective_sample_size(readme, summary):
    """The denominator a hostile reader computes for themselves; better coming from us."""
    eff = summary["effective_sample"]
    _assert_quoted(readme, str(eff["n_regime_switches_realised"]), "realised regime switches")
    _assert_quoted(readme, f"{eff['days_per_switch_realised']:.0f}", "days per switch")
    _assert_quoted(
        readme,
        f"{eff['n_switches_implied_by_transition_matrix']:.1f}",
        "switches implied by the transition matrix",
    )
    assert eff["n_regime_switches_realised"] < eff["n_oos_days"] / 10, (
        "switch count is no longer two orders of magnitude below the day count; "
        "the README's framing of the effective sample is stale"
    )


K_SWEEP = ROOT / "results" / "primary" / "k_sweep.json"


def test_readme_quotes_the_k_sweep():
    """The fragility table must match the computed sweep, including its sign changes."""
    if not K_SWEEP.exists():
        pytest.skip("no k_sweep.json; run the K sweep")
    readme_text = _normalise(README.read_text())
    rows = json.loads(K_SWEEP.read_text())
    for row in rows:
        _assert_quoted(readme_text, f"{row['delta']:+.3f}", f"delta at K={row['k']}")
        _assert_quoted(readme_text, f"{row['sharpe_A']:.3f}", f"Sharpe A at K={row['k']}")
        _assert_quoted(
            readme_text, f"{row['min_duration']:.1f}", f"shortest duration at K={row['k']}"
        )
    # The counterfactual argument in the README depends on K=2 being the best of the sweep.
    best = max(rows, key=lambda r: r["delta"])
    assert best["k"] == 2, (
        "K=2 is no longer the best-performing state count; the README's counterfactual "
        "argument about selecting K by result is stale"
    )


MIXTURE = ROOT / "results" / "primary" / "mixture_emissions.json"


def test_readme_quotes_the_emission_diagnostics(readme, summary):
    """The fat-tail measurement must be the computed one, not a remembered one."""
    d = summary["emission_diagnostics_D32"]
    _assert_quoted(readme, f"{d['raw_return']['excess_kurtosis']:.3f}", "raw return kurtosis")
    _assert_quoted(
        readme,
        f"{d['whitened_residual']['return_feature_excess_kurtosis']:.3f}",
        "whitened residual kurtosis",
    )
    _assert_quoted(
        readme,
        f"{d['excess_kurtosis_absorbed_by_state_structure']:.3f}",
        "kurtosis absorbed by the state structure",
    )


def test_readme_does_not_claim_the_gaussian_assumption_holds(readme, summary):
    d = summary["emission_diagnostics_D32"]
    if d["whitened_residual"]["gaussian_assumption_visibly_violated"]:
        assert "visibly violated" in readme.lower() or "no, and here is by how much" in (
            readme.lower()
        ), "the residual is visibly non-Gaussian but the README does not say so"


def test_readme_quotes_the_mixture_robustness_check():
    if not MIXTURE.exists():
        pytest.skip("no mixture_emissions.json; run the mixture sensitivity")
    readme_text = _normalise(README.read_text())
    m = json.loads(MIXTURE.read_text())
    _assert_quoted(readme_text, f"{m['delta_A_minus_B']:+.3f}", "mixture delta")
    _assert_quoted(readme_text, f"{m['sharpe_A']:.3f}", "mixture Sharpe A")
    _assert_quoted(readme_text, f"{m['ci_low']:+.3f}", "mixture CI low")
    _assert_quoted(readme_text, f"{m['ci_high']:+.3f}", "mixture CI high")


def test_em_nonconvergence_warnings_are_negligible(summary):
    """D-33: the claim that the EM warning is benign, asserted against the recorded numbers."""
    w = summary["walk_forward"]
    assert w["all_folds_converged"], "some folds genuinely failed to converge"
    # A relative change beyond 1e-6 would no longer be floating-point noise.
    assert w["max_nonmonotone_em_delta"] / 1e4 < 1e-6, (
        "non-monotone EM steps are no longer negligible relative to the log-likelihood; "
        "the README's characterisation of them as float noise is stale"
    )


SENSITIVITIES_CSV = ROOT / "results" / "primary" / "tables" / "sensitivities.csv"


def test_readme_sensitivity_table_matches_the_computed_one():
    """Every pre-registered sensitivity must appear in the README with its computed delta.

    This is the table most likely to go stale, because adding a sensitivity changes the CSV
    but not the prose. A missing row here means the README is quietly hiding a variation.
    """
    if not SENSITIVITIES_CSV.exists():
        pytest.skip("no sensitivities.csv; run `make sensitivities`")
    import csv

    readme_text = _normalise(README.read_text())
    with SENSITIVITIES_CSV.open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows, "sensitivities.csv is empty"
    for row in rows:
        name = row["sensitivity"]
        delta = float(row["delta_A_minus_B"])
        _assert_quoted(readme_text, f"{delta:+.3f}", f"delta for sensitivity {name!r}")


def test_every_configured_sensitivity_was_actually_run():
    """A sensitivity declared in config but absent from the results is an undisclosed gap."""
    if not SENSITIVITIES_CSV.exists():
        pytest.skip("no sensitivities.csv; run `make sensitivities`")
    import csv

    from regimes.config import SENSITIVITIES

    with SENSITIVITIES_CSV.open() as handle:
        ran = {row["sensitivity"] for row in csv.DictReader(handle)}
    missing = set(SENSITIVITIES) - ran
    assert not missing, f"declared but never run: {sorted(missing)}"


# -- look-ahead diagnostic ---------------------------------------------------------------


def test_readme_quotes_the_lookahead_diagnostic(readme, summary):
    look = summary["lookahead_diagnostic"]
    for value in look["sharpe"].values():
        _assert_quoted(readme, f"{value:+.3f}", "look-ahead arm Sharpe")
    _assert_quoted(readme, f"{look['smoothed_minus_filtered_sharpe']:+.3f}", "look-ahead premium")


def test_readme_quotes_the_arm_similarity(readme, summary):
    value = summary["arm_similarity"]["net_return_correlation_A_B"]
    _assert_quoted(readme, f"{value:.3f}", "A/B net return correlation")


def test_readme_quotes_the_null_arm(readme, summary):
    """Arm D is the sceptic's control; its numbers must be the computed ones."""
    n = summary["null_arm_D"]
    _assert_quoted(readme, f"{n['null_sharpe_mean']:.3f}", "null mean Sharpe")
    _assert_quoted(readme, f"{n['null_sharpe_sd']:.3f}", "null Sharpe sd")
    _assert_quoted(readme, str(n["n_draws"]), "null draw count")
    for arm in ("A_hmm", "B_vol_filter", "C_always"):
        _assert_quoted(
            readme, f"{n['percentile_of_each_arm'][arm]:.1f}", f"{arm} percentile in the null"
        )
    for d in n["expected_durations_days"]:
        _assert_quoted(readme, f"{d:.1f}", "null expected duration")


def test_readme_states_the_null_arm_verdict_honestly(readme, summary):
    """If Arm A fails to clear the null, the README must not imply the HMM carries information."""
    n = summary["null_arm_D"]
    if not n["arm_A_beats_null_at_5pct"]:
        assert "does not clear the null" in readme.lower() or (
            "slow switching" in readme.lower()
        ), "Arm A fails the persistence-matched control but the README does not say so"
        for phrase in ("the HMM clearly beats", "beats the persistence-matched null"):
            assert phrase.lower() not in readme.lower(), f"README overclaims: {phrase!r}"


def test_null_arm_is_genuinely_persistence_matched(summary):
    """The control is only meaningful if its exposure really does match Arm A's."""
    n = summary["null_arm_D"]
    assert abs(n["null_time_invested_mean"] - n["observed_time_invested_arm_A"]) < 0.05, (
        "the null arm's average exposure no longer matches Arm A's; it is not a fair control"
    )


def test_readme_does_not_claim_significance_the_data_lacks(readme, summary):
    """A blunt guard against the single most damaging kind of README drift."""
    p = summary["primary_endpoint"]
    if not p["excludes_zero"]:
        for phrase in (
            "statistically significant improvement",
            "significantly outperforms",
            "the HMM beats the volatility filter at",
        ):
            assert phrase.lower() not in readme.lower(), (
                f"README claims {phrase!r} but the primary interval contains zero"
            )
