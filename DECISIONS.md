# Decision log

Every choice that could have gone another way, and when it was made.

| Tag | Meaning |
|---|---|
| **PRE-SPECIFIED** | fixed in [`PREREGISTRATION.md`](PREREGISTRATION.md) before the first download |
| **DATA-DEPENDENT** | decided *after* the pre-registration was frozen. Each entry states whether it can affect the reported inference. |
| **EXPLORATORY** | looked at because it was interesting. Never used to select the headline. |

The `DATA-DEPENDENT` tag is applied to anything not fixed in advance, including engineering
decisions that cannot touch the result. That is deliberate: a log that quietly exempts
"obviously harmless" choices from disclosure is doing the opposite of its job.

---

## PRE-SPECIFIED

| # | Decision | Rationale |
|---|---|---|
| D-02 | Instrument `SPY`, 1993-01-29 to 2025-12-31 | Longest liquid continuous history for a US equity index proxy. One instrument, so the scope limit is explicit rather than hidden behind a universe. |
| D-03 | **K = 2** states | The economic hypothesis under test is calm vs turbulent. Two states is the minimal model expressing it. Choosing K by resulting Sharpe is the single most common way this project produces a fake result and is prohibited. BIC is logged per training fold as a diagnostic and never used for selection. |
| D-04 | **Full** covariance | The economically meaningful content of a turbulent state is not only high variance but the negative return/volatility correlation within it. A diagonal covariance cannot represent that. |
| D-05 | Four features: log return; 20-day realised vol; 60-day lag-1 autocorrelation; 60-day momentum | Each is a trailing window ending at *t*. The 60-day autocorrelation window is the shortest whose sampling error 1/√n is below 0.13. |
| D-06 | State ordering by **ascending fitted state mean of `realised_vol`** | Solves the label permutation problem. A mean parameter of an observed volatility feature is estimated with materially lower sampling variance than a fitted conditional covariance, so it gives a more stable ordering across 300-odd refits. Ties break by state index, making the rule total. |
| D-07 | Expanding window, minimum 1260 training days, refit every 21 | Regime transitions are rare; a rolling window discards the transitions the off-diagonal of the transition matrix is estimated from. Rolling is run as a sensitivity. |
| D-08 | The strategy trades **filtered** posteriors only | `hmmlearn`'s `predict` (Viterbi) and `predict_proba` (smoothed) both condition on the whole sequence. Smoothed and Viterbi are computed and reported as a look-ahead diagnostic and drive no position. |
| D-09 | Both Arm A and Arm B produce a **binary** in/out signal | So Arm A cannot win on the shape of its position function rather than on its information. |
| D-10 | Volatility targeting at 10% annualised, leverage capped at 1.5 | Arms compared at matched ex-ante risk rather than matched notional. The cap binds identically for all arms. |
| D-11 | Execution lag of **2 trading days** | Signal at close *t*, position established at close *t+1*, earning *t+1 → t+2*. One day more conservative than the usual academic convention, which assumes you trade at the very close you computed the signal from. |
| D-12 | Costs 2 bp per unit one-way turnover | Conservative all-in for a liquid ETF. 0, 5 and 10 bp reported as sensitivities. |
| D-13 | Primary endpoint: Δ net Sharpe (A − B), paired stationary bootstrap, expected block 21, 10,000 replicates | One primary endpoint. Paired because the arms are highly correlated; blocked because daily returns are serially dependent. |
| D-14 | 10 EM restarts, best training log-likelihood retained, seed 20260809 | EM reaches only local optima, and `hmmlearn` defaults to a single fit. Declared in advance so the restart count cannot be tuned afterwards. |
| D-15 | 2026 data reserved, never downloaded | Enforced structurally: the data layer raises if any row falls on or after 2026-01-01. |
| D-16 | Adjusted close throughout | Every return is a total return. Raw OHLC is used only for the optional high-low feature, which is not in the primary set. |
| D-17 | The filter is initialised at the fold's **training start**, not reset each block | Still strictly causal at every index. Resetting the belief every 21 days would inject an artificial discontinuity that has nothing to do with the data. |

---

## DATA-DEPENDENT

Decided after the pre-registration was frozen.

| # | Decision | Reason | Can it affect the reported inference? |
|---|---|---|---|
| D-01 | `hmmlearn` installed by building its sdist rather than from a wheel | No cp314 wheel exists for `hmmlearn` 0.3.3; the build from source succeeds against the pinned toolchain. | **No.** Same library, same version, same algorithm. |
| D-18 | **Cash earns nothing while an arm is flat** (risk-free rate = 0) | The pre-registration did not specify it. This is a genuine gap, disclosed rather than quietly resolved. Time invested is reported per arm, and a constant 2% cash rate — crediting `1 − position` and charging it when the volatility target levers above 1 — is reported alongside the headline. | **Yes, in principle.** It moves Arms A and B in the same direction, so the primary A-vs-B endpoint is largely insensitive; the A-vs-C comparison is not. Both versions are reported. |
| D-19 | Turnover is charged on the first day of the common window | Entering from flat is a real trade. | **No.** One day in ~7,000. |
| D-20 | High-low feature implemented as the **Parkinson** estimator | The pre-registration said "high-low range as a volatility proxy" without naming an estimator. Parkinson is the standard choice and is stated here rather than left implicit. | **No.** Extended feature set only, which is a sensitivity, never the headline. |
| D-21 | Volume z-score computed on **log** volume over a 60-day window | The pre-registration named the feature but not the transform or window. Log because raw share volume is right-skewed and trends upward across decades. | **No.** Same reason as D-20. |
| D-22 | `min_covar` left at `hmmlearn`'s default of 1e-3 | Not specified in advance. It is a floor on the covariance diagonal that prevents degenerate collapse onto a single point. | **Marginally.** Recorded so a reader can vary it. |
| D-23 | EM restarts that fail (singular covariance, empty state) are **discarded**, not repaired | Repairing a degenerate fit would be an undeclared modelling choice. The number of successful restarts is persisted per fold. | **Only if many restarts failed.** The count is in `results/primary/walkforward_folds.json`. |
| D-24 | The rolling-window sensitivity uses a window equal to `min_train` (1260) | The pre-registration named the sensitivity but not the window; 1260 keeps it comparable to the expanding case's minimum. | **No.** Sensitivity only. |
| D-25 | Markdown tables are formatted by a local helper rather than `DataFrame.to_markdown` | `to_markdown` requires `tabulate`; adding a dependency to format a table is a poor trade. | **No.** |
| D-26 | Sensitivities that change only costs or the execution lag reuse the primary walk-forward fit | The fitted regimes are identical by construction — nothing in the model depends on the cost rate — so refitting would spend 20 minutes reproducing the same models. | **No.** Verifiable: those variants share the primary's `walkforward_folds.json`. |
| D-27 | **BLAS/OpenMP thread counts pinned to 1** in `src/regimes/__init__.py`, before numpy is imported | Discovered while writing the reproducibility tests: multi-threaded reduction order made two identical EM fits in one process differ by ~1e-12 in log-likelihood. That is scientifically irrelevant and reproducibility-fatal — it makes "a fixed seed reproduces the result" false as usually stated. Pinning removed it entirely (6 identical fits where the default gave 2 distinct answers). It costs nothing: the matrices are small, single-threaded is marginally faster on them, and the walk-forward parallelises across folds in separate processes where per-process single-threading is correct anyway. Pre-existing environment values are respected. | **No** — the differences it removes are ~1e-12. But it is what makes the README's reproducibility claim literally true rather than approximately true, so it is disclosed rather than buried. Across *processes* (`--jobs 1` vs `--jobs 8`) agreement remains ~1e-11, and a test asserts that cannot move a reported Sharpe. |

---

## Revision pass, 2026-08-09

A second pass after the primary result was known. Everything below is therefore
**DATA-DEPENDENT** by definition: it was decided with the headline in view. That is exactly
why each entry says so rather than being folded silently into the original design.

| # | Decision | Reason | Can it affect the reported inference? |
|---|---|---|---|
| D-28 | README restructured to lead with all three pairwise comparisons, with the *significant* one (B vs C) first | The only comparison clearing 5% was buried below an inconclusive primary endpoint. Leading with the null was not more honest, just less informative — a reader skimming the top learned less than the data supports. The primary endpoint is unchanged and still labelled primary. | **No.** Presentation only. No number changed. |
| D-29 | Effective sample size (realised regime-switch count) computed, printed by the CLI, and reported in the README and LIMITATIONS | A hostile reader will divide the out-of-sample span by the fitted durations and conclude the study rests on tens of events. Far better coming from us, with the exact realised figure rather than an estimate. | **No.** It changes no estimate; it explains the width of an interval that was already reported. |
| D-30 | **K = 4 added to the state-count sweep** (EXPLORATORY), and the K dependence promoted from an appendix row to its own README section | K = 3 alone showed the headline is fragile to the state count but not the *shape* of that dependence. Three points show it is monotone and sign-changing, which is a much stronger statement than one alternative. Added after the primary result was known. | **No.** K = 2 was fixed a priori and stays the headline regardless of which K performs best — which is exactly the point the section makes. |
| D-31 | **Arm D added: a persistence-matched, information-free control.** A two-state Markov chain calibrated to the HMM's own mean fitted transition matrix, 1000 draws, each costed and executed by exactly the same code path as Arm A. | Arms A, B and C cannot separate "the model carries regime information" from "an in/out signal that flips every hundred days samples the market in long contiguous stretches, and some draws of that look good by chance". Without the control, Arm A's result is uninterpretable. Added in the revision pass, after the primary result was known — hence DATA-DEPENDENT. | **It does not change any existing estimate**, but it materially changes the *interpretation*, and against the study's interest: Arm A sits at the 80.5th percentile of the null with p = 0.196, so it does not clear a control matched on persistence alone. Reported as a headline finding, not an appendix. Draw count fixed at 1000 before the arm was first run and deliberately not raised afterwards. |
| D-32 | **Gaussian emissions measured, not just disclaimed**: out-of-sample whitened-residual excess kurtosis per state and per feature, plus a Gaussian-*mixture* emission variant (2 components per state) reported as a robustness check | LIMITATIONS.md asserted the misspecification without quantifying it. A caveat nobody measures is a disclaimer. Decided after the primary result was known — hence DATA-DEPENDENT, and that tag is the point. | **The diagnostics change no estimate.** The mixture variant is a sensitivity and cannot change the headline, which stays at the pre-registered Gaussian specification. Both are reported whichever way they come out. |
| D-34 | Synthetic test fixture recalibrated to the **real** fitted state volatilities (ratio ~2.3 rather than ~3.7), and the Viterbi non-causality test rewritten to use prefix consistency rather than perturbation | Found by running the suite the way CI runs it — from a fresh clone with no data cache, so the fixtures fall back to synthetic data. The old fixture was so cleanly separable that Viterbi decoding coincided with causal decoding on it, which meant a test asserting Viterbi looks ahead passed only on real data. A suite that only ever runs against easy data proves very little. | **No.** Test-only. But it fixes a test that was passing for the wrong reason, and the prefix-consistency formulation now mirrors the filtered case exactly: filtered *is* prefix-consistent, Viterbi is not. |
| D-33 | hmmlearn's "Model is not converging" warning **counted rather than printed**, with the count and the largest decrease persisted per fold | EM is monotone in exact arithmetic, so hmmlearn warns on any decrease beyond sqrt(eps). Observed: 1 fold in 332, one step, largest decrease 1.29e-06 against a log-likelihood of order 1e4 — a relative change of ~1e-10, i.e. floating-point error in the E-step accumulation, not a convergence failure. Every fold's `converged` flag is True. | **No.** Suppressing it silently would have been worse than printing it, so it is counted and the numbers are published, which makes "benign" checkable rather than asserted. |

## EXPLORATORY

Reported for interest. None of these selected, tuned, or filtered anything.

| # | Item | Why it is here |
|---|---|---|
| E-01 | Spread of training log-likelihood across the 10 EM restarts, per fold | Noticed during implementation that the spread is large, which is direct evidence that EM local optima are a live problem here rather than a textbook caveat. Reported so the reader can see it too. |
| E-02 | Fitted regime geometry across all refits (`regime_stability.png`) | Shows whether expected durations and the state volatility means are stable across refits, or whether the permutation rule is ordering on a distinction that wanders. |
| E-03 | Position and net-return correlation between Arms A and B | The pre-registration registers the *signal agreement rate* (section 10). These two are extra views of the same question. |
| E-04 | The i.i.d. analytic Sharpe standard error, shown next to the bootstrap one | A bootstrap interval materially wider than the i.i.d. formula is evidence that serial dependence matters. Diagnostic only; the reported interval is always the bootstrap. |
| E-05 | Effective number of regime transitions in the out-of-sample window | The honest denominator for how much the data can say about transition dynamics. Carried into [`LIMITATIONS.md`](LIMITATIONS.md). |

---

## Deviations from the pre-registration

**None affecting the specification.** The primary endpoint, K, the feature set, the
walk-forward scheme, the arm definitions, the sizing, the costs and the execution lag are all
as registered. D-18 records the one genuine *gap* in the pre-registration — the treatment of
cash — which was resolved after the fact and is reported both ways.
