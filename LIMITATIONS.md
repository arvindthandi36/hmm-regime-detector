# Limitations

What this study cannot tell you. Read this before quoting any number from the README.

The numeric values here are recomputed from `results/primary/summary.json` on every run; where
a figure appears it is the realised one, not an illustration.

---

## 1. Scope: single asset, single regime definition, single period

Everything rests on **SPY, 1993-2025**. This is a single-asset study: one instrument, in a
single market, over
a single macroeconomic era — one in which US equities rose, real rates fell for most of the
sample, and every volatility spike was followed by a policy response. A regime model fitted
to that history has learned that era as much as it has learned "regimes".

There is also only **one definition of regime** on offer: a two-state Gaussian mixture over
four volatility-and-momentum features. A model that finds nothing under this definition has
not shown that regimes do not exist, only that these features and this parameterisation do
not find them. Nothing here generalises to other assets, other feature sets, other state
counts, or to a period containing a sustained equity bear market of a kind absent from the
sample.

**The out-of-sample window is not a fresh sample.** It is 1998-2025 of the same series that
motivated the design. Genuinely untouched data would be a different instrument or a different
period; the 2026 holdout reserved in the pre-registration is the only truly clean data
available here, and it is deliberately not analysed.

## 2. EM finds local optima, and the surface is not flat

The Baum-Welch algorithm is a hill-climb on a likelihood surface with many peaks. It
guarantees a local optimum, never a global one. This study runs 10 restarts per fit and keeps
the best training log-likelihood — and the spread across restarts within a single fold averages
**22.9 log-likelihood units and reaches 309.1** at worst. That is direct evidence the surface
has multiple attracting basins, and that a single fit (`hmmlearn`'s default) would land
somewhere arbitrary.

Ten restarts reduces the problem; it does not solve it. There is no guarantee the retained fit
is the global optimum, and no practical way to establish that it is. The per-restart
log-likelihoods are persisted in `results/primary/walkforward_folds.json` so the spread can be
inspected rather than taken on trust.

A related artefact, now measured (D-33): `hmmlearn` warns whenever an EM step *lowers* the
log-likelihood by more than √eps, because EM is monotone in exact arithmetic. Across all 332
refits this happened **once**, with a decrease of 1.29e-06 against a log-likelihood of order
1e4 — a relative change of about 1e-10, i.e. floating-point error in the E-step accumulation.
**Every fold converged.** The counts are in `summary.json` so this characterisation is
checkable rather than asserted.

## 3. Gaussian emissions, fat-tailed returns

The model assumes returns within a state are **multivariate normal**. Daily equity returns are
not. They are leptokurtic — excess kurtosis is large and positive over any long sample — and
the largest daily moves are many normal standard deviations from the mean, at frequencies a
Gaussian assigns essentially zero probability.

The consequence is specific, not vague. A Gaussian HMM cannot represent a fat tail *within* a
state, so it represents it as a **transition between states**. Some of what the model reports
as a regime switch is the model's only available way of expressing an outlier. This
mechanically inflates the apparent evidence for regime structure: a mixture of two Gaussians
fits a fat-tailed unimodal distribution well, which is exactly why a two-state fit will look
convincing whether or not two states exist.

**This is now measured rather than asserted** (D-32). Out of sample, the raw daily return has
excess kurtosis **10.834**; the whitened residual — what is left after the state structure has
done its work — still has **3.777**. So two states absorb about 65% of the fat tail and leave a
third of it. The residual non-normality is concentrated almost entirely in the turbulent state
(excess kurtosis 6.155 against 0.916 in the calm state), exactly where the theory above says it
should be.

The obvious remedy was also run. Refitting with **Gaussian mixture emissions** — two components
per state, which *can* hold a fat tail inside a state — moves the primary difference from
+0.236 to +0.207 and leaves the interval containing zero. The conclusion is therefore not an
artefact of the Gaussian assumption; nor does relaxing it rescue the study. Both directions are
reported. Student-t emissions are not implemented.

## 4. The effective sample size is the number of transitions, not the number of days

This is the most under-appreciated limitation in the study, and it makes the headline interval
wider than the day count suggests.

The out-of-sample window contains 6,965 daily observations, but the model's claim is about
**regime switching**. Fitted expected state durations are 114 and 84 trading days, and the
realised filtered label changes state **125 times** across the whole out-of-sample period —
roughly 62 complete regime cycles, one switch per 56 trading days.

Everything the model asserts about *transition dynamics* — the off-diagonal of the transition
matrix, how long regimes last, whether the process is Markov at all — rests on that small
number. Seven thousand days do not give seven thousand independent observations of a
transition; they give a few dozen, heavily overlapping. Standard errors computed as if daily
observations were independent are badly optimistic, which is why the study uses a *blocked*
bootstrap and why the reported interval is wide.

## 5. A two-state fit returns two states unconditionally

`GaussianHMM(n_components=2)` will partition any input into two states. It has no way to
report "there is one state here", and it will not fail on data with no regime structure at
all — it will return a boundary through the data and a transition matrix describing movement
across it.

So the existence of a fitted two-state model is **not evidence that two states exist**. This
is precisely why Arm B is the comparator: a rolling volatility median also partitions the same
data in two, using two lines of code and no latent-variable model. The question the study asks
is not "does the HMM find states" — it always will — but "does what it finds beat the trivial
partition". K = 2 was fixed a priori for the same reason: selecting K by which value produced
the best Sharpe would guarantee finding structure whether or not any exists.

**And the results show this is not hypothetical.** The primary difference decays monotonically
in K and changes sign: **+0.236 at K = 2, +0.033 at K = 3, −0.134 at K = 4.** The finding is
materially specific to two states. Because K was fixed in advance, that fragility is visible.
Had K been chosen by result, K = 2 would have been selected, the reported number would have
been the maximum of three draws presented as a single pre-specified estimate, and the reader
would have had no way to know it was conditional on a choice made after seeing it. This is the
clearest demonstration in the study of what pre-registration is actually for.

**A related limit, and the sharper one.** A two-state fit also imposes *persistence*, and
persistence alone changes the return distribution of an in/out strategy. Arm D (a Markov chain
matched to the model's fitted transition matrix but carrying no information about returns) puts
Arm A at only the **80.5th percentile**, p = 0.196. So the study cannot show that what the HMM
found is regime *information* rather than slow switching. That is the strongest single
limitation on the headline and it is stated in the README, not only here.

## 6. The study is underpowered by construction

Registered in advance, in `PREREGISTRATION.md` section 8, before any result was seen.

For an unpaired comparison, the standard error of a single annualised Sharpe at SR = 0.5 over
28 years is about √((1 + 0.5·0.5²)/28) ≈ 0.20. Detecting a Sharpe difference of 0.2 with 80%
power at two-sided α = 0.05 needs a standard error of 0.2/2.802 ≈ 0.071 — roughly a third of
that. The paired design is the only reason the study has any power at all, because Arms A and
B are highly correlated and the difference is far better determined than either level.

Whether that is enough is an empirical question answered in the README. Where the realised 95%
interval spans ±0.2, the honest reading is that this sample cannot distinguish "no difference"
from "a difference worth caring about" — not that the difference is zero.

## 7. Realised volatility is used three times over

The same 20-day realised volatility estimate is:

1. a feature the HMM is fitted on,
2. the entire basis of Arm B's signal, and
3. the denominator of the volatility-target scalar shared by all three arms.

This is deliberate — reusing it is what makes the arms comparable — but it has two
consequences. Arms A and B are mechanically similar, so their signal agreement rate is high
for structural reasons and not only because the HMM has learned volatility. And the volatility
targeting itself does a large part of the risk management in *every* arm, including Arm C,
which compresses the differences between them. A version of this study without volatility
targeting would show larger arm differences and would also be comparing different risk
budgets, which is worse.

## 8. Costs, execution and market microstructure

A single cost of 2 bp per unit of one-way turnover is applied uniformly from 1998 to 2025. That
is wrong in a known direction: SPY's quoted spread in 1998, pre-decimalisation, was many times
wider than today's sub-basis-point spread. The early part of the sample is therefore costed too
cheaply, and the arms that trade more are flattered more. Sensitivities at 0, 5 and 10 bp
bracket this; a time-varying cost model would be better and is not implemented.

Also absent: market impact (assumed zero — defensible for SPY at modest size, not at scale),
borrow costs, financing on the levered portion beyond the D-18 cash sensitivity, taxes, and
any execution slippage beyond the two-day lag.

## 9. Instrument and data provenance

SPY is a survivor and its history is the history of a market that did not collapse. That is
less severe than a single-stock survivorship problem — it is an index proxy, not a stock
picked for having survived — but the period is still one in which a passive long position in
US equities was an unusually good trade, which sets a high bar for any timing overlay to clear
and is part of why Arm C is hard to beat.

The data comes from Yahoo Finance, which revises history without notice. The content-addressed
cache and its SHA-256 manifest make a revision detectable, not preventable; if the upstream
data changes, `regimes verify` fails and the published numbers should not be compared to a
rerun until the difference is explained.

## 10. Multiple comparisons across sensitivities

There is one primary endpoint, and it carries no multiplicity correction because it is the
only pre-registered test. The eight sensitivities in section 9 of the pre-registration are
additional comparisons, and with that many variations one crossing a 5% threshold by chance is
unremarkable. They are reported as fragility checks — a sensitivity that overturns the headline
is evidence of fragility — and no sensitivity is promoted to the headline regardless of what
it shows.

## 11. Detection is not prediction

The model infers the state *at* time *t* from data through *t*. It does not forecast the next
transition. The strategy therefore acts on a state that is already underway, and the filtered
posterior is by nature a lagging estimate: the model needs several observations of elevated
volatility before it becomes confident a turbulent state has begun.

The gap between the filtered and smoothed results in the README is the direct measure of that
lag's cost. Any use of these regime labels for forecasting — as opposed to conditioning —
would be a different study with different requirements.

## 12. What is not modelled at all

No short side (positions are long or flat, never negative). No other asset classes, so nothing
about whether the detected regimes are equity-specific or macro. No transaction-level data. No
regime-dependent volatility targeting, since that would make the sizing depend on the states
under test. No parameter uncertainty in the fitted HMM propagated into the position — the
filtered posterior is treated as if the fitted parameters were known exactly, which
understates the true uncertainty in the state estimate.
