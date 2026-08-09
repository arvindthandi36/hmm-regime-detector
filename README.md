# Hidden Markov Regime Detector — a pre-registered walk-forward test

**Does a Gaussian Hidden Markov Model detect equity market regimes that a rolling
realised-volatility threshold does not already capture?**

Pre-registered before the first download. Validated walk-forward with strictly causal
inference. 27.6 years out of sample, 332 refits, one primary endpoint, one confidence
interval.

---

## The answer: no — on three independent lines of evidence

The model *does* find real, persistent regimes. Expected state durations are **114.2** and
**83.6** days, the shortest fitted duration in any of the 332 refits is **64.7** days, and the
periods it shades are the ones you would name yourself. That is not in question.

The question is whether those regimes carry information you could not get more cheaply, and
whether acting on them beats doing nothing. **Three separate tests, each attacking a different
assumption, all say no.**

### 1. It does not clear a control with the same persistence and no information

An in/out signal that flips roughly every hundred days is not a neutral thing to overlay on an
equity series: it samples the market in long contiguous stretches, so its Sharpe has a wide
sampling distribution and some draws of it look good for no reason at all.

**Arm D** removes the information and keeps everything else. A two-state Markov chain is
calibrated to the HMM's *own* fitted transition matrix — matched on persistence (expected
durations 111.8 and 80.2 days) and, through the chain's stationary distribution, on average
exposure (58.5% invested against Arm A's 56.9%). Its state path never sees the price series.
1,000 draws, each costed and executed by exactly the same code path as Arm A.

| | Net Sharpe | Percentile in the null | P(null ≥ arm) |
|---|---|---|---|
| Null distribution (1,000 draws) | mean 0.454, sd 0.112 | — | — |
| **A — HMM** | +0.552 | **80.5th** | **0.196** |
| B — Volatility filter | +0.316 | 10.4th | 0.896 |
| *C — Always invested* | *+0.598* | *90.2nd* | *0.099* |

![Persistence-matched null](results/figures/null_arm_distribution.png)

**Arm A does not clear the null.** It sits at the 80.5th percentile, and **19.6% of
information-free draws with matched persistence equalled or beat it**. Persistence alone —
being in the market for long stretches and out for long stretches, chosen at random — gets a
median Sharpe of 0.453 against the HMM's 0.552. On this evidence what the model contributes is
mostly **slow switching, not regime information.**

**And it reframes the headline comparison.** The HMM beats the volatility filter by +0.236,
which sounds like the model working. The null shows what is actually happening: **Arm B sits at
the 10.4th percentile** — worse than roughly nine out of ten *random* persistence-matched
regimes. So the A-versus-B gap is driven substantially by **Arm B being anomalously bad rather
than Arm A being good.** No amount of staring at the A/B comparison alone would reveal that.

Two honest caveats. Arm C is always invested, so it is **not** persistence-matched — its
percentile is descriptive context, not a test of it. And the null's mean turnover is 6.26 a year
against Arm A's 8.38, so Arm A pays slightly more in costs than a typical draw; its gap would be
marginally larger gross.

### 2. The result reverses when the model is asked for more states

`PREREGISTRATION.md` §4 fixed **K = 2** a priori on economic grounds. K = 3 was pre-registered
as a sensitivity; K = 4 was added in the revision pass. The effect decays monotonically and
**changes sign**:

| K | Sharpe A | Δ (A − B) | 95% CI | p | Shortest fitted duration |
|---|---|---|---|---|---|
| **2** *(pre-registered)* | 0.552 | **+0.236** | [−0.005, +0.482] | 0.059 | 64.7 days |
| 3 | 0.349 | **+0.033** | [−0.220, +0.285] | 0.794 | 28.5 days |
| 4 | 0.182 | **−0.134** | [−0.426, +0.165] | 0.372 | 18.8 days |

![Delta Sharpe across K](results/figures/k_sensitivity.png)

A finding that holds at one state count and inverts at another is not a finding about markets;
it is a finding about a modelling choice. Full treatment, including the counterfactual in which
K is selected by result, is in [Why pre-specifying K mattered](#why-pre-specifying-k-mattered).

### 3. Neither timing arm beat simply staying invested

| Comparison | Δ Sharpe | 95% CI | p | Verdict |
|---|---|---|---|---|
| A − C (HMM vs always invested) | −0.047 | [−0.257, +0.168] | 0.673 | indistinguishable |
| B − C (vol filter vs always invested) | **−0.282** | **[−0.523, −0.043]** | **0.023** | **significant** |

Always invested returned the highest Sharpe of the three arms (**+0.598**). The HMM at **+0.552**
is statistically indistinguishable from it. The volatility filter at **+0.316** is *significantly
worse than doing nothing* — the only comparison in the entire study that clears the 5%
threshold, and it is a result about the cheap method being harmful, not about the model working.

That significant result is narrow and its caveats belong here rather than in a footnote: **one
instrument, one filter definition, one period, one sizing scheme.** Part of it is mechanical —
Arm B turns over 13.2 times a year against Arm C's 7.3, so it pays more in costs to be out of
the market during periods that, in this sample, mostly recovered. It does not establish that
volatility filtering is useless in general.

### Why three lines rather than one

Each test attacks a different assumption. Line 1 asks whether the signal carries information at
all, holding persistence fixed. Line 2 asks whether the answer is stable under a modelling
choice made arbitrarily in most studies. Line 3 asks whether any of it beats the null action of
doing nothing. They fail independently, and **a single inconclusive p-value would have hidden
all three.**

---

## The arms, and the primary endpoint

Over **1998-04-27 to 2025-12-31** (6,965 out-of-sample trading days), on SPY, at matched risk
and matched costs:

| Arm | Signal | Net Sharpe | 95% CI | Ann. return | Ann. vol | Max DD | Calmar | Invested |
|---|---|---|---|---|---|---|---|---|
| **A — HMM** | filtered `P(calm) ≥ 0.5` | **+0.552** | [+0.21, +0.91] | +4.57% | 8.81% | −17.6% | 0.260 | 56.9% |
| **B — Volatility filter** | 20d vol ≤ its 252d median | **+0.316** | [−0.04, +0.68] | +2.40% | 8.71% | −30.3% | 0.079 | 53.5% |
| **C — Always invested** | always | **+0.598** | [+0.26, +0.94] | +6.21% | 11.10% | −33.4% | 0.186 | 100% |
| **D — Persistence-matched null** | *information-free control* | *mean 0.454* | *sd 0.112* | — | — | — | — | *58.5%* |
| *SPY buy & hold* | *reference, **not** risk-matched* | *+0.524* | — | *+8.68%* | *19.51%* | *−55.2%* | *0.157* | *100%* |

**The pre-registered primary endpoint** is Δ net Sharpe (A − B), by paired stationary bootstrap,
10,000 replicates, expected block length 21 days:

> **Δ = +0.236, 95% CI [−0.005, +0.482], p = 0.059 — INCONCLUSIVE.** The interval contains zero.

The point estimate is substantial and the interval only barely straddles zero. Taken alone, that
is a near miss worth reporting as "promising". Taken with Arm D, it is something else: the gap
is real but it is mostly Arm B underperforming a random control, and the same +0.236 does not
survive K = 3. **Reporting +0.24 without the interval, or without Arm D, would be reporting a
number the data does not support.**

The one place Arm A does clearly win is **drawdown**: −17.6% against −33.4% for always invested,
giving a Calmar of 0.260 against 0.186. That is a secondary outcome, reported because it is real,
and it is not what the study was powered to test.

![Equity curves](results/figures/equity_curves.png)

---

## Is it detecting regimes, or fitting noise?

Regimes, on the evidence. This was the pre-registered falsification test (section 10): a model
that flips state every few days is fitting noise and no strategy overlay rescues it.

Mean fitted transition matrix across all 332 refits:

|  | to state 0 | to state 1 | Expected duration |
|---|---|---|---|
| **from state 0** (calm) | 0.9911 | 0.0089 | **114.2 days** |
| **from state 1** (turbulent) | 0.0125 | 0.9875 | **83.6 days** |

The shortest expected duration in *any* of the 332 refits is **64.7 days**. Nothing here is
flipping every three days.

The states are also economically legible, and the ordering is the pre-registered one — state 0
is always the calmer:

| State | Mean realised vol | Conditional return vol (ann.) | Mean momentum | Time in state |
|---|---|---|---|---|
| 0 — calm | 10.7% | 10.9% | +4.01% | 56.9% |
| 1 — turbulent | 23.7% | 25.5% | −0.01% | 43.1% |

![Regime overlay](results/figures/regime_overlay.png)

The shaded periods are 2000–2003, 2008–2009, 2011, 2015–2016, 2018, 2020 and 2022. The model
was never told what those years were.

The geometry is also stable across refits, which is what makes the ordering rule meaningful:
the two states' fitted volatility means never cross in any of the 332 fits, so the rule is
sorting on a genuinely separated distinction rather than on a boundary that wanders.

![Regime stability across refits](results/figures/regime_stability.png)

---

## Why pre-specifying K mattered

This is the most instructive result in the repository, and it is only visible because the
number of states was fixed before anything was fitted.

`PREREGISTRATION.md` §4 fixed **K = 2** a priori, on the economic grounds that the hypothesis
under test is calm-versus-turbulent and two states is the minimal model expressing it. K = 3
was pre-registered as a sensitivity; K = 4 was added in the revision pass to show the *shape*
of the dependence rather than a single alternative. The sweep is in
[line 2 of the answer above](#2-the-result-reverses-when-the-model-is-asked-for-more-states);
this section is about what it means.

**The mechanism** is visible in the shortest-duration column of that table. More states means
shorter fitted regimes — 64.7 days at K = 2, 28.5 at K = 3, 18.8 at K = 4 — so the strategy
switches more often, pays more in costs, and captures less of each move. Arm A's own Sharpe
collapses from 0.552 to 0.182 across the same range. The three-state model is not pathological;
it simply cuts the same series more finely than the data can support.

### The counterfactual

Suppose K had been chosen the way it usually is — by fitting several values and keeping the one
that performed best.

**K = 2 would have won.** It gives the highest Sharpe and the largest, most nearly significant
Δ of the three. The reported number would have been +0.236 with p = 0.059, *exactly the number
reported here* — and it would have been worthless, because it would have been the maximum of
three draws presented as a single pre-specified estimate. The reader would have had no way to
know the number was conditional on a choice made after seeing it, and no way to see that two
of the three alternatives give nothing.

Because K was fixed in advance, the same +0.236 means something quite different: it is one
pre-specified estimate, and the K = 3 and K = 4 columns are honest evidence about how fragile
it is. **Identical number, entirely different evidential status.** That difference is the whole
argument for pre-registration, and this table is the cleanest demonstration of it in the study.

It also means the headline should be read with the fragility attached: the result holds at a
state count chosen on economic grounds, and does not survive asking the model for more states.

---

## What look-ahead would have bought you

The single easiest way to fake this project is to call `hmmlearn`'s `predict` on the full
series. That is Viterbi decoding, which conditions on the *entire* sequence including the
future. `predict_proba` is the smoothed posterior and has the same problem. **Neither drives
any position in this repository.** The forward recursion is [implemented
explicitly](src/regimes/model.py) so it can be tested rather than trusted.

| Inference | Uses | Net Sharpe | Terminal wealth |
|---|---|---|---|
| **Filtered** (causal) | data through *t* only | **+0.552** | 3.4× |
| Smoothed | the whole block, incl. future | +0.616 | 3.9× |
| Viterbi | the whole block, incl. future | +0.640 | 4.2× |

The look-ahead premium is **+0.065 Sharpe** (CI [−0.028, +0.156]) for smoothing — modest, and
not significant. That is good news for the credibility of the filtered number: the headline is
not a look-ahead artefact hiding behind a causal label. Filtered and smoothed disagree on the
state label on **3.3%** of days.

![Look-ahead diagnostic](results/figures/lookahead_diagnostic.png)

---

## Why the interval is what it is

### The effective sample is 125 events, not 6,965 days

The out-of-sample period contains **6,965 trading days**, and quoting that number as the
sample size would flatter this study badly. Everything the model asserts about
regime-conditional performance rests on how many times the series actually *changed state*.

| | |
|---|---|
| Out-of-sample days | 6,965 |
| **Realised regime switches (causal filtered label)** | **125** |
| Complete regime cycles | ~62 |
| One switch per | 56 trading days |
| Switches implied by the fitted transition matrix | 70.4 |

So the inference rests on **tens of events, not thousands of observations**. The realised count
(125) exceeds the count implied by the fitted persistence (70.4) because the MAP label makes
brief excursions that the fitted transition matrix does not anticipate — which is itself worth
knowing, and is why both are reported.

This is the direct explanation for the width of the primary interval. A 0.49-wide confidence
interval on a Sharpe difference looks disappointing against 27.6 years of daily data; against
62 regime cycles it is exactly what should be expected. It is also why the bootstrap is
**blocked**: treating 6,965 serially dependent days as independent observations would produce
an interval that is narrow and wrong.

### The power arithmetic

Two further facts, both registered in advance.

**The paired design is the only reason this study can say anything.** Arms A and B have a net
return correlation of 0.784. If they were independent, the standard error on the Sharpe
difference would be 0.255; the paired bootstrap gives **0.124**. Pairing shrinks it by a factor
of **2.06**. An unpaired comparison would have produced an interval roughly twice as wide and
no discernible result at all.

**It is still not enough.** The pre-registration fixed the threshold in advance: detecting
Δ = 0.2 at 80% power needs a standard error ≤ 0.071. The realised standard error is 0.124 —
still 1.7× too large. The realised interval does not span ±0.2 (its lower bound is −0.005), so
the study does not meet its own pre-registered definition of "underpowered", but the interval
is 0.49 wide and that width is the honest summary of what 27.6 years of one instrument can
resolve.

![Bootstrap distribution](results/figures/bootstrap_primary.png)

---

## Things worth knowing that did not go in the headline

**The label permutation problem is real, not theoretical.** HMM states are identified only up
to permutation. Across the 332 refits, `hmmlearn`'s raw state 0 was the calm state 282 times
and the *turbulent* state the other **50 times**. Without the pre-registered ordering rule
(section 4.1), roughly one refit in seven would have contributed an inverted regime label and
the concatenated series would have been substantially noise.

**EM local optima are real too.** Across 10 restarts within a single fold, the spread in
training log-likelihood averages **22.9** and reaches **309.1** at worst. `hmmlearn` defaults
to a *single* fit. A single fit here lands on an arbitrary point of the likelihood surface.

**One of the four pre-registered features is inert.** The 60-day lag-1 autocorrelation
separates the two states by **0.030** in fitted mean — against its own 95% sampling band of
**±0.253** under the null of no autocorrelation. It carries no information at this window
length. This was predicted in the pre-registration before fitting anything, and it is reported
rather than quietly dropped, because dropping it after seeing the fit is exactly the
specification search a pre-registration exists to prevent.

**Costs are not driving anything.** Arm A's total cost over 27.6 years is 0.17% per year at
2 bp per unit turnover (8.4 turns per year). Even at 10 bp the conclusion does not change —
see the sensitivity table.

**All 332 folds converged.** No fold needed the degenerate-covariance fallback. One fold of
332 logged a single non-monotone EM step — a log-likelihood decrease of 1.294406501983758e-06
against a log-likelihood of order 1e4, so a *relative* change around 1e-10. That is
floating-point error in the E-step accumulation, not a failure to converge. It is counted
rather than printed (D-33), because a warning nobody quantifies is either ignored or
misread.

---

## Does the Gaussian emission assumption hold? No, and here is by how much

`LIMITATIONS.md` always noted that a Gaussian HMM misspecifies fat-tailed returns. A caveat
that is never measured is just a disclaimer, so it is measured here.

If the emissions were correctly specified, the **whitened residual** — `L_k⁻¹(x − μ_k)` for an
observation the causal filter assigned to state *k* — would have independent standard normal
components and zero excess kurtosis. Computed out of sample, each fold's rows whitened by that
fold's own parameters:

| | Excess kurtosis |
|---|---|
| Raw daily return | **10.834** |
| Whitened residual, return feature | **3.777** |
| *Absorbed by the two-state structure* | *7.057 — **65.1%** of the raw excess* |

So the state structure does real work: two states absorb about two thirds of the fat tail. But
**3.777 remains**, and the assumption is visibly violated. Where the misspecification lives is
the informative part:

| Whitened residual | Excess kurtosis | Skewness |
|---|---|---|
| `log_return` — state 0 (calm) | +0.916 | — |
| `log_return` — state 1 (turbulent) | **+6.155** | — |
| `realised_vol` (pooled) | **+11.690** | +2.288 |
| `autocorr_1` (pooled) | +0.119 | +0.083 |
| `momentum` (pooled) | +0.297 | +0.143 |

The turbulent state carries almost all of the residual non-normality, exactly as theory
predicts: a single Gaussian cannot represent a leptokurtic conditional distribution, so the
model expresses outliers as state *transitions* instead. And `realised_vol` is the worst-fitting
feature by a wide margin — unsurprising for a right-skewed, non-negative quantity being modelled
as Gaussian.

**A note on testing this formally.** With 6,965 observations a Jarque-Bera test rejects
normality on deviations far too small to matter; its p-value here describes the sample size,
not the severity. The excess kurtosis is the effect size and is the number to read. The test
statistics are in `summary.json` for completeness and are deliberately not the headline.

### Does it matter? The mixture-emission robustness check

The objection this measurement raises is concrete: if a single Gaussian cannot hold a fat tail
*within* a state, the model has to express outliers as state *transitions*, which would inflate
the apparent evidence for regime structure. So the specification was refitted with **Gaussian
mixture emissions**, two components per state, which can absorb the tail inside a state.

| | Sharpe A | Δ (A − B) | 95% CI | p |
|---|---|---|---|---|
| Gaussian *(pre-registered)* | 0.552 | +0.236 | [−0.005, +0.482] | 0.059 |
| **2-component mixture** | 0.523 | **+0.207** | [−0.017, +0.441] | 0.073 |

**The conclusion survives, and so does its inconclusiveness.** Δ moves from +0.236 to +0.207,
the interval still contains zero, and the fitted persistence is essentially unchanged (expected
durations 109.0 and 90.8 days against 114.2 and 83.6). Arm A's position against the
persistence-matched null is also essentially unchanged, at the 75.0th percentile against 80.5th.

So the headline is **not** an artefact of the Gaussian assumption. That is a real robustness
result and it goes both ways: the fat-tail objection does not rescue the study either.

One caution against a natural misreading: the mixture's whitened-residual kurtosis is *higher*
(4.432 against 3.777), and this does **not** mean it fits worse. The whitening uses each state's
first two moments, so for a mixture it collapses a deliberately non-Gaussian density to a single
Gaussian — a well-fitting mixture leaves a leptokurtic residual by construction. For the mixture
the meaningful output is its effect on the endpoint, above, not that statistic.

---

## Sensitivities

**Nine of the eleven variations below were named in
[`PREREGISTRATION.md`](PREREGISTRATION.md) §9 before any result was seen. Two were not.**
That distinction matters and is marked in the table:

* **PRE-SPECIFIED** — written into the frozen specification before the first download.
* **DATA-DEPENDENT** — added during the revision pass, *after* the primary result was known.
  `K = 4` (D-30) and `mixture emissions` (D-32) are in this category. Both were added to probe
  a weakness the first pass had already revealed, which is a legitimate reason and also exactly
  the kind of choice that must be disclosed rather than folded silently into the original
  design. Full reasoning in [`DECISIONS.md`](DECISIONS.md).

**None of them can change the headline**, which is fixed at the primary endpoint under the
primary specification. A sensitivity that overturns it is evidence of fragility, reported as
such — and one does.

| Sensitivity | Tag | Sharpe A | Sharpe B | Δ (A − B) | 95% CI | p | Crosses 5%? |
|---|---|---|---|---|---|---|---|
| **primary** | *pre-specified* | **0.552** | **0.316** | **+0.236** | [−0.005, +0.482] | 0.059 | no |
| K = 3 states | pre-specified | 0.349 | 0.316 | **+0.033** | [−0.220, +0.285] | 0.794 | no |
| **K = 4 states** | **data-dependent** | 0.182 | 0.316 | **−0.134** | [−0.426, +0.165] | 0.372 | no |
| Diagonal covariance | pre-specified | 0.539 | 0.316 | +0.223 | [−0.007, +0.457] | 0.060 | no |
| Rolling 1260d window | pre-specified | 0.478 | 0.316 | +0.162 | [−0.056, +0.380] | 0.145 | no |
| Costs 0 bp | pre-specified | 0.571 | 0.346 | +0.225 | [−0.017, +0.471] | 0.072 | no |
| Costs 5 bp | pre-specified | 0.523 | 0.270 | +0.253 | [+0.012, +0.502] | 0.043 | yes |
| Costs 10 bp | pre-specified | 0.476 | 0.195 | +0.281 | [+0.038, +0.531] | 0.026 | yes |
| No implementation lag | pre-specified | 0.590 | 0.275 | +0.315 | [+0.066, +0.567] | 0.013 | yes |
| Extended feature set | pre-specified | 0.575 | 0.316 | +0.260 | [+0.006, +0.514] | 0.045 | yes |
| Refit every 63 days | pre-specified | 0.507 | 0.316 | +0.191 | [−0.049, +0.436] | 0.119 | no |
| **Mixture emissions** | **data-dependent** | 0.523 | 0.316 | **+0.207** | [−0.017, +0.441] | 0.073 | no |

**Ten of eleven share the primary's sign; K = 4 does not.** Four of eleven cross the 5%
threshold. **That is not evidence for the hypothesis.** With eleven comparisons, some crossing
by chance is expected, which is exactly why the pre-registration fixed *one* primary endpoint in
advance and why the headline stays inconclusive. No multiplicity correction is applied to the
primary endpoint because it is the only pre-registered test; these are fragility checks, not
additional tests of the hypothesis.

Four things in that table are worth reading properly.

**K = 4 turns the effect negative**, and K = 3 nearly erases it. This is the study's most
important fragility and it is line 2 of the answer at the top, with the counterfactual spelled
out in [Why pre-specifying K mattered](#why-pre-specifying-k-mattered).

**The mixture-emission variant does not rescue the result.** Refitting with two Gaussian
components per state — which *can* hold a fat tail inside a state, unlike the pre-registered
single Gaussian — moves Δ from +0.236 to +0.207 with the interval still containing zero. So the
conclusion is not an artefact of the Gaussian assumption, and relaxing that assumption does not
save it either. Detail in
[Does the Gaussian emission assumption hold?](#does-the-gaussian-emission-assumption-hold-no-and-here-is-by-how-much).

**Higher costs *widen* the gap, which is not a point in the HMM's favour.** Arm B turns over
13.2 times a year against Arm A's 8.4 — a factor of 1.57 — so raising the cost rate penalises
the volatility filter harder than the HMM. The effect is about Arm B's cost sensitivity, not the
HMM's information. The directional consequence is worth stating: **the pre-registered 2 bp is
the cost assumption least favourable to the HMM among those tested**, so the headline is
conservative rather than flattering.

**The conservative execution lag costs real performance.** Trading at the close the signal was
computed from — the common academic convention, which this study deliberately rejects — moves Δ
to +0.315 (p = 0.013). A version of this project using the ordinary convention would have
reported a significant result. It would also have been assuming an execution that is not
available.

---

## Reproducing this

```bash
make setup   # venv + install
make data    # the ONLY target that touches the network
make all     # verify the cache, then reproduce every number and figure above
```

Everything except `make data` is a pure function of the cached panel. The exact download
behind the published numbers:

| | |
|---|---|
| Ticker | SPY, adjusted close |
| Rows | 8,288 (1993-01-29 → 2025-12-31) |
| Downloaded | 2026-08-08T23:57:14Z, yfinance 1.5.2 |
| SHA-256 | `c1f8d99858384119671c7c2764a2f6ac3a2f6e303e702c89d6f63a96157087cc` |

Yahoo revises history without notice. `make verify` recomputes that hash and **fails loudly**
if the data underneath the published results has moved. Do not compare a rerun's numbers to
the ones above until any mismatch is explained.

### What reproducibility is actually guaranteed

"Fully reproducible" is not a claim, it is a slogan. Here is the precise one, and the limit
that was found by testing for it rather than assuming it.

**Guaranteed.** On the stack below, with thread counts pinned, `regimes run` is **bit-identical
across repeated runs within a process**, and **every value in `summary.json` was reproduced
exactly on an independent rerun** — zero differing keys across the whole record, including all
332 folds' fitted parameters and the 10,000-replicate bootstrap. Seed 20260809 throughout.

**Not guaranteed: exact bit-identity across processes.** `--jobs 1` and `--jobs 8` agree to
about **1e-11**, not exactly. The cause is specific: on Apple Accelerate — the BLAS numpy binds
to on this platform — reduction order depends on runtime decisions made per process, so a
joblib worker and the parent can sum the same floats in a different order. Pinning
`OMP_NUM_THREADS` and friends before numpy loads (D-27) fixes the *within*-process case and
does not fix this one. A test asserts the residual difference cannot move a reported Sharpe
(agreement to 1e-12 on the output, against a tolerance of 1e-8 on the intermediates).

**The stack the guarantee is against:** CPython 3.14.0, macOS/arm64, numpy 2.5.1, scipy 1.18.0,
pandas 3.0.5, scikit-learn 1.9.0, hmmlearn 0.3.3 built from sdist (no cp314 wheel exists).
Exact pins in [`requirements.lock`](requirements.lock). On a different BLAS the last few digits
may differ; the reported figures are quoted to three or four decimals precisely because that is
where the guarantee is solid.

Most repositories claim reproducibility without testing it. This one tested it, found a real
defect at ~1e-12, fixed what could be fixed, and states what could not.

**2026 data is reserved and was never downloaded.** The data layer raises if any row falls on
or after 2026-01-01. It is the only genuinely untouched data available for a future check.

---

## The test suite

```bash
make test
```

The tests are the argument. Each no-look-ahead test is paired with a **power check** asserting
that the perturbation changed something downstream — an assertion that "nothing moved" is
worthless if it would also pass on an empty array.

| Test | What it establishes |
|---|---|
| `test_lookahead.py` | Perturbing observation *j* leaves every filtered posterior before *j* **bit-identical** — and the smoothed one demonstrably *does* move, so the distinction is real |
| `test_lookahead.py` | The same property end-to-end on the walk-forward; training slices never overlap their own out-of-sample block; OOS blocks tile the sample exactly once |
| `test_lookahead.py` | The scaler's statistics match the training fold and **do not** match the full sample |
| `test_model.py` | State ordering holds in **every** refit; the permutation is applied consistently to means, covariances *and both axes* of the transition matrix |
| `test_model.py` | The hand-written emissions, smoothed posterior, Viterbi path and log-likelihood all match `hmmlearn` to ~1e-10 |
| `test_model.py` | Filtering a prefix equals filtering the whole series and truncating — the property the walk-forward construction relies on |
| `test_strategy.py` | Turnover × cost reconciles gross to net exactly; all three arms trade identical dates at identical gross exposure; the execution lag is verified against a synthetic step signal |
| `test_stats.py` | The bootstrap's realised block length matches its configuration; the resample is **paired** (two identical arms give exactly zero in every replicate); coverage is close to nominal |
| `test_reproducibility.py` | Fixed seed reproduces bit-identically; a different seed does not; parallel and serial agree; parallelism cannot move a reported Sharpe |
| `test_null_models.py` | Arm D's fast path is asserted against `strategy.build_arm` on the same state paths, so the control is like-for-like **by test**; the simulated chain's realised switch rate and occupancy match its transition matrix |
| `test_diagnostics.py` | The residual whitening is calibrated against data drawn from a known Gaussian (excess kurtosis ≈ 0) and shown to have power against a t-distribution; mixture emissions match `hmmlearn` and stay causal |
| `test_readme_matches_results.py` | **Every number quoted in this README is re-derived from `summary.json`** — including the K sweep, the null arm and the emission diagnostics. Prose cannot drift from data |
| `test_integrity.py` | The config matches the values written in the pre-registration — and **git history proves the pre-registration was committed before the data layer** |

---

## Method, in one page

| | |
|---|---|
| **Data** | SPY daily adjusted close, 1993-01-29 → 2025-12-31, content-addressed cache with a SHA-256 manifest |
| **Features** | log return; 20d annualised realised vol; 60d lag-1 autocorrelation; 60d momentum. All trailing windows ending at *t* |
| **Model** | `GaussianHMM`, **K = 2 fixed a priori**, full covariance, 10 EM restarts, best training log-likelihood retained |
| **State identity** | Relabelled by ascending fitted state mean of realised vol — a rule fixed before any result |
| **Validation** | Expanding window, ≥1260 training days, refit every 21 days, 332 refits |
| **Inference** | Filtered (forward recursion only) drives the strategy. Smoothed and Viterbi are computed as a look-ahead diagnostic and drive nothing |
| **Sizing** | 10% annualised volatility target, leverage capped at 1.5, identical across all arms |
| **Execution** | Signal at close *t* → position at close *t+1* → earns *t+1→t+2*. Two-day lag, one day more conservative than the usual convention |
| **Costs** | 2 bp per unit one-way turnover |
| **Endpoint** | Δ net Sharpe (A − B), paired stationary bootstrap, 10,000 replicates, block 21 |
| **Controls** | Arm D: 1,000 information-free draws matched to the fitted persistence; K = 2/3/4 sweep; Gaussian-mixture emissions |

### Repository

```
PREREGISTRATION.md      frozen before the first download; git history proves it
DECISIONS.md            every choice, tagged PRE-SPECIFIED / DATA-DEPENDENT / EXPLORATORY
LIMITATIONS.md          what this cannot tell you
src/regimes/
  config.py             the specification as frozen dataclasses
  data.py               download, content-addressed cache, holdout enforcement
  features.py           the four features; all backward-looking by construction
  model.py              multi-restart EM, the permutation rule, filtered/smoothed/Viterbi
  walkforward.py        expanding-window refits, per-fold audit trail
  strategy.py           the three arms, sizing, execution lag, costs
  null_models.py        Arm D: the persistence-matched, information-free control
  diagnostics.py        whitened-residual normality; does the Gaussian assumption hold?
  stats.py              paired stationary bootstrap
  report.py             figures and tables
results/primary/
  summary.json          the canonical record. Every number above comes from here
  walkforward_folds.json  fitted parameters for all 332 refits
  k_sweep.json          the state-count fragility table
  mixture_emissions.json  the fat-tail robustness check
scripts/
  k_sweep.py            reproduces the K = 2/3/4 sweep and its figure
  mixture_emissions.py  reproduces the mixture-emission robustness check
```

---

## A second study reaches the same conclusion by a different route

This is not the first time this question has come out this way here. **`trend-following-01`** is
a separate pre-registered study by the same author — different signal (a 20/100 EWMA crossover),
different universe (eight instruments across equities, crypto, gold and bonds), different
endpoint, different failure modes. Its primary hypothesis was also not supported.

Its most useful result is an **attribution**. Adding a third arm — the strategy's own sizing
pipeline driven by permanently long signs, at *identical gross exposure on every live day* —
splits the endpoint exactly into a sizing effect and a timing effect, as an arithmetic identity
rather than a test:

```
sizing_effect = SR(always-long) − SR(benchmark)     both permanently long, differ in weighting
timing_effect = SR(strategy)    − SR(always-long)   identical sizing, differ in signs only
```

**The timing component was negative in every universe tested, and the sizing component positive
in every universe tested.** Its signal-free always-long arm scored +0.5857.

That is the same shape as line 3 of the answer here: neither timing arm beat always-invested at matched
risk, and the arm that does no timing at all had the highest Sharpe. Two independent designs —
one asking whether a trend signal adds value over always-long at matched exposure, the other
whether a regime signal adds value over always-invested at matched risk — arrive at the same
place. **What survives in both is the sizing and risk-management machinery; what fails in both
is the decision about when to be in the market.**

Two consistent nulls from independent designs is a stronger statement than either alone. It is
a research position, not two disappointments. It is also still only two studies, on overlapping
US-equity-heavy data, over an era in which staying invested was an unusually good idea — which
is exactly the kind of common-cause explanation the convergence cannot rule out.

---

## Read next

- **[PREREGISTRATION.md](PREREGISTRATION.md)** — the frozen specification, including what would
  falsify the hypothesis. Written before the data was touched.
- **[DECISIONS.md](DECISIONS.md)** — every choice and when it was made. One genuine gap in the
  pre-registration (the treatment of cash) is disclosed there rather than quietly resolved.
- **[LIMITATIONS.md](LIMITATIONS.md)** — single asset, single period, EM local optima, Gaussian
  emissions against fat tails, the fact that the effective sample is ~125 regime transitions
  rather than 6,965 days, and the sharpest one: the study cannot show that what the model found
  is regime *information* rather than slow switching.

---

## License

MIT — see [LICENSE](LICENSE). © 2026 Arvind Thandi.
