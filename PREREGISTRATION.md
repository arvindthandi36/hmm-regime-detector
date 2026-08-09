# Pre-Registration

**Study:** Does a Gaussian Hidden Markov Model detect equity market regimes that a
rolling realised-volatility threshold does not already capture?

**Author:** Arvind Thandi
**Status:** FROZEN. Written and committed before the first `yfinance` download.
**Verification:** the commit that adds this file precedes, in `git log`, every commit that
touches `data/` or `src/regimes/data.py`. If that ordering does not hold in the published
history, this document is worthless and should be treated as such.

Any deviation from what follows is recorded in [`DECISIONS.md`](DECISIONS.md), tagged
`DATA-DEPENDENT`, with the reason and the date. Deviations are not errors; undisclosed
deviations are.

---

## 1. Hypothesis

**H1 (primary).** A two-state Gaussian HMM, fitted walk-forward and used with *filtered*
(causal) state inference, produces a regime-conditional equity position whose net Sharpe
ratio exceeds that of a naive trailing-volatility filter over the same dates, at the same
target risk, under the same costs.

**H0.** It does not. The HMM's states are a re-encoding of realised volatility, and
conditioning on them adds nothing beyond a rolling median threshold.

H0 is the expected outcome. A two-state Gaussian HMM fitted to features dominated by
realised volatility will separate high-variance from low-variance days almost by
construction. The study is designed to detect whether anything *else* is there. A null
result is the modal result and is reported as the headline if it obtains.

---

## 2. Data

| Item | Value |
|---|---|
| Instrument | `SPY` (SPDR S&P 500 ETF Trust) |
| Source | Yahoo Finance via `yfinance` |
| Frequency | Daily |
| Study period | 1993-01-29 (SPY inception) to 2025-12-31 inclusive |
| Reserved holdout | 2026-01-01 onward: **not downloaded, not analysed** |
| Price series | **Adjusted close** (split- and dividend-adjusted), used for every return |
| Fallback | none. If the download fails the study does not run on a substitute instrument. |

**Adjusted vs raw.** All returns use the adjusted close, so the return series is a
total-return series. Realised volatility, momentum and autocorrelation are all computed
from that same series. Raw OHLC is used only for the optional high–low range feature
(§3, not in the primary set). This is stated because mixing adjusted and raw prices in one
return series is a common and silent source of spurious jumps on ex-dividend dates.

**Reserved holdout.** The data layer raises if the cached panel contains any row dated
2026-01-01 or later. This is a structural guarantee that the last eight months of available
history remain untouched, so a genuinely out-of-sample check remains possible after
publication. It is not analysed in this study and no result in this repository depends on it.

**Caching.** Raw downloads are written to a content-addressed cache keyed by
`(ticker, start, end, source)`, alongside a manifest recording the SHA-256 of the raw frame,
the download timestamp and the row count. Yahoo revises history; the manifest makes drift
visible instead of silent.

---

## 3. Features

Four features, computed from the adjusted close only. The feature vector for day *t* uses
information available at the **close of day t** and no later.

| # | Feature | Definition | Window | Rationale |
|---|---|---|---|---|
| 0 | `log_return` | `log(C_t / C_{t-1})` | 1 | the state variable of interest |
| 1 | `realised_vol` | annualised sd of `log_return` | 20 | the primary regime observable |
| 2 | `autocorr_1` | lag-1 autocorrelation of `log_return` | 60 | mean reversion vs trending |
| 3 | `momentum` | `log(C_t / C_{t-60})` | 60 | directional state |

Annualisation uses √252.

**On feature 2.** A lag-1 autocorrelation estimated from 60 observations has, under the null
of no autocorrelation, a standard error of approximately 1/√60 = **0.129**. A 95% band is
therefore roughly **±0.253**. Any estimate smaller than that in absolute value is
indistinguishable from zero. The 60-day window is chosen as the shortest window whose
sampling error is under 0.13 — shorter windows make this feature almost pure noise, and
longer windows stop responding within a regime. It is retained in the primary feature set
because the pre-registration commits to it, not because it is expected to carry signal. If
the fitted state means for this feature differ by less than 0.253 across states, that is
reported as evidence the feature is inert.

**Optional / not in the primary set.** High–low range and volume z-score are implemented and
available behind a config flag, and are used only in the pre-specified sensitivity analysis
of §9. The primary result uses features 0–3 exactly.

**Warm-up.** The longest window is 60 days, so the feature panel begins 60 trading days
after the first price. No feature is forward-filled or back-filled.

---

## 4. Model

| Item | Value |
|---|---|
| Class | `hmmlearn.hmm.GaussianHMM` |
| Number of states K | **2**, fixed a priori |
| Covariance type | **full**, fixed a priori |
| Initialisations | 10 random restarts per fit, best training log-likelihood retained |
| Seed | 20260809, fixed |
| EM iterations | 200 max, tolerance 1e-4 |
| Standardisation | z-score, mean and sd from the **training fold only** |

**Why K = 2, chosen before seeing any result.** The economic claim under test is the
oldest one in the literature: markets alternate between a calm state and a turbulent state.
Two states is the minimal model that expresses it, and it is the model whose failure mode is
most legible — if a two-state fit is simply relabelling realised volatility, the comparison
against Arm B will show it. Selecting K by which value produced the best Sharpe is the
single most common way this project produces a fake result, and it is prohibited here.

BIC is computed on each training fold and **logged as a diagnostic only**. It is never used
to select K, and no validation or out-of-sample data enters it. K = 3 is run as a
pre-specified sensitivity (§9) and reported, but the headline number is K = 2 regardless of
which does better.

**Parameter count.** With K = 2 and d = 4 under full covariance:

```
means        K·d            = 2·4        =  8
covariances  K·d(d+1)/2     = 2·10       = 20
transitions  K·(K−1)        = 2·1        =  2
initial      K−1            = 1          =  1
                                   total = 31
```

The minimum training window of 1260 observations gives ≈ **40.6 observations per
parameter**. For K = 3 the count is 50 and the ratio falls to ≈ 25.2.

**Why full covariance.** The economically meaningful content of a "turbulent" state is not
only that variance is high but that returns and volatility are negatively correlated within
it — the leverage effect. A diagonal covariance cannot represent that. Diagonal is run as a
pre-specified sensitivity.

**Why 10 restarts.** EM converges to local optima and hmmlearn's default is a single fit
from one initialisation. A single fit is not reproducible in spirit even with a fixed seed,
because the result is an arbitrary point on the likelihood surface. Ten restarts with the
best-likelihood retained is declared here so that it cannot later be tuned.

### 4.1 State identification (the permutation rule)

HMM states are identified only up to permutation: state 0 in one fold has no relation to
state 0 in the next. Without a fixed alignment rule the concatenated regime series is noise.

**Rule, fixed in advance:** after each fit, states are relabelled in **ascending order of the
fitted state mean of feature 1 (`realised_vol`)**. State 0 is the lowest-volatility state;
state K−1 is the highest. Means, covariances, the transition matrix and the initial
distribution are all permuted consistently.

The state *mean* of an observed volatility feature is used rather than the fitted conditional
*variance* of the return feature, because a mean parameter is estimated with materially lower
sampling variance than a covariance parameter and therefore gives a more stable ordering
across refits. Both orderings are monotone in the same quantity in the typical case; where
they disagree the disagreement is logged.

### 4.2 Filtered vs smoothed inference

This distinction determines whether the result is real.

- **Filtered** — `P(s_t = k | x_1 … x_t)`. Forward recursion only. Uses no information after
  *t*. **This is what the strategy trades on.**
- **Smoothed** — `P(s_t = k | x_1 … x_T)`. Forward–backward. Uses the whole block, including
  days after *t*.
- **Viterbi** — the MAP state path over the whole sequence. Also uses the whole sequence.

`hmmlearn`'s `predict` is Viterbi and `predict_proba` is smoothed. Both look ahead. Neither
drives any position in this study. The forward recursion is implemented explicitly in this
repository, in log space, so that it can be tested rather than trusted.

Smoothed and Viterbi results are computed and reported **as a look-ahead diagnostic**. The
gap between the smoothed and filtered strategies is a direct measure of how much of a
naively-built version of this project's performance would not have existed live. It is
reported in the README whether it is flattering or not.

Within the walk-forward, the filter for fold *f* is initialised at the start of that fold's
training window and run forward through the out-of-sample block, so the state belief entering
the out-of-sample period is properly burned in. At every index the recursion has used only
observations up to and including that index.

---

## 5. Walk-forward validation

| Item | Value |
|---|---|
| Scheme | **Expanding** window |
| Minimum training length | 1260 trading days (≈ 5 years) |
| Refit cadence | every **21** trading days |
| Out-of-sample block | the 21 trading days following each refit |
| Inference | fold *f*'s model, filtered, on the block after fold *f*'s training data |

Expanding rather than rolling: regime transitions are rare events, and a rolling window
discards exactly the transitions the model needs to estimate the off-diagonal of the
transition matrix. This costs adaptivity, which is a real disadvantage and is recorded in
[`LIMITATIONS.md`](LIMITATIONS.md). A rolling window is a pre-specified sensitivity.

The refit cadence of 21 days (approximately one month) is fixed here, before any result, and
is not tuned afterwards.

Out-of-sample labels from every block are concatenated into one continuous series.
**Every performance number in the README is computed from that series and from nothing
else.** No in-sample fitted period contributes to any reported statistic.

---

## 6. Arms

Three arms, on identical dates, at identical target risk, under identical costs.

| Arm | Signal | Question |
|---|---|---|
| **A — HMM** | invest when filtered `P(state 0) ≥ 0.5` | does the model work? |
| **B — Volatility filter** | invest when 20-day realised vol ≤ its own trailing 252-day median | does the HMM beat two lines of code? |
| **C — Always invested** | invest always | does timing add anything at all? |

All three produce a binary in/out signal, so that Arm A cannot win on the shape of its
position function rather than on its information. Buy-and-hold SPY without volatility
targeting is reported as an unmatched reference row, clearly labelled as such.

**Arm B is the point of the study.** If Arm A does not beat Arm B, the conclusion is that the
HMM adds no information beyond realised volatility, and that conclusion goes in the README's
first paragraph at the same size as everything else.

Arm B's median is trailing and includes day *t*, so it is known at the close of *t*, exactly
like Arm A's filtered posterior.

---

## 7. Position sizing, execution and costs

**Volatility targeting.** Every arm's position is scaled by the same factor

```
scalar_t = clip( target_vol / realised_vol_t , 0 , 1.5 )
```

with `target_vol` = 10% annualised and `realised_vol_t` the same 20-day trailing estimate
used as feature 1. Arms are therefore compared at matched ex-ante risk rather than matched
notional. The 1.5 leverage cap is pre-specified to stop the calm-period sizing running away;
it binds identically for all three arms.

**Execution.** The signal for day *t* is computed from data through the close of *t*. The
position is established at the close of *t+1* and earns the return from *t+1* to *t+2*.
In code this is a shift of **two** trading days.

This is deliberately one day more conservative than the common academic convention (signal at
close *t*, earns *t → t+1*), which assumes you trade at the very close you computed the signal
from. The zero-implementation-lag variant is reported as a pre-specified sensitivity so the
cost of the lag is visible.

**Costs.** 2 basis points per unit of one-way turnover, applied to `|Δposition|`. Round-trip
cost is therefore 4 bp. SPY's quoted spread is typically well under 1 bp, so 2 bp one-way is
a conservative all-in assumption for a liquid ETF at moderate size. Turnover is reported so
the reader can judge whether the assumption is plausible for themselves. Costs of 0, 5 and
10 bp are reported as sensitivities.

---

## 8. Primary endpoint

**One** primary endpoint:

> **Δ = annualised net Sharpe(Arm A) − annualised net Sharpe(Arm B)**, computed on the
> concatenated out-of-sample series, over dates where all arms trade.

**Interval.** A **paired stationary bootstrap** (Politis–Romano), 10,000 replicates, expected
block length 21 days, seed 20260809. Each replicate resamples *dates* once and applies the
same resampled index to both arms, preserving the cross-arm pairing and the serial dependence
within each arm. Reported as a 95% percentile interval plus a two-sided bootstrap p-value for
H0: Δ = 0.

A point estimate without an interval is not a result and none is reported without one.

**Decision rule, fixed in advance.**

- CI excludes 0 and Δ > 0 → H1 supported for this instrument and period.
- CI excludes 0 and Δ < 0 → the HMM is *worse* than the volatility filter. Reported as such.
- CI includes 0 → **inconclusive**, reported as inconclusive, not as "promising".

**Power, acknowledged in advance.** The out-of-sample period is roughly 28 years, about 7,000
trading days. For an unpaired comparison the standard error of a single annualised Sharpe at
SR = 0.5 over 28 years is approximately √((1 + 0.5·0.5²)/28) ≈ **0.200**. Detecting Δ = 0.2
with 80% power at two-sided α = 0.05 requires SE(Δ) ≤ 0.2 / 2.802 ≈ **0.071**, which is far
below that. The paired design is the only reason this study has any power at all: Arms A and
B are highly correlated, so the variance of the *difference* is much smaller than the variance
of either Sharpe. How much smaller is an empirical fact not known before running.

It is registered here, in advance, that **if the realised 95% CI on Δ spans ±0.2, the study is
declared underpowered to detect an economically meaningful difference**, and that statement
appears in the README regardless of where the point estimate falls.

**Secondary outcomes** (reported, never used to select the headline): annualised return,
annualised volatility, max drawdown, Calmar, hit rate, turnover, time invested, fitted
transition matrix, implied expected state durations, and the filtered-vs-smoothed gap.

---

## 9. Pre-specified sensitivities

Run and reported; none of them can change the headline, which is fixed at the §8 primary
endpoint under the §2–§7 specification.

1. K = 3 instead of 2
2. Diagonal instead of full covariance
3. Rolling 1260-day window instead of expanding
4. Costs at 0, 5, 10 bp
5. Zero implementation lag (shift 1 instead of 2)
6. Extended feature set including high–low range and volume z-score
7. Smoothed and Viterbi inference (the look-ahead diagnostic of §4.2)
8. Refit cadence of 63 days

A sensitivity that overturns the headline is evidence of fragility and is reported that way,
not promoted to the headline.

---

## 10. What would falsify H1

Stated now so it cannot be reinterpreted later:

- The 95% CI on Δ contains 0. → H1 unsupported.
- Fitted expected state durations are only a few days. → the model is fitting noise, not
  regimes, and no strategy overlay rescues it.
- The HMM's filtered state and Arm B's volatility signal agree on a large majority of days.
  → the states are a re-encoding of realised volatility. The agreement rate is reported.
- The smoothed strategy dramatically outperforms the filtered one. → the attractive version
  of this project is look-ahead, and the honest version is the filtered number.

---

## 11. Reproducibility

Fixed seed 20260809 throughout: HMM initialisations, bootstrap resampling, and any other
stochastic step. A rerun on the cached panel reproduces every number in the README bit for
bit, and a test asserts it. The cache manifest records the SHA-256 of the raw download, so a
rerun against a revised Yahoo history fails loudly rather than quietly producing different
numbers.

---

*Committed before the first download. Deviations, if any, are in [`DECISIONS.md`](DECISIONS.md).*
