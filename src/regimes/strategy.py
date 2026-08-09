"""The three arms, their sizing, execution and costs. PREREGISTRATION.md sections 6 and 7.

The comparison is only worth something if the arms differ in exactly one respect: the
*information* their signal uses. Everything else is shared machinery:

* the same volatility-target scalar, from the same 20-day estimate;
* the same binary in/out signal shape, so Arm A cannot win by having a smoother position
  function than Arm B;
* the same two-day execution lag;
* the same cost per unit of turnover;
* and, enforced in :func:`run_arms`, literally the same trading dates.

**Return convention.** Features use log returns, because that is the natural scale for the
model. P&L uses simple returns, because ``position * log_return`` is not the P&L of a
position -- it only approximates it, and the approximation degrades exactly where the
leverage cap binds. Equity compounds as ``cumprod(1 + net_return)``.

**Cash.** The pre-registration did not specify what an arm earns while flat. Resolved as a
zero risk-free rate for every arm, disclosed in DECISIONS.md (D-18) with time-invested
reported per arm so the reader can size the effect, and a constant-cash sensitivity reported
alongside. It shifts Arms A and B in the same direction, so the primary A-vs-B endpoint is
largely insensitive to it; the A-vs-C comparison is not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config

TRADING_DAYS = 252


@dataclass(frozen=True)
class ArmResult:
    """One arm's realised path. All series share one index: the common trading dates."""

    name: str
    description: str
    position: pd.Series  # effective exposure on the day whose return it earns
    gross_return: pd.Series  # simple return before costs
    net_return: pd.Series  # simple return after costs
    turnover: pd.Series  # |change in position|
    cost: pd.Series  # turnover * cost_rate

    @property
    def equity(self) -> pd.Series:
        return (1.0 + self.net_return).cumprod().rename(self.name)

    def metrics(self) -> dict[str, float]:
        r = self.net_return.to_numpy()
        n = len(r)
        years = n / TRADING_DAYS
        equity = float(np.prod(1.0 + r))
        ann_return = equity ** (1.0 / years) - 1.0 if equity > 0 else float("nan")
        ann_vol = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS))
        curve = np.cumprod(1.0 + r)
        dd = curve / np.maximum.accumulate(curve) - 1.0
        max_dd = float(dd.min())
        invested = self.position.to_numpy() > 0
        return {
            "n_days": float(n),
            "years": years,
            "ann_return": ann_return,
            "ann_vol": ann_vol,
            "sharpe": sharpe_ratio(r),
            "max_drawdown": max_dd,
            "calmar": ann_return / abs(max_dd) if max_dd < 0 else float("nan"),
            "hit_rate": float((r[invested] > 0).mean()) if invested.any() else float("nan"),
            "time_invested": float(invested.mean()),
            "turnover_pa": float(self.turnover.sum() / years),
            "total_cost": float(self.cost.sum()),
            "avg_position": float(self.position.mean()),
        }


def sharpe_ratio(returns: np.ndarray | pd.Series, periods: int = TRADING_DAYS) -> float:
    """Annualised Sharpe of simple returns, zero risk-free rate (see module docstring)."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return float("nan")
    sd = r.std(ddof=1)
    if sd <= 0:
        return float("nan")
    return float(r.mean() / sd * np.sqrt(periods))


def vol_target_scalar(realised_vol: pd.Series, cfg: Config) -> pd.Series:
    """Shared position scalar: target_vol / trailing realised vol, capped.

    Identical for all three arms, so they are compared at matched ex-ante risk rather than
    matched notional. The cap binds identically for all arms; without it, the calm-period
    sizing runs to many times notional off a 3% realised-vol reading.
    """
    s = cfg.strategy
    raw = s.target_vol / realised_vol.replace(0.0, np.nan)
    return raw.clip(lower=0.0, upper=s.max_leverage).rename("vol_scalar")


# -- signals ---------------------------------------------------------------------------
# Each returns a 0/1 series indexed by the DECISION date t, using only data through close t.


def signal_hmm(filtered_prob: pd.DataFrame, cfg: Config) -> pd.Series:
    """Arm A. Invest when the causal filtered probability of the low-volatility state is high.

    State 0 is the lowest-volatility state under the pre-registered ordering rule
    (PREREGISTRATION.md section 4.1), so this is "invest when the model believes we are calm".
    ``filtered_prob`` must be the filtered posterior; passing the smoothed one would make the
    result look-ahead, which is why the two are separate objects all the way through.
    """
    p_calm = filtered_prob.iloc[:, 0]
    return (p_calm >= cfg.strategy.entry_threshold).astype(float).rename("signal_hmm")


def signal_vol_filter(realised_vol: pd.Series, cfg: Config) -> pd.Series:
    """Arm B. Invest when trailing realised vol is at or below its own trailing median.

    The two lines of code the HMM has to beat. The median window includes day t and no later
    day, so it is known at the same moment as Arm A's posterior.
    """
    med = realised_vol.rolling(cfg.strategy.vol_median_window).median()
    return (realised_vol <= med).astype(float).where(med.notna()).rename("signal_vol")


def signal_always(index: pd.Index) -> pd.Series:
    """Arm C. Always invested, at the same vol target as the others."""
    return pd.Series(1.0, index=index, name="signal_always")


# -- execution -------------------------------------------------------------------------


def build_arm(
    name: str,
    description: str,
    signal: pd.Series,
    scalar: pd.Series,
    simple_returns: pd.Series,
    cfg: Config,
    *,
    trade_index: pd.DatetimeIndex,
) -> ArmResult:
    """Turn a decision-date signal into a costed return stream on `trade_index`.

    The execution lag is applied here and only here. A signal decided at the close of day t
    becomes an effective position ``execution_lag`` days later, so the return it earns is
    never the return of a day that was visible when the signal was formed.
    """
    s = cfg.strategy
    target = (signal * scalar).rename("target")
    position = target.shift(s.execution_lag).reindex(trade_index).rename("position")

    # First day of the common window: entering from flat, so the initial trade is charged.
    prev = position.shift(1).fillna(0.0)
    turnover = (position - prev).abs().rename("turnover")
    cost = (turnover * s.cost_bps / 1e4).rename("cost")

    r = simple_returns.reindex(trade_index)
    gross = (position * r).rename("gross_return")
    net = (gross - cost).rename("net_return")

    return ArmResult(
        name=name,
        description=description,
        position=position,
        gross_return=gross,
        net_return=net,
        turnover=turnover,
        cost=cost,
    )


def run_arms(
    panel: pd.DataFrame,
    feature_panel: pd.DataFrame,
    filtered_prob: pd.DataFrame,
    cfg: Config,
) -> dict[str, ArmResult]:
    """Build all three arms on one common set of trading dates.

    Signals are computed over the *full* feature history so that Arm B's 252-day median is
    fully burned in, then every arm is restricted to the dates where all three have a defined
    position. Arm A is the binding constraint: it starts two days after the first
    out-of-sample date. ``tests/test_strategy.py`` asserts the three indices are identical.
    """
    adj = panel["adj_close"]
    simple = (adj / adj.shift(1) - 1.0).rename("simple_return")

    realised_vol = feature_panel["realised_vol"]
    scalar = vol_target_scalar(realised_vol, cfg)

    full_index = feature_panel.index
    sig_a = signal_hmm(filtered_prob, cfg).reindex(full_index)
    sig_b = signal_vol_filter(realised_vol, cfg)
    sig_c = signal_always(full_index)

    # Common trading dates: every arm has a defined post-lag position, within the OOS window.
    lag = cfg.strategy.execution_lag
    candidate = filtered_prob.index[lag:]
    defined = (
        (sig_a * scalar).shift(lag).notna()
        & (sig_b * scalar).shift(lag).notna()
        & (sig_c * scalar).shift(lag).notna()
        & simple.reindex(full_index).notna()
    )
    trade_index = pd.DatetimeIndex(candidate[defined.reindex(candidate).fillna(False)], name="date")

    specs = [
        ("A_hmm", "HMM regime switch, filtered posterior", sig_a),
        ("B_vol_filter", "Trailing 20d vol vs its own 252d median", sig_b),
        ("C_always", "Always invested, same vol target", sig_c),
    ]
    return {
        n: build_arm(n, d, s, scalar, simple, cfg, trade_index=trade_index) for n, d, s in specs
    }


def buy_and_hold(panel: pd.DataFrame, trade_index: pd.DatetimeIndex) -> ArmResult:
    """Unmatched reference: SPY at constant unit notional, no vol targeting, no costs.

    Reported for orientation only. It is *not* risk-matched to the three arms and is labelled
    as such wherever it appears; comparing a vol-targeted arm to it on Sharpe alone would be
    comparing two different risk budgets.
    """
    adj = panel["adj_close"]
    simple = (adj / adj.shift(1) - 1.0).reindex(trade_index)
    zero = pd.Series(0.0, index=trade_index)
    return ArmResult(
        name="SPY_buy_hold",
        description="SPY total return, unit notional, no vol target, no costs (NOT risk-matched)",
        position=pd.Series(1.0, index=trade_index, name="position"),
        gross_return=simple.rename("gross_return"),
        net_return=simple.rename("net_return"),
        turnover=zero.rename("turnover"),
        cost=zero.rename("cost"),
    )


def signal_agreement(filtered_prob: pd.DataFrame, realised_vol: pd.Series, cfg: Config) -> float:
    """Fraction of days on which Arms A and B give the same in/out call.

    PREREGISTRATION.md section 10 registers a high agreement rate as evidence that the HMM's
    states are a re-encoding of realised volatility rather than independent information.
    """
    a = signal_hmm(filtered_prob, cfg)
    b = signal_vol_filter(realised_vol, cfg).reindex(a.index)
    both = pd.concat([a, b], axis=1).dropna()
    return float((both.iloc[:, 0] == both.iloc[:, 1]).mean())
