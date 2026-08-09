"""Figures and tables. PREREGISTRATION.md section 8 secondary outcomes.

Colour is assigned by the job it does, not by taste:

* **The three arms are categorical** -- identity, no order -- so they take the first three
  slots of a validated categorical palette, in fixed order, never cycled. Those three slots
  are documented as clearing the all-pairs colour-vision-deficiency and normal-vision
  separation floors, which matters because the whole point of the equity-curve figure is
  telling Arm A from Arm B.
* **Regime shading is sequential** -- states are ordered by volatility, so the encoding is
  magnitude, not identity. One hue, increasing tint with the volatility rank. It deliberately
  does not reuse a series hue: it is ground, not figure.
* **The buy-and-hold reference is neutral grey**, because it is not one of the three
  compared arms and should not read as one.

No figure in this module uses two y-scales. Where two quantities of different scale need to
be seen together they get stacked panels sharing an x-axis.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .strategy import ArmResult  # noqa: E402

# Validated categorical slots 1-3, plus text/surface tokens from the same system.
SERIES = {"A_hmm": "#2a78d6", "B_vol_filter": "#eb6834", "C_always": "#1baf7a"}
REFERENCE_GREY = "#8a8985"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e3e2dd"
REGIME_HUE = "#e34948"  # sequential tint for the turbulent end of the state ordering

ARM_LABELS = {
    "A_hmm": "A - HMM regime switch (filtered)",
    "B_vol_filter": "B - Trailing vol vs 252d median",
    "C_always": "C - Always invested",
}


def _style(ax: plt.Axes) -> plt.Axes:
    """Recessive axes: the data should be the darkest thing in the frame."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    return ax


def _regime_alphas(n_states: int) -> list[float]:
    """Sequential tint by volatility rank. State 0 (calmest) is unshaded surface."""
    if n_states <= 1:
        return [0.0]
    return [0.0] + [0.06 + 0.16 * (i / (n_states - 1)) for i in range(1, n_states)]


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_regime_overlay(
    prices: pd.Series,
    filtered_prob: pd.DataFrame,
    path: Path,
    *,
    title: str = "SPY shaded by out-of-sample inferred regime (filtered, causal)",
) -> Path:
    """Price shaded by the causal regime label, with the underlying posterior beneath.

    Two stacked panels rather than a second y-axis. The price panel is log-scaled: over 28
    years a linear axis compresses the 1998-2010 period into invisibility, which would hide
    exactly the regimes the figure exists to show.
    """
    states = filtered_prob.to_numpy().argmax(axis=1)
    n_states = filtered_prob.shape[1]
    idx = filtered_prob.index
    px = prices.reindex(idx)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 7), sharex=True, height_ratios=[3, 1], facecolor=SURFACE
    )
    _style(ax1)
    _style(ax2)

    alphas = _regime_alphas(n_states)
    for k in range(n_states):
        if alphas[k] <= 0:
            continue
        ax1.fill_between(
            idx,
            0,
            1,
            where=(states == k),
            transform=ax1.get_xaxis_transform(),
            color=REGIME_HUE,
            alpha=alphas[k],
            linewidth=0,
            step="post",
        )
    ax1.plot(idx, px, color=INK, linewidth=1.2)
    ax1.set_yscale("log")
    ax1.set_ylabel("SPY adjusted close (log)", color=INK_SECONDARY, fontsize=10)
    ax1.set_title(title, color=INK, fontsize=13, loc="left", pad=12)

    labels = ["state 0 - calmest (unshaded)"] + [
        f"state {k} - higher volatility" for k in range(1, n_states)
    ]
    handles = [plt.Rectangle((0, 0), 1, 1, color=SURFACE, ec=GRID)] + [
        plt.Rectangle((0, 0), 1, 1, color=REGIME_HUE, alpha=alphas[k]) for k in range(1, n_states)
    ]
    ax1.legend(
        handles, labels, loc="upper left", frameon=False, fontsize=9, labelcolor=INK_SECONDARY
    )

    p_turbulent = filtered_prob.iloc[:, -1]
    ax2.fill_between(idx, 0, p_turbulent, color=REGIME_HUE, alpha=0.35, linewidth=0)
    ax2.plot(idx, p_turbulent, color=REGIME_HUE, linewidth=0.9)
    ax2.axhline(0.5, color=INK_SECONDARY, linewidth=0.8, linestyle="--", alpha=0.7)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel(f"filtered P(state {n_states - 1})", color=INK_SECONDARY, fontsize=10)
    ax2.set_xlabel("")
    return _save(fig, path)


def plot_equity_curves(
    arms: dict[str, ArmResult],
    path: Path,
    *,
    reference: ArmResult | None = None,
    title: str = "Out-of-sample net equity, matched risk target and costs",
) -> Path:
    """All arms on one axis, log-scaled, direct-labelled at the right-hand end."""
    fig, ax = plt.subplots(figsize=(13, 6.5), facecolor=SURFACE)
    _style(ax)

    if reference is not None:
        ax.plot(
            reference.equity.index,
            reference.equity,
            color=REFERENCE_GREY,
            linewidth=1.4,
            linestyle="--",
            label="SPY buy & hold (NOT risk-matched)",
            zorder=1,
        )
    for name, arm in arms.items():
        ax.plot(
            arm.equity.index,
            arm.equity,
            color=SERIES[name],
            linewidth=2.0,
            label=ARM_LABELS[name],
            zorder=2,
        )
        ax.annotate(
            f"{arm.equity.iloc[-1]:.1f}x",
            xy=(arm.equity.index[-1], arm.equity.iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            color=SERIES[name],
            fontsize=9,
            va="center",
            fontweight="bold",
        )
    ax.set_yscale("log")
    ax.set_ylabel("growth of 1 (log)", color=INK_SECONDARY, fontsize=10)
    ax.set_title(title, color=INK, fontsize=13, loc="left", pad=12)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor=INK_SECONDARY)
    return _save(fig, path)


def plot_lookahead_diagnostic(
    curves: dict[str, pd.Series],
    path: Path,
    *,
    title: str = "What look-ahead would have bought: filtered vs smoothed vs Viterbi",
) -> Path:
    """The honesty figure.

    Same strategy, same costs, same dates -- only the inference changes. The filtered curve
    is the one that could have been traded. Any gap above it is performance that exists only
    because the inference was allowed to see the future.
    """
    fig, ax = plt.subplots(figsize=(13, 6), facecolor=SURFACE)
    _style(ax)
    styles = {
        "filtered": (SERIES["A_hmm"], "-", 2.2, "filtered - causal, tradeable"),
        "smoothed": (REGIME_HUE, "--", 1.8, "smoothed - uses future data within the block"),
        "viterbi": (REFERENCE_GREY, ":", 1.8, "Viterbi - uses the whole block"),
    }
    for key, series in curves.items():
        color, ls, lw, label = styles[key]
        ax.plot(series.index, series, color=color, linestyle=ls, linewidth=lw, label=label)
        ax.annotate(
            f"{series.iloc[-1]:.1f}x",
            xy=(series.index[-1], series.iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            color=color,
            fontsize=9,
            va="center",
            fontweight="bold",
        )
    ax.set_yscale("log")
    ax.set_ylabel("growth of 1 (log)", color=INK_SECONDARY, fontsize=10)
    ax.set_title(title, color=INK, fontsize=13, loc="left", pad=12)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor=INK_SECONDARY)
    return _save(fig, path)


def plot_bootstrap(result, path: Path) -> Path:
    """Replicate distribution of the primary endpoint, with the interval and the null marked."""
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=SURFACE)
    _style(ax)
    reps = result.replicates
    ax.hist(reps, bins=70, color=SERIES["A_hmm"], alpha=0.75, edgecolor=SURFACE, linewidth=0.5)
    ax.axvline(0.0, color=INK, linewidth=1.6, label="null: no difference")
    ax.axvline(
        result.point,
        color=REGIME_HUE,
        linewidth=2.0,
        label=f"observed {result.point:+.3f}",
    )
    ax.axvspan(result.ci_low, result.ci_high, color=SERIES["A_hmm"], alpha=0.13)
    ax.annotate(
        f"95% CI [{result.ci_low:+.3f}, {result.ci_high:+.3f}]",
        xy=(0.02, 0.94),
        xycoords="axes fraction",
        color=INK_SECONDARY,
        fontsize=10,
    )
    ax.set_xlabel("Sharpe(A, HMM) - Sharpe(B, volatility filter)", color=INK_SECONDARY, fontsize=10)
    ax.set_ylabel("bootstrap replicates", color=INK_SECONDARY, fontsize=10)
    ax.set_title(
        "Primary endpoint: paired stationary bootstrap", color=INK, fontsize=13, loc="left", pad=12
    )
    ax.legend(loc="upper right", frameon=False, fontsize=9.5, labelcolor=INK_SECONDARY)
    return _save(fig, path)


def plot_regime_stability(fold_table: pd.DataFrame, n_states: int, path: Path) -> Path:
    """Fitted state geometry across the 300-odd refits.

    If the model were fitting noise, expected durations would sit near a few days and the
    state volatility means would cross over between folds -- which would also mean the
    permutation rule was ordering on a distinction that is not stable.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True, facecolor=SURFACE)
    _style(ax1)
    _style(ax2)
    alphas = _regime_alphas(n_states)
    x = fold_table.index

    for k in range(n_states):
        shade = REGIME_HUE if k else INK_SECONDARY
        ax1.plot(
            x,
            fold_table[f"dur_{k}"],
            color=shade,
            alpha=max(0.45, alphas[k] * 4) if k else 0.9,
            linewidth=1.8,
            label=f"state {k}",
        )
        ax2.plot(
            x,
            fold_table[f"volmean_{k}"],
            color=shade,
            alpha=max(0.45, alphas[k] * 4) if k else 0.9,
            linewidth=1.8,
            label=f"state {k}",
        )
    ax1.set_yscale("log")
    ax1.set_ylabel("expected duration (days, log)", color=INK_SECONDARY, fontsize=10)
    ax1.axhline(5, color=INK, linewidth=1.0, linestyle="--", alpha=0.6)
    ax1.annotate(
        "5 days - below this the model is fitting noise, not regimes",
        xy=(x[0], 5),
        xytext=(4, 4),
        textcoords="offset points",
        color=INK_SECONDARY,
        fontsize=9,
    )
    ax1.set_title(
        "Fitted regime geometry across refits", color=INK, fontsize=13, loc="left", pad=12
    )
    ax1.legend(
        loc="upper right", frameon=False, fontsize=9, labelcolor=INK_SECONDARY, ncol=n_states
    )
    ax2.set_ylabel("state mean of realised vol", color=INK_SECONDARY, fontsize=10)
    ax2.set_xlabel("refit number", color=INK_SECONDARY, fontsize=10)
    return _save(fig, path)


# -- tables ------------------------------------------------------------------------------


def arms_table(arms: dict[str, ArmResult], reference: ArmResult | None = None) -> pd.DataFrame:
    rows = {ARM_LABELS.get(n, n): a.metrics() for n, a in arms.items()}
    if reference is not None:
        rows[f"{reference.name} (reference, not risk-matched)"] = reference.metrics()
    return pd.DataFrame(rows).T


def transition_table(transmat: np.ndarray, durations: np.ndarray) -> pd.DataFrame:
    k = transmat.shape[0]
    df = pd.DataFrame(
        transmat,
        index=[f"from state {i}" for i in range(k)],
        columns=[f"to state {j}" for j in range(k)],
    )
    df["expected duration (days)"] = durations
    return df


def to_markdown(df: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    """Markdown table without a hard dependency on `tabulate`.

    `DataFrame.to_markdown` requires tabulate, which is not in this project's dependency set;
    adding a dependency to format a table would be a poor trade.
    """
    fmt = df.copy()
    for c in fmt.columns:
        if pd.api.types.is_numeric_dtype(fmt[c]):
            fmt[c] = fmt[c].map(lambda v: "" if pd.isna(v) else float_fmt.format(v))
        else:
            fmt[c] = fmt[c].astype(str)
    header = "| " + " | ".join([str(fmt.index.name or "")] + list(map(str, fmt.columns))) + " |"
    rule = "|" + "|".join(["---"] * (len(fmt.columns) + 1)) + "|"
    body = [
        "| " + " | ".join([str(i)] + [str(v) for v in row]) + " |"
        for i, row in zip(fmt.index, fmt.to_numpy(), strict=True)
    ]
    return "\n".join([header, rule, *body])


def plot_k_sensitivity(rows: list[dict], path: Path) -> Path:
    """Primary endpoint and its interval as a function of the state count K.

    A dot-and-interval plot, not a bar chart: the quantity is an effect estimate with
    uncertainty, and bars would imply a magnitude read from a baseline of zero while hiding
    the interval that is the actual content. The pre-registered K is marked, because the
    point of the figure is that it was chosen before any of these were computed.
    """
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=SURFACE)
    _style(ax)

    ks = [r["k"] for r in rows]
    points = [r["delta"] for r in rows]
    los = [r["ci_low"] for r in rows]
    his = [r["ci_high"] for r in rows]

    ax.axhline(0.0, color=INK, linewidth=1.4, zorder=1)
    for k, pt, lo, hi in zip(ks, points, los, his, strict=True):
        preregistered = k == 2
        color = SERIES["A_hmm"] if preregistered else REFERENCE_GREY
        ax.plot([k, k], [lo, hi], color=color, linewidth=2.5, solid_capstyle="round", zorder=2)
        ax.plot(
            [k], [pt], marker="o", markersize=11, color=color,
            markeredgecolor=SURFACE, markeredgewidth=2, zorder=3,
        )
        ax.annotate(
            f"{pt:+.3f}",
            xy=(k, pt),
            xytext=(14, 0),
            textcoords="offset points",
            color=color,
            fontsize=10,
            va="center",
            fontweight="bold",
        )

    ax.annotate(
        "K = 2, fixed a priori",
        xy=(2, points[0]),
        xytext=(0, -46),
        textcoords="offset points",
        color=SERIES["A_hmm"],
        fontsize=9.5,
        ha="center",
    )
    ax.set_xticks(ks)
    ax.set_xlabel("number of hidden states K", color=INK_SECONDARY, fontsize=10)
    ax.set_ylabel("Δ Sharpe (A − B), 95% CI", color=INK_SECONDARY, fontsize=10)
    ax.set_title(
        "The result is fragile to a choice most studies make arbitrarily",
        color=INK, fontsize=13, loc="left", pad=12,
    )
    ax.set_xlim(min(ks) - 0.6, max(ks) + 0.6)
    return _save(fig, path)


def plot_null_arm(null, arm_sharpes: dict[str, float], path: Path) -> Path:
    """Where each arm falls in the distribution of information-free, persistence-matched draws.

    The histogram is the reference distribution, not a series, so it is drawn in neutral ink;
    the arms keep their categorical hues so identity is consistent with every other figure in
    the repository. This is the figure that answers "is it information or just slow
    switching", so the arms are labelled directly rather than through a legend lookup.
    """
    fig, ax = plt.subplots(figsize=(11, 5.5), facecolor=SURFACE)
    _style(ax)

    ax.hist(
        null.sharpes, bins=55, color=REFERENCE_GREY, alpha=0.55,
        edgecolor=SURFACE, linewidth=0.5,
        label=f"Arm D: {null.n_draws} information-free draws, matched persistence",
    )
    # Headroom for the labels, so they sit above the bars rather than on top of them.
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.30)

    # Arms can land close together (A and C differ by 0.05 Sharpe here), so labels are
    # staggered in height and their horizontal side alternates. Placing them all at one height
    # produces overlapping text the moment two arms are near each other.
    ordered = sorted(arm_sharpes.items(), key=lambda kv: kv[1])
    heights = [1.24, 1.12, 1.00][: len(ordered)]
    for i, (name, value) in enumerate(ordered):
        pct = null.percentile_of(value)
        ax.axvline(value, color=SERIES[name], linewidth=2.4, zorder=3)
        on_right = i % 2 == 0
        ax.annotate(
            f"{ARM_LABELS[name].split(' - ')[0]}  {value:+.3f}, {pct:.0f}th pct",
            xy=(value, top * heights[i]),
            xytext=(7 if on_right else -7, 0),
            textcoords="offset points",
            color=SERIES[name],
            fontsize=9.5,
            va="center",
            ha="left" if on_right else "right",
            fontweight="bold",
        )
    ax.set_xlabel("net Sharpe", color=INK_SECONDARY, fontsize=10)
    ax.set_ylabel("draws", color=INK_SECONDARY, fontsize=10)
    ax.set_title(
        "Information, or just slow switching? Arms against a persistence-matched null",
        color=INK, fontsize=13, loc="left", pad=12,
    )
    # Lower left: the null distribution's left tail is sparse, so the legend sits over
    # whitespace instead of over the arm labels crowded along the top.
    ax.legend(loc="lower left", frameon=False, fontsize=9.5, labelcolor=INK_SECONDARY)
    return _save(fig, path)
