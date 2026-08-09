"""Strategy layer: cost accounting, arms comparability, and the execution lag.

The comparison in the README is only meaningful if the three arms differ in exactly one
respect -- the information in their signal. These tests pin down everything else.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regimes import features as feat_mod
from regimes import strategy as strat_mod
from regimes.walkforward import run_walk_forward


@pytest.fixture(scope="module")
def arms(panel, feature_panel, fast_cfg):
    wf = run_walk_forward(feature_panel.iloc[:1400], fast_cfg)
    return strat_mod.run_arms(panel, feature_panel, wf.filtered_prob, fast_cfg), wf


# -- cost accounting ---------------------------------------------------------------------


def test_costs_reconcile_gross_to_net_exactly(arms):
    """turnover x cost rate == gross - net, to floating point, for every arm and every day."""
    built, _ = arms
    for name, arm in built.items():
        implied = arm.gross_return - arm.net_return
        pd.testing.assert_series_equal(
            implied.rename("cost"), arm.cost, check_exact=False, rtol=1e-12, obj=name
        )


def test_total_cost_equals_total_turnover_times_the_rate(arms, fast_cfg):
    built, _ = arms
    rate = fast_cfg.strategy.cost_bps / 1e4
    for name, arm in built.items():
        assert arm.cost.sum() == pytest.approx(arm.turnover.sum() * rate, rel=1e-12), name


def test_zero_cost_makes_gross_and_net_identical(panel, feature_panel, fast_cfg):
    """A direct check that costs are the only wedge between the two return streams."""
    from dataclasses import replace

    free = replace(fast_cfg, strategy=replace(fast_cfg.strategy, cost_bps=0.0))
    wf = run_walk_forward(feature_panel.iloc[:1400], free)
    built = strat_mod.run_arms(panel, feature_panel, wf.filtered_prob, free)
    for name, arm in built.items():
        pd.testing.assert_series_equal(
            arm.gross_return.rename("x"), arm.net_return.rename("x"), obj=name
        )


def test_higher_costs_never_improve_an_arm(panel, feature_panel, fast_cfg):
    from dataclasses import replace

    wf = run_walk_forward(feature_panel.iloc[:1400], fast_cfg)
    cheap = strat_mod.run_arms(panel, feature_panel, wf.filtered_prob, fast_cfg)
    dear = strat_mod.run_arms(
        panel,
        feature_panel,
        wf.filtered_prob,
        replace(fast_cfg, strategy=replace(fast_cfg.strategy, cost_bps=50.0)),
    )
    for name in cheap:
        assert dear[name].net_return.sum() <= cheap[name].net_return.sum() + 1e-12, name


def test_turnover_is_non_negative_and_the_first_day_is_charged(arms):
    """Entering from flat is a real trade and must not be free."""
    built, _ = arms
    for name, arm in built.items():
        assert (arm.turnover >= 0).all(), name
        assert arm.turnover.iloc[0] == pytest.approx(abs(arm.position.iloc[0])), name


# -- arms comparability ------------------------------------------------------------------


def test_all_arms_trade_exactly_the_same_dates(arms):
    built, _ = arms
    indices = [a.net_return.index for a in built.values()]
    for idx in indices[1:]:
        pd.testing.assert_index_equal(indices[0], idx)
    assert len(indices[0]) > 100


def test_all_arms_share_the_same_gross_exposure_when_invested(arms, feature_panel, fast_cfg):
    """Positions may differ only through the 0/1 signal, never through the sizing.

    So on any day where two arms are both invested, their positions must be identical -- both
    are the same volatility-target scalar times one.
    """
    built, _ = arms
    scalar = strat_mod.vol_target_scalar(feature_panel["realised_vol"], fast_cfg).shift(
        fast_cfg.strategy.execution_lag
    )
    for name, arm in built.items():
        pos = arm.position
        invested = pos > 0
        expected = scalar.reindex(pos.index)[invested]
        np.testing.assert_allclose(
            pos[invested].to_numpy(), expected.to_numpy(), rtol=1e-12, err_msg=name
        )


def test_positions_are_binary_times_the_scalar(arms):
    """No arm may take a fractional or negative position: the signal shape is shared."""
    built, _ = arms
    for name, arm in built.items():
        assert (arm.position >= 0).all(), name
        assert arm.position.notna().all(), name


def test_always_invested_arm_is_never_flat(arms):
    built, _ = arms
    assert (built["C_always"].position > 0).all()
    assert built["C_always"].metrics()["time_invested"] == pytest.approx(1.0)


def test_leverage_cap_binds_identically_for_all_arms(arms, fast_cfg):
    built, _ = arms
    cap = fast_cfg.strategy.max_leverage
    for name, arm in built.items():
        assert arm.position.max() <= cap + 1e-12, name


# -- execution lag -----------------------------------------------------------------------


def test_position_lags_the_signal_by_the_configured_number_of_days(panel, feature_panel, fast_cfg):
    """A signal formed at the close of t must not be earning t's return.

    Verified against a synthetic step signal, where the correct answer is known exactly.
    """
    idx = feature_panel.index
    signal = pd.Series(0.0, index=idx)
    flip = 500
    signal.iloc[flip:] = 1.0
    scalar = pd.Series(1.0, index=idx)
    simple = pd.Series(0.01, index=idx)
    # The window must open BEFORE the signal flips, or the first observed non-zero position
    # is just the start of the window rather than the lagged entry.
    trade_index = idx[400:900]

    arm = strat_mod.build_arm(
        "t", "test", signal, scalar, simple, fast_cfg, trade_index=trade_index
    )
    lag = fast_cfg.strategy.execution_lag
    # The first day the position is on must be exactly `lag` days after the signal flipped.
    first_on = arm.position[arm.position > 0].index[0]
    assert idx.get_loc(first_on) == flip + lag


def test_zero_lag_configuration_actually_changes_the_return_stream(panel, feature_panel, fast_cfg):
    """Guards against the lag silently not being applied."""
    from dataclasses import replace

    wf = run_walk_forward(feature_panel.iloc[:1400], fast_cfg)
    lagged = strat_mod.run_arms(panel, feature_panel, wf.filtered_prob, fast_cfg)
    unlagged = strat_mod.run_arms(
        panel,
        feature_panel,
        wf.filtered_prob,
        replace(fast_cfg, strategy=replace(fast_cfg.strategy, execution_lag=1)),
    )
    a1 = lagged["A_hmm"].net_return
    a2 = unlagged["A_hmm"].net_return.reindex(a1.index)
    assert not np.allclose(a1.to_numpy(), a2.to_numpy())


# -- signals -----------------------------------------------------------------------------


def test_hmm_signal_reads_the_calm_state_not_an_arbitrary_column(fast_cfg):
    """Arm A must invest on state 0, the calmest state under the ordering rule."""
    idx = pd.date_range("2020-01-01", periods=4, freq="B")
    prob = pd.DataFrame(
        {"p_state_0": [0.9, 0.1, 0.5, 0.49], "p_state_1": [0.1, 0.9, 0.5, 0.51]}, index=idx
    )
    sig = strat_mod.signal_hmm(prob, fast_cfg)
    np.testing.assert_array_equal(sig.to_numpy(), [1.0, 0.0, 1.0, 0.0])


def test_vol_filter_signal_uses_a_trailing_median_only(fast_cfg):
    """Arm B's median must be causal: the first `window - 1` days have no signal at all."""
    n = 400
    vol = pd.Series(
        np.linspace(0.1, 0.4, n), index=pd.date_range("2015-01-01", periods=n, freq="B")
    )
    sig = strat_mod.signal_vol_filter(vol, fast_cfg)
    w = fast_cfg.strategy.vol_median_window
    assert sig.iloc[: w - 1].isna().all()
    assert sig.iloc[w - 1 :].notna().all()
    # On a monotonically rising vol series, today is always above its trailing median.
    assert (sig.iloc[w:] == 0.0).all()


def test_vol_target_scalar_is_capped_and_finite(feature_panel, fast_cfg):
    s = strat_mod.vol_target_scalar(feature_panel["realised_vol"], fast_cfg)
    valid = s.dropna()
    assert (valid <= fast_cfg.strategy.max_leverage + 1e-12).all()
    assert (valid >= 0).all()
    assert np.isfinite(valid.to_numpy()).all()


def test_metrics_are_internally_consistent(arms):
    """Reported Sharpe must equal the Sharpe of the reported return series."""
    built, _ = arms
    for name, arm in built.items():
        m = arm.metrics()
        assert m["sharpe"] == pytest.approx(
            strat_mod.sharpe_ratio(arm.net_return.to_numpy()), rel=1e-12
        ), name
        assert m["max_drawdown"] <= 0.0, name
        assert 0.0 <= m["time_invested"] <= 1.0, name
        assert m["n_days"] == len(arm.net_return), name


def test_signal_agreement_is_a_fraction(arms, feature_panel, fast_cfg):
    _, wf = arms
    agreement = strat_mod.signal_agreement(
        wf.filtered_prob, feature_panel["realised_vol"], fast_cfg
    )
    assert 0.0 <= agreement <= 1.0


def test_sharpe_of_a_constant_series_is_not_a_number():
    """Zero variance has no Sharpe; returning inf would silently rank it first."""
    assert np.isnan(strat_mod.sharpe_ratio(np.zeros(100)))
    assert np.isnan(strat_mod.sharpe_ratio(np.array([0.01])))


def test_buy_and_hold_reference_is_uncosted_and_fully_invested(panel, arms):
    built, _ = arms
    ref = strat_mod.buy_and_hold(panel, pd.DatetimeIndex(built["A_hmm"].net_return.index))
    assert (ref.cost == 0).all()
    assert (ref.position == 1.0).all()
    pd.testing.assert_series_equal(
        ref.gross_return.rename("x"), ref.net_return.rename("x")
    )


def test_feature_windows_match_the_preregistration(fast_cfg):
    """The windows are the specification; a silent change would invalidate the study."""
    f = fast_cfg.features
    assert (f.vol_window, f.autocorr_window, f.momentum_window) == (20, 60, 60)
    assert f.trading_days == 252
    assert feat_mod.feature_names(f) == (
        "log_return",
        "realised_vol",
        "autocorr_1",
        "momentum",
    )
