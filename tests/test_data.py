"""Data layer: the holdout stays reserved, and the cache is honest about drift."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from regimes import data as data_mod
from regimes.config import PRIMARY


def test_cache_key_depends_on_the_request_and_nothing_else():
    """A changed request must never resolve to another study's cached payload."""
    base = data_mod.cache_key(PRIMARY)
    assert base == data_mod.cache_key(PRIMARY)
    for change in (
        replace(PRIMARY.data, ticker="QQQ"),
        replace(PRIMARY.data, start="1994-01-01"),
        replace(PRIMARY.data, end="2024-12-31"),
    ):
        assert data_mod.cache_key(replace(PRIMARY, data=change)) != base


def test_frame_hash_is_sensitive_to_the_data_and_stable_otherwise():
    df = pd.DataFrame(
        {c: [1.0, 2.0, 3.0] for c in data_mod.COLUMNS},
        index=pd.date_range("2020-01-01", periods=3, name="date"),
    )
    assert data_mod.frame_hash(df) == data_mod.frame_hash(df.copy())

    changed = df.copy()
    changed.iloc[1, changed.columns.get_loc("adj_close")] = 2.000001
    assert data_mod.frame_hash(changed) != data_mod.frame_hash(df)


def test_reserved_holdout_is_rejected():
    """PREREGISTRATION.md section 2: 2026 data must be impossible to load."""
    leaked = pd.DataFrame(
        {c: [1.0, 2.0] for c in data_mod.COLUMNS},
        index=pd.DatetimeIndex(["2025-12-31", "2026-01-05"], name="date"),
    )
    with pytest.raises(data_mod.DataError, match="reserved holdout"):
        data_mod._assert_holdout_absent(leaked, PRIMARY)


def test_data_strictly_before_the_holdout_is_accepted():
    clean = pd.DataFrame(
        {c: [1.0, 2.0] for c in data_mod.COLUMNS},
        index=pd.DatetimeIndex(["2025-12-30", "2025-12-31"], name="date"),
    )
    data_mod._assert_holdout_absent(clean, PRIMARY)  # must not raise


def test_normalise_flattens_yfinance_multiindex_columns():
    """yfinance returns MultiIndex columns even for one ticker; the level must be dropped."""
    idx = pd.date_range("2020-01-02", periods=2, name="Date")
    raw = pd.DataFrame(
        {
            ("Adj Close", "SPY"): [1.0, 2.0],
            ("Close", "SPY"): [1.1, 2.1],
            ("High", "SPY"): [1.2, 2.2],
            ("Low", "SPY"): [0.9, 1.9],
            ("Open", "SPY"): [1.0, 2.0],
            ("Volume", "SPY"): [100, 200],
        },
        index=idx,
    )
    raw.columns = pd.MultiIndex.from_tuples(raw.columns)
    out = data_mod._normalise(raw, "SPY")
    assert tuple(out.columns) == data_mod.COLUMNS
    assert out.index.name == "date"
    assert out.index.tz is None


def test_normalise_rejects_a_download_missing_columns():
    idx = pd.date_range("2020-01-02", periods=2, name="Date")
    raw = pd.DataFrame({"Close": [1.0, 2.0]}, index=idx)
    with pytest.raises(data_mod.DataError, match="missing required columns"):
        data_mod._normalise(raw, "SPY")


def test_missing_cache_raises_rather_than_downloading(tmp_path, monkeypatch):
    """An analysis run must never silently reach for the network."""
    monkeypatch.setattr(data_mod, "CACHE_DIR", tmp_path)
    with pytest.raises(data_mod.DataError, match="no cached panel"):
        data_mod.load_panel(PRIMARY)


# -- checks against the real cached panel, skipped on a fresh clone ----------------------


def test_cached_panel_matches_its_manifest(has_real_cache):
    if not has_real_cache:
        pytest.skip("no cached panel; run `make data`")
    manifest = data_mod.verify_manifest(PRIMARY)
    assert manifest["n_rows"] > 8000
    assert manifest["ticker"] == "SPY"


def test_cached_panel_is_clean_and_within_the_registered_period(has_real_cache):
    if not has_real_cache:
        pytest.skip("no cached panel; run `make data`")
    df = data_mod.load_panel(PRIMARY)
    report = data_mod.quality_report(df)
    assert report["n_missing"] == 0
    assert report["n_duplicate_dates"] == 0
    assert report["n_nonpositive_adj_close"] == 0
    assert df.index.is_monotonic_increasing
    assert df.index.min() >= pd.Timestamp(PRIMARY.data.start)
    assert df.index.max() <= pd.Timestamp(PRIMARY.data.end)
