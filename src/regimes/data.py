"""Data layer: download, content-addressed cache, audit manifest.

PREREGISTRATION.md section 2.

Two properties matter here and both are enforced structurally rather than by convention:

1. **Reproducibility against a moving source.** Yahoo revises history. A cache keyed only by
   filename would let a rerun silently produce different numbers. The manifest records the
   SHA-256 of the exact frame that produced the published results, so
   :func:`verify_manifest` can fail loudly when the upstream data has moved.

2. **The reserved holdout stays reserved.** :func:`load_panel` raises if any row falls on or
   after ``DataConfig.holdout_start``. Nothing downstream can reach 2026 data by accident,
   because it never enters the frame.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from .config import Config

# Canonical column names. yfinance returns MultiIndex columns even for a single ticker,
# and its capitalisation has changed across versions; normalise once, here.
COLUMNS = ("open", "high", "low", "close", "adj_close", "volume")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifest"


class DataError(RuntimeError):
    """Raised when the data layer cannot honour its guarantees."""


def cache_key(cfg: Config) -> str:
    """Content address for a download request.

    Keyed by the *request*, not the payload, so that the same request always resolves to the
    same file and a changed request can never overwrite an earlier study's cache.
    """
    d = cfg.data
    payload = f"{d.source}|{d.ticker}|{d.start}|{d.end}"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def frame_hash(df: pd.DataFrame) -> str:
    """SHA-256 of a canonical rendering of the frame.

    Fixed float formatting and an explicit column order, so the hash depends on the data and
    not on pandas' display or dtype defaults.
    """
    canonical = df.reindex(columns=list(COLUMNS)).to_csv(float_format="%.10f")
    return hashlib.sha256(canonical.encode()).hexdigest()


def _normalise(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Flatten yfinance's MultiIndex columns and rename to :data:`COLUMNS`."""
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # Single-ticker download: drop the ticker level whichever level it sits on.
        levels = [df.columns.get_level_values(i) for i in range(df.columns.nlevels)]
        ticker_level = next(
            (i for i, lv in enumerate(levels) if set(lv) == {ticker}),
            df.columns.nlevels - 1,
        )
        df.columns = df.columns.droplevel(ticker_level)

    rename = {c: str(c).lower().replace(" ", "_") for c in df.columns}
    df = df.rename(columns=rename)

    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise DataError(
            f"download for {ticker} is missing required columns {missing}; got {list(df.columns)}"
        )

    df = df.loc[:, list(COLUMNS)]
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    return df.sort_index()


def download(cfg: Config, *, force: bool = False) -> pd.DataFrame:
    """Download the panel and write it to the content-addressed cache.

    Hits the network. Use :func:`load_panel` for analysis; that reads the cache and never
    downloads, so no analysis run can be perturbed by an upstream revision mid-study.
    """
    import yfinance as yf

    key = cache_key(cfg)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    payload_path = CACHE_DIR / f"{key}.parquet"

    if payload_path.exists() and not force:
        return load_panel(cfg)

    # yfinance treats `end` as exclusive; add a day so cfg.data.end is included, then clip.
    end_exclusive = (pd.Timestamp(cfg.data.end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    requested_at = datetime.now(UTC).isoformat(timespec="seconds")

    raw = yf.download(
        cfg.data.ticker,
        start=cfg.data.start,
        end=end_exclusive,
        auto_adjust=False,  # keep raw Close AND Adj Close; we choose explicitly downstream
        actions=False,
        progress=False,
    )
    if raw is None or raw.empty:
        raise DataError(f"empty download for {cfg.data.ticker} {cfg.data.start}..{cfg.data.end}")

    df = _normalise(raw, cfg.data.ticker)
    df = df.loc[(df.index >= cfg.data.start) & (df.index <= cfg.data.end)]
    _assert_holdout_absent(df, cfg)

    df.to_parquet(payload_path, engine="pyarrow", index=True)

    manifest = {
        "cache_key": key,
        "ticker": cfg.data.ticker,
        "source": cfg.data.source,
        "requested_start": cfg.data.start,
        "requested_end": cfg.data.end,
        "holdout_start": cfg.data.holdout_start,
        "downloaded_at_utc": requested_at,
        "n_rows": int(len(df)),
        "first_date": df.index[0].strftime("%Y-%m-%d"),
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "columns": list(df.columns),
        "frame_sha256": frame_hash(df),
        "yfinance_version": getattr(yf, "__version__", "unknown"),
        "pandas_version": pd.__version__,
    }
    (MANIFEST_DIR / f"{key}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return df


def load_panel(cfg: Config) -> pd.DataFrame:
    """Read the cached panel. Never touches the network.

    Every analysis entry point goes through here, so an analysis run is a pure function of
    the committed manifest plus the cached payload.
    """
    payload_path = CACHE_DIR / f"{cache_key(cfg)}.parquet"
    if not payload_path.exists():
        raise DataError(
            f"no cached panel at {payload_path}. Run `make data` (this hits the network) first."
        )
    df = pd.read_parquet(payload_path, engine="pyarrow")
    df.index = pd.DatetimeIndex(df.index)
    df.index.name = "date"
    df = df.sort_index()
    _assert_holdout_absent(df, cfg)
    return df


def read_manifest(cfg: Config) -> dict:
    path = MANIFEST_DIR / f"{cache_key(cfg)}.json"
    if not path.exists():
        raise DataError(f"no manifest at {path}")
    return json.loads(path.read_text())


def verify_manifest(cfg: Config) -> dict:
    """Check the cached payload still hashes to what the manifest recorded.

    A mismatch means the data underneath the published results has changed. That is a
    finding, not a nuisance, so it raises.
    """
    manifest = read_manifest(cfg)
    actual = frame_hash(load_panel(cfg))
    if actual != manifest["frame_sha256"]:
        raise DataError(
            "cached panel does not match its manifest.\n"
            f"  manifest: {manifest['frame_sha256']}\n"
            f"  actual:   {actual}\n"
            "The data underneath the published results has changed. Do not compare new "
            "numbers to old ones until this is explained."
        )
    return manifest


def _assert_holdout_absent(df: pd.DataFrame, cfg: Config) -> None:
    """PREREGISTRATION.md section 2: the reserved holdout is never loaded."""
    cutoff = pd.Timestamp(cfg.data.holdout_start)
    if len(df) and df.index.max() >= cutoff:
        leaked = df.index[df.index >= cutoff]
        raise DataError(
            f"{len(leaked)} row(s) on or after the reserved holdout start {cutoff.date()} "
            f"(first: {leaked[0].date()}). The holdout is pre-registered as untouched."
        )


def quality_report(df: pd.DataFrame) -> dict:
    """Descriptive checks on the panel. Reported, not used to filter or clean anything.

    Nothing here modifies the data. A study that silently drops the rows it finds
    inconvenient is not reproducible, so anomalies are surfaced and left in place.
    """
    return {
        "n_rows": int(len(df)),
        "first_date": df.index[0].strftime("%Y-%m-%d"),
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "n_missing": int(df.isna().sum().sum()),
        "n_nonpositive_adj_close": int((df["adj_close"] <= 0).sum()),
        "n_duplicate_dates": int(df.index.duplicated().sum()),
        "n_zero_volume": int((df["volume"] == 0).sum()),
        "adj_close_first": float(df["adj_close"].iloc[0]),
        "adj_close_last": float(df["adj_close"].iloc[-1]),
    }
