"""Frozen configuration mirroring PREREGISTRATION.md.

Every default in this module is a pre-specified value. `PRIMARY` is the specification the
headline result is computed under; nothing in the analysis code may mutate it. The
sensitivity variants at the bottom are the ones enumerated in PREREGISTRATION.md section 9,
constructed with `dataclasses.replace` so that any drift from the primary spec is a visible
one-line diff rather than a re-declaration.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

# Single seed for every stochastic step in the study: EM initialisations and the bootstrap.
SEED = 20260809


@dataclass(frozen=True)
class DataConfig:
    """PREREGISTRATION.md section 2."""

    ticker: str = "SPY"
    start: str = "1993-01-29"  # SPY inception
    end: str = "2025-12-31"  # inclusive
    holdout_start: str = "2026-01-01"  # never downloaded, never analysed
    source: str = "yfinance"


@dataclass(frozen=True)
class FeatureConfig:
    """PREREGISTRATION.md section 3.

    ``autocorr_window`` = 60 is the shortest window whose sampling error under the null of
    no autocorrelation, 1/sqrt(n), is below 0.13. See ``features.autocorr_standard_error``.
    """

    vol_window: int = 20
    autocorr_window: int = 60
    momentum_window: int = 60
    trading_days: int = 252
    # Optional extras: not in the primary feature set, used only by sensitivity 6.
    extended: bool = False
    range_window: int = 20
    volume_z_window: int = 60


@dataclass(frozen=True)
class ModelConfig:
    """PREREGISTRATION.md section 4."""

    n_states: int = 2
    covariance_type: str = "full"
    n_init: int = 10
    n_iter: int = 200
    tol: float = 1e-4
    seed: int = SEED
    # D-32. "gaussian" is the pre-registered emission family. "mixture" fits `n_mix` Gaussian
    # components per state, which can absorb a fat tail *within* a state instead of expressing
    # it as a state transition. Used only by the mixture_emissions sensitivity.
    emission: str = "gaussian"
    n_mix: int = 2


@dataclass(frozen=True)
class WalkForwardConfig:
    """PREREGISTRATION.md section 5."""

    min_train: int = 1260  # ~5 years
    refit_every: int = 21  # ~1 month
    scheme: str = "expanding"  # "expanding" | "rolling"
    rolling_window: int = 1260  # used only when scheme == "rolling"


@dataclass(frozen=True)
class StrategyConfig:
    """PREREGISTRATION.md section 7."""

    target_vol: float = 0.10  # annualised
    max_leverage: float = 1.5
    cost_bps: float = 2.0  # per unit of one-way turnover
    execution_lag: int = 2  # signal at close t -> trades close t+1 -> earns t+1..t+2
    vol_median_window: int = 252  # Arm B trailing median window
    entry_threshold: float = 0.5  # Arm A invests when filtered P(state 0) >= this


@dataclass(frozen=True)
class BootstrapConfig:
    """PREREGISTRATION.md section 8."""

    n_boot: int = 10_000
    block_length: int = 21  # expected block length, stationary bootstrap
    seed: int = SEED
    alpha: float = 0.05


@dataclass(frozen=True)
class Config:
    name: str = "primary"
    data: DataConfig = DataConfig()
    features: FeatureConfig = FeatureConfig()
    model: ModelConfig = ModelConfig()
    walkforward: WalkForwardConfig = WalkForwardConfig()
    strategy: StrategyConfig = StrategyConfig()
    bootstrap: BootstrapConfig = BootstrapConfig()

    def describe(self) -> dict:
        """Flat, JSON-serialisable record of the full specification, for the audit trail."""
        out: dict[str, object] = {"name": self.name}
        for section in ("data", "features", "model", "walkforward", "strategy", "bootstrap"):
            block = getattr(self, section)
            for field, value in vars(block).items():
                out[f"{section}.{field}"] = value
        return out


PRIMARY = Config()

# --- PREREGISTRATION.md section 9: pre-specified sensitivities -----------------------------
# Each is one explicit departure from PRIMARY. None of them can change the headline.

SENSITIVITIES: dict[str, Config] = {
    "k3": replace(PRIMARY, name="k3", model=replace(PRIMARY.model, n_states=3)),
    # D-30, EXPLORATORY: K=4 was added in the revision pass, after the K=3 result showed the
    # headline is fragile to the state count. It exists to show the shape of that fragility
    # across K rather than at a single alternative. It cannot change the headline: K=2 was
    # fixed a priori and stays fixed.
    "k4": replace(PRIMARY, name="k4", model=replace(PRIMARY.model, n_states=4)),
    "diag": replace(
        PRIMARY, name="diag", model=replace(PRIMARY.model, covariance_type="diag")
    ),
    "rolling": replace(
        PRIMARY, name="rolling", walkforward=replace(PRIMARY.walkforward, scheme="rolling")
    ),
    "cost_0bp": replace(
        PRIMARY, name="cost_0bp", strategy=replace(PRIMARY.strategy, cost_bps=0.0)
    ),
    "cost_5bp": replace(
        PRIMARY, name="cost_5bp", strategy=replace(PRIMARY.strategy, cost_bps=5.0)
    ),
    "cost_10bp": replace(
        PRIMARY, name="cost_10bp", strategy=replace(PRIMARY.strategy, cost_bps=10.0)
    ),
    "no_exec_lag": replace(
        PRIMARY, name="no_exec_lag", strategy=replace(PRIMARY.strategy, execution_lag=1)
    ),
    "extended_features": replace(
        PRIMARY, name="extended_features", features=replace(PRIMARY.features, extended=True)
    ),
    "refit_63d": replace(
        PRIMARY, name="refit_63d", walkforward=replace(PRIMARY.walkforward, refit_every=63)
    ),
    # D-32, DATA-DEPENDENT: the fat-tail robustness check. Added in the revision pass to turn
    # the Gaussian-emissions caveat in LIMITATIONS.md from a disclaimer into a measurement.
    "mixture_emissions": replace(
        PRIMARY, name="mixture_emissions", model=replace(PRIMARY.model, emission="mixture")
    ),
}

# Sensitivities that only change how returns are costed or executed reuse the primary
# walk-forward fit; the rest need their own. Declared here so the runner cannot decide it.
REUSES_PRIMARY_FIT = frozenset({"cost_0bp", "cost_5bp", "cost_10bp", "no_exec_lag"})
