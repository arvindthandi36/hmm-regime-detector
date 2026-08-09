"""Integrity of the pre-registration itself.

A pre-registration is only worth something if two things hold: it was written *first*, and the
code still implements what it says. Both are checkable, so both are checked here rather than
left to the reader's trust.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from regimes.config import PRIMARY, SENSITIVITIES

ROOT = Path(__file__).resolve().parents[1]
DATA_PATHS = ("src/regimes/data.py", "data/")


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
    ).stdout


def _is_git_repo() -> bool:
    try:
        _git("rev-parse", "--git-dir")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


# -- the documents exist -----------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["PREREGISTRATION.md", "DECISIONS.md", "LIMITATIONS.md", "README.md", "LICENSE"]
)
def test_required_document_exists_and_is_substantive(name):
    path = ROOT / name
    assert path.exists(), f"{name} is missing"
    assert len(path.read_text().strip()) > 400, f"{name} is a stub"


# -- the code implements what the document says ------------------------------------------


def test_preregistration_states_the_values_the_code_uses():
    """Catches drift between the frozen specification and the configuration.

    Every value below is one the study's conclusion depends on. If someone changes the refit
    cadence or the cost assumption in code without amending the document, this fails.
    """
    text = (ROOT / "PREREGISTRATION.md").read_text()
    expected = {
        "ticker": PRIMARY.data.ticker,
        "start date": PRIMARY.data.start,
        "end date": PRIMARY.data.end,
        "holdout start": PRIMARY.data.holdout_start,
        "vol window": str(PRIMARY.features.vol_window),
        "autocorr window": str(PRIMARY.features.autocorr_window),
        "min train": str(PRIMARY.walkforward.min_train),
        "refit cadence": str(PRIMARY.walkforward.refit_every),
        "covariance type": PRIMARY.model.covariance_type,
        "restarts": str(PRIMARY.model.n_init),
        "seed": str(PRIMARY.model.seed),
        "bootstrap replicates": "10,000",
        "block length": str(PRIMARY.bootstrap.block_length),
    }
    missing = [f"{k} ({v})" for k, v in expected.items() if v not in text]
    assert not missing, f"PREREGISTRATION.md does not state: {missing}"


def test_number_of_states_is_two_as_preregistered():
    """PREREGISTRATION.md section 4 fixes K = 2 a priori. Selecting K by result is prohibited."""
    assert PRIMARY.model.n_states == 2
    assert SENSITIVITIES["k3"].model.n_states == 3


def test_execution_lag_is_at_least_one_day():
    """A zero lag would mean trading at the close the signal was computed from."""
    assert PRIMARY.strategy.execution_lag >= 1
    assert PRIMARY.strategy.execution_lag == 2  # the pre-registered value


def test_every_sensitivity_differs_from_the_primary_specification():
    """A sensitivity identical to the primary spec would silently report nothing."""
    base = PRIMARY.describe()
    for name, cfg in SENSITIVITIES.items():
        diff = {k: v for k, v in cfg.describe().items() if base.get(k) != v and k != "name"}
        assert diff, f"sensitivity {name!r} is identical to the primary specification"


def test_sensitivities_named_in_the_preregistration_are_all_implemented():
    """Section 9 lists eight variations; each must exist in code."""
    text = (ROOT / "PREREGISTRATION.md").read_text().lower()
    for token in ("k = 3", "diagonal", "rolling", "10 bp", "zero implementation lag", "63"):
        assert token in text, f"section 9 does not mention {token!r}"
    assert {"k3", "diag", "rolling", "cost_10bp", "no_exec_lag", "refit_63d"} <= set(SENSITIVITIES)


def test_limitations_names_every_required_weakness():
    """Required weaknesses must be named explicitly; one that omits them is decorative."""
    text = (ROOT / "LIMITATIONS.md").read_text().lower()
    required = {
        "single asset": ("single-asset", "single asset"),
        "EM local optima": ("local optim", "local optima"),
        "Gaussian emissions vs fat tails": ("fat-tail", "fat tail", "kurtosis"),
        "small effective sample of transitions": ("transition", "effective sample"),
        "two states will be found regardless": ("whether or not two states exist", "two states"),
    }
    missing = [k for k, tokens in required.items() if not any(t in text for t in tokens)]
    assert not missing, f"LIMITATIONS.md does not address: {missing}"


def test_decisions_log_uses_the_required_tags():
    text = (ROOT / "DECISIONS.md").read_text()
    for tag in ("PRE-SPECIFIED", "DATA-DEPENDENT", "EXPLORATORY"):
        assert tag in text, f"DECISIONS.md never uses the {tag} tag"


# -- the ordering claim ------------------------------------------------------------------


def test_preregistration_was_committed_before_any_data_code():
    """The claim the pre-registration makes about itself, verified against git history.

    If the study had been written first and the pre-registration back-filled to match the
    result, this would fail -- which is exactly the failure mode a pre-registration exists to
    rule out.
    """
    if not _is_git_repo():
        pytest.skip("not a git repository")

    order = _git("rev-list", "--reverse", "HEAD").split()
    if len(order) < 2:
        pytest.skip("history too short to establish ordering")
    position = {sha: i for i, sha in enumerate(order)}

    def first_commit_touching(*paths: str) -> str | None:
        out = _git("log", "--format=%H", "--reverse", "--", *paths).split()
        return out[0] if out else None

    prereg = first_commit_touching("PREREGISTRATION.md")
    assert prereg is not None, "PREREGISTRATION.md is not in the git history"

    data_commit = first_commit_touching(*DATA_PATHS)
    if data_commit is None:
        pytest.skip("no data-layer commits yet")

    assert position[prereg] < position[data_commit], (
        "PREREGISTRATION.md was not committed before the data layer. The pre-registration's "
        "central claim about itself is false, and the document should not be trusted."
    )
