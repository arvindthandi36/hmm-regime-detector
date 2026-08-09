"""Pre-registered walk-forward test of a Gaussian HMM regime detector.

See PREREGISTRATION.md for the frozen specification, DECISIONS.md for every choice, and
LIMITATIONS.md for what the study cannot tell you.

----------------------------------------------------------------------------------------
Reproducibility note (DECISIONS.md D-27) -- this block must stay above the numpy import.

Multi-threaded BLAS and OpenMP reduce floating-point sums in whatever order threads finish,
so an identical EM fit run twice in one process can differ in the last few significant
figures. Measured here at roughly 1e-12 in log-likelihood, which is scientifically
irrelevant and reproducibility-fatal: it means "fixed seed reproduces the result" is false as
usually stated, and a test asserting bit-identity fails intermittently.

Pinning the thread count before the numerical libraries load removes it entirely -- verified
as 6 identical fits where the default configuration gave 2 distinct answers. It costs
nothing here: the matrices are small (a few thousand rows by four columns), single-threaded
is marginally faster on them, and the walk-forward parallelises across *folds* in separate
processes, where per-process single-threading is the correct configuration anyway.

Pre-existing values are respected, so a caller who deliberately wants threads can set them.
----------------------------------------------------------------------------------------
"""

from __future__ import annotations

import os as _os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    _os.environ.setdefault(_var, "1")

__version__ = "1.0.0"
__author__ = "Arvind Thandi"
__all__ = [
    "config",
    "data",
    "features",
    "model",
    "pipeline",
    "report",
    "stats",
    "strategy",
    "walkforward",
]
