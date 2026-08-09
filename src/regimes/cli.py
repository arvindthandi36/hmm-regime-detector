"""Command line entry point.

    regimes data          download the panel into the content-addressed cache (network)
    regimes verify        check the cached panel still matches its manifest
    regimes run           the primary specification, from the cache
    regimes sensitivities the pre-registered variations of section 9
    regimes all           run + sensitivities

Only `data` touches the network. Everything else is a pure function of the cached panel, so
the analysis cannot change underneath a result without `verify` failing first.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import PRIMARY
from .pipeline import RESULTS, run_sensitivities, run_study, write_outputs


def _print_headline(summary: dict) -> None:
    p = summary["primary_endpoint"]
    oos = summary["oos"]
    arms = summary["arms"]
    geo = summary["regime_geometry"]
    look = summary["lookahead_diagnostic"]

    print()
    print("=" * 78)
    n_folds = summary["walk_forward"]["n_folds"]
    print(f"OUT OF SAMPLE  {oos['start']} to {oos['end']}   "
          f"{oos['n_days']} days ({oos['years']:.1f} years), {n_folds} refits")
    print("=" * 78)
    print(f"  Arm A  HMM regime switch (filtered)   net Sharpe {arms['A_hmm']['sharpe']:+.3f}"
          f"   invested {arms['A_hmm']['time_invested']:.1%}")
    arm_b = arms["B_vol_filter"]
    print(f"  Arm B  Trailing vol vs 252d median    net Sharpe {arm_b['sharpe']:+.3f}"
          f"   invested {arm_b['time_invested']:.1%}")
    print(f"  Arm C  Always invested                net Sharpe {arms['C_always']['sharpe']:+.3f}"
          f"   invested {arms['C_always']['time_invested']:.1%}")
    print("-" * 78)
    print("  PRIMARY ENDPOINT   delta net Sharpe (A - B)")
    print(f"    {p['delta_sharpe']:+.4f}   95% CI [{p['ci_low']:+.4f}, {p['ci_high']:+.4f}]"
          f"   p = {p['p_value']:.3f}")
    print(f"    {p['verdict']}")
    print("-" * 78)
    eff = summary["effective_sample"]
    print(f"  EFFECTIVE SAMPLE   {eff['n_regime_switches_realised']} realised regime switches "
          f"({eff['n_complete_cycles_realised']:.0f} cycles, one per "
          f"{eff['days_per_switch_realised']:.0f} days)")
    print(f"                     not {eff['n_oos_days']} independent observations -- this is what "
          "the interval is built from")
    print(f"  Expected state durations (days):  "
          f"{[round(d, 1) for d in geo['mean_expected_durations_days']]}")
    sim = summary["arm_similarity"]
    print(f"  A/B signal agreement: {sim['signal_agreement_A_B']:.1%}"
          f"   net return correlation: {sim['net_return_correlation_A_B']:.3f}")
    print(f"  Look-ahead premium (smoothed - filtered Sharpe): "
          f"{look['smoothed_minus_filtered_sharpe']:+.3f}")
    print("=" * 78)
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="regimes", description=__doc__)
    parser.add_argument(
        "command", choices=["data", "verify", "run", "sensitivities", "all"]
    )
    parser.add_argument("--jobs", type=int, default=1, help="parallel folds (default 1)")
    parser.add_argument("--force", action="store_true", help="re-download even if cached")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    verbose = not args.quiet
    cfg = PRIMARY

    if args.command == "data":
        from . import data as data_mod

        df = data_mod.download(cfg, force=args.force)
        manifest = data_mod.read_manifest(cfg)
        print(json.dumps(manifest, indent=2))
        print(json.dumps(data_mod.quality_report(df), indent=2))
        return 0

    if args.command == "verify":
        from . import data as data_mod

        manifest = data_mod.verify_manifest(cfg)
        print(f"cache OK: {manifest['n_rows']} rows, "
              f"{manifest['first_date']}..{manifest['last_date']}, "
              f"sha256 {manifest['frame_sha256'][:16]}...")
        return 0

    res = run_study(cfg, n_jobs=args.jobs, verbose=verbose)
    summary = write_outputs(res)
    _print_headline(summary)

    if args.command in ("sensitivities", "all"):
        table = run_sensitivities(res, n_jobs=args.jobs, verbose=verbose)
        out = RESULTS / "primary" / "tables"
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "sensitivities.csv")
        from .report import to_markdown

        (out / "sensitivities.md").write_text(to_markdown(table) + "\n")
        print(table.to_string(float_format=lambda v: f"{v:.4f}"))
        print()

    root = Path(RESULTS)
    shown = root.relative_to(Path.cwd()) if str(root).startswith(str(Path.cwd())) else root
    print(f"outputs written to {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
