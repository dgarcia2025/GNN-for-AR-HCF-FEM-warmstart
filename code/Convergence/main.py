"""Main entry point for AR-HCF Bayesian Optimization & Adjoint Convergence + Variability Analysis.

Usage:
    python main.py

What this script does on every run:
  1. Dynamically discovers all available AR-HCF designs in `designs/` and loads their
     Bayesian/Adjoint optimization logs from `optimization_logs/`.
  2. Computes detailed convergence metrics and statistical variability summaries
     (dispersion, quantiles, CV, MAD, skewness, quartile exploration decay, solver
     reliability rates, runtime spread, and normalized parameter variation/sensitivity)
     and writes clean CSV tables into `data/`.
  3. Generates per-design Bayesian + Adjoint convergence dashboards (`plots/per_design/`)
     and cross-design overview & statistical variability figures (`plots/`).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
CODE_DIR = ROOT / "code"
DATA_DIR = ROOT / "data"
PLOTS_DIR = ROOT / "plots"

# Keep Matplotlib cache inside `Convergence/code/.mplconfig` so `Convergence/` has only `main.py`
MPL_DIR = CODE_DIR / ".mplconfig"
MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

# Attach `Convergence/code/` and the workspace `.venv` site-packages if present
PROJECT_VENV_SITE = ROOT.parent / "GNN" / "code" / ".venv" / "Lib" / "site-packages"
if PROJECT_VENV_SITE.is_dir() and str(PROJECT_VENV_SITE) not in sys.path:
    sys.path.insert(0, str(PROJECT_VENV_SITE))
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--designs-dir",
        type=Path,
        default=None,
        help="Optional override path to the live Designs/<Design>/ campaign folder.",
    )
    parser.add_argument(
        "--no-drive",
        action="store_true",
        help="Skip Google Drive sync and use only local simulation logs and cached Drive CSVs.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip figure rendering and only update statistical CSV summaries and console output.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress step-by-step progress notices (still prints final summary tables).",
    )
    args = parser.parse_args(argv)

    verbose = not args.quiet
    t0 = time.time()

    for folder in (CODE_DIR, DATA_DIR, PLOTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    from data_loader import load_campaign_data
    from plotting import generate_all_plots
    from stats_analysis import compute_all_statistics, print_statistical_report

    if verbose:
        print("[Step 1/3] Discovering designs and synchronizing live Bayesian/Adjoint logs...")

    fallback_raw_dirs = [
        ROOT.parent.parent / "optimization_logs",
        ROOT.parent / "GNN" / "data" / "raw_drive_logs",
    ]
    campaign_data = load_campaign_data(
        data_dir=DATA_DIR,
        designs_dir=args.designs_dir,
        fallback_raw_dirs=fallback_raw_dirs,
        enable_drive=not args.no_drive,
        verbose=verbose,
    )

    if verbose:
        print(
            f"  • Discovered {len(campaign_data['design_names'])} designs "
            f"({len(campaign_data['active_designs'])} active, "
            f"{len(campaign_data['pending_designs'])} pending), "
            f"{len(campaign_data['all_logs_df'])} total evaluations."
        )
        print("[Step 2/3] Computing convergence metrics and statistical variability tables...")

    stats_bundle = compute_all_statistics(campaign_data, DATA_DIR)

    if not args.no_plots:
        if verbose:
            print("[Step 3/3] Generating convergence and statistical variability plots into `plots/`...")
        generate_all_plots(campaign_data, stats_bundle, PLOTS_DIR, verbose=verbose)
    elif verbose:
        print("[Step 3/3] Skipped plotting (--no-plots).")

    print_statistical_report(campaign_data, stats_bundle)

    if verbose:
        print(f"Completed in {time.time() - t0:.1f}s.")
        print(f"  • Synchronized & statistical CSVs in: {DATA_DIR}")
        if not args.no_plots:
            print(f"  • Figures saved in:                  {PLOTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
