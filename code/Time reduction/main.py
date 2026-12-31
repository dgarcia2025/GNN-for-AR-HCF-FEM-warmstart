"""Main entry point for GNN First-Iteration FEM Modal Analysis Time-Reduction Benchmark.

Usage:
    python main.py                                  # Run both 100-geometry benchmarks (Specific + General Unseen)
    python main.py --n-geometries 100 --workers 3 --threads 8
    python main.py --plots-only                     # Recompute summaries & vector plots from saved CSVs

What this script does:
  1. Uses the self-contained full-vector FEM modal solver in `code/fem/`.
  2. Samples 100 brand-new feasible geometries strictly disjoint from ALL train, validation,
     test, and raw historical simulation logs for two regimes:
       (A) Design-Specific GNN (`models/gnn_Design_05_Pentagonal_Twin_Ear_With_Jacket_Rods.pt`)
           evaluated on 100 unseen parameterizations of `Design_05_Pentagonal_Twin_Ear_With_Jacket_Rods`.
       (B) General GNN (`models/gnn_General_All_Designs.pt`) evaluated zero-shot on 100 unseen
           parameterizations of its held-out unseen topology (`Design_01_Pentagonal_Tripod_Nested`).
  3. Runs paired Normal (Marcatili capillary shift) vs. GNN first-iteration shift FEM solves
     on the identical mesh, polynomial order (order=2), and sparse Cholesky solver across both:
       - Unmodified production settings (`k=3, ncv=20`, exact `evaluate_geometry.py`), and
       - Targeted LP01 Krylov settings (`k=2, ncv=8`), plus adaptive `k=10` fallback on misses.
  4. Saves raw per-geometry CSVs and statistical summaries to `data/` and 5 vector PDF/PNG figures to `plots/`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
GNN_DIR = PROJECT_ROOT / "GNN"
CODE_DIR = ROOT / "code"
FEM_DIR = CODE_DIR / "fem"
DATA_DIR = ROOT / "data"
PLOTS_DIR = ROOT / "plots"
MODELS_DIR = GNN_DIR / "models"

MPL_DIR = CODE_DIR / ".mplconfig"
MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

VENV_DIR = GNN_DIR / "code" / ".venv"
VENV_PYTHON = VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _reexec_in_venv_if_needed() -> None:
    if (
        VENV_PYTHON.is_file()
        and Path(sys.prefix).resolve() != VENV_DIR.resolve()
        and os.environ.get("_ARHCF_TR_VENV_REEXEC") != "1"
    ):
        env = os.environ.copy()
        env["_ARHCF_TR_VENV_REEXEC"] = "1"
        result = subprocess.run(
            [str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]],
            env=env,
        )
        raise SystemExit(result.returncode)


def _attach_paths() -> None:
    for p in (str(FEM_DIR), str(CODE_DIR), str(GNN_DIR / "code")):
        if p not in sys.path:
            sys.path.insert(0, p)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n-geometries",
        type=int,
        default=100,
        help="Number of unseen feasible geometries to benchmark per experiment (default: 100).",
    )
    parser.add_argument(
        "--specific-design",
        default="Design_05_Pentagonal_Twin_Ear_With_Jacket_Rods",
        help="Design name for Experiment 1 (Design-Specific GNN).",
    )
    parser.add_argument(
        "--unseen-design",
        default=None,
        help="Unseen topology for Experiment 2 (General GNN). Defaults to left_out_design inside gnn_General_All_Designs.pt.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Parallel worker processes (default: 3).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="NGSolve threads per worker process (default: 8).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261126,
        help="Base random seed for sampling brand-new unseen geometries.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Discard cached CSV rows and re-run from scratch.",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Skip FEM simulations and regenerate summary tables & plots from existing `data/` CSVs.",
    )
    parser.add_argument(
        "--only",
        choices=["all", "specific", "general"],
        default="all",
        help="Run both experiments or only one subset.",
    )
    args = parser.parse_args(argv)

    _attach_paths()
    for folder in (DATA_DIR, PLOTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    from analysis import compute_experiment_summary, generate_all_plots, print_summary_report
    from benchmark_runner import run_benchmark_experiment
    from geometry_sampler import (
        load_design_definition,
        load_sampled_geometries_csv,
        sample_unseen_feasible_geometries,
        save_sampled_geometries_csv,
    )
    from gnn_predictor import inspect_general_holdout_design

    t0 = time.perf_counter()
    unseen_design = args.unseen_design or inspect_general_holdout_design(MODELS_DIR)
    specific_design = args.specific_design

    specific_ckpt = MODELS_DIR / f"gnn_{specific_design}.pt"
    general_ckpt = MODELS_DIR / "gnn_General_All_Designs.pt"

    exp_configs = []
    if args.only in ("all", "specific"):
        exp_configs.append(
            dict(
                key="specific",
                label="Specific GNN (Seen Topology)",
                short_title=f"Specific GNN ({specific_design[:9]})",
                model_desc=specific_ckpt.name,
                design_name=specific_design,
                checkpoint_path=specific_ckpt,
                samples_csv=DATA_DIR / f"sampled_geometries_specific_{specific_design[:9]}.csv",
                results_csv=DATA_DIR / f"results_specific_{specific_design[:9]}.csv",
                seed=args.seed + 101,
            )
        )
    if args.only in ("all", "general"):
        exp_configs.append(
            dict(
                key="general_unseen",
                label="General GNN (Unseen Topology)",
                short_title=f"General GNN (Unseen {unseen_design[:9]})",
                model_desc=general_ckpt.name,
                design_name=unseen_design,
                checkpoint_path=general_ckpt,
                samples_csv=DATA_DIR / f"sampled_geometries_general_unseen_{unseen_design[:9]}.csv",
                results_csv=DATA_DIR / f"results_general_unseen_{unseen_design[:9]}.csv",
                seed=args.seed + 202,
            )
        )

    results_for_analysis = []
    summary_rows = []

    for cfg in exp_configs:
        print("\n" + "=" * 100, flush=True)
        print(f"[{cfg['label']}] Design: {cfg['design_name']} | Model: {cfg['model_desc']}", flush=True)
        print("=" * 100, flush=True)

        if args.plots_only:
            if not cfg["results_csv"].is_file():
                raise FileNotFoundError(f"Missing results CSV for --plots-only: {cfg['results_csv']}")
            df_res = pd.read_csv(cfg["results_csv"])
        else:
            # Sample with +20% buffer so any mesh exceeding maximum_dofs still yields target N valid geometries
            n_buffer = max(args.n_geometries + 15, int(round(args.n_geometries * 1.20)))
            if not args.no_resume and cfg["samples_csv"].is_file():
                definition, _ = load_design_definition(cfg["design_name"])
                samples = load_sampled_geometries_csv(cfg["samples_csv"])
                if len(samples) < n_buffer:
                    definition, samples, audit = sample_unseen_feasible_geometries(
                        design_name=cfg["design_name"],
                        n_samples=n_buffer,
                        seed=cfg["seed"],
                    )
                    save_sampled_geometries_csv(samples, cfg["samples_csv"])
                    print(
                        f"  [Sampler] Sampled {audit['n_sampled']} unseen feasible geometries "
                        f"(historical vectors checked: {audit['historical_unique_vectors']}, "
                        f"min dist to history: {audit['global_min_dist_to_history']:.4f})",
                        flush=True,
                    )
                else:
                    print(
                        f"  [Sampler] Reloaded {len(samples)} cached unseen geometries from {cfg['samples_csv'].name}",
                        flush=True,
                    )
            else:
                definition, samples, audit = sample_unseen_feasible_geometries(
                    design_name=cfg["design_name"],
                    n_samples=n_buffer,
                    seed=cfg["seed"],
                )
                save_sampled_geometries_csv(samples, cfg["samples_csv"])
                print(
                    f"  [Sampler] Sampled {audit['n_sampled']} unseen feasible geometries "
                    f"(historical vectors checked: {audit['historical_unique_vectors']}, "
                    f"feasibility rate: {100.0 * audit['feasibility_rate']:.1f}%, "
                    f"min dist to train/val/test/logs: {audit['global_min_dist_to_history']:.4f})",
                    flush=True,
                )

            df_res = run_benchmark_experiment(
                experiment_name=cfg["key"],
                design_name=cfg["design_name"],
                checkpoint_path=cfg["checkpoint_path"],
                definition=definition,
                samples=samples,
                results_csv=cfg["results_csv"],
                target_ok_count=args.n_geometries,
                workers=args.workers,
                ngs_threads=args.threads,
                resume=not args.no_resume,
                verbose=True,
            )

        results_for_analysis.append((cfg["key"], cfg["short_title"], df_res))
        summary_rows.append(compute_experiment_summary(df_res, cfg["label"], cfg["model_desc"]))

    summary_df = pd.DataFrame(summary_rows)
    summary_path = DATA_DIR / "summary_statistics.csv"
    summary_df.to_csv(summary_path, index=False)

    saved_plots = generate_all_plots(results_for_analysis, PLOTS_DIR)
    print_summary_report(summary_df)

    elapsed_min = (time.perf_counter() - t0) / 60.0
    print(f"Completed in {elapsed_min:.2f} min.", flush=True)
    print(f"  Summary CSV : {summary_path}", flush=True)
    for p in saved_plots:
        print(f"  Plot saved  : {p}", flush=True)
    return 0


if __name__ == "__main__":
    _reexec_in_venv_if_needed()
    raise SystemExit(main())
