"""Main entry point for AR-HCF Modal Analysis GNN Training, Leave-Two-Designs-Out Unseen
Geometry Evaluation, and First-Iteration Shift Prediction.

Usage:
    python main.py

What this script does on every run:
  1. Loads all available design definitions and FEM optimization/eigenvalue logs from:
       - `designs/<Design>/geometry.json`
       - `optimization_logs/<Design>_gnn_eigenvalue_log.csv`
     (paths can be overridden via `ARHCF_DESIGNS_DIR` and `ARHCF_LOGS_DIR`).
  2. Converts each AR-HCF geometry into a physical 21-node-feature / 10-edge-feature
     Multi-Relational Graph with 360-deg azimuthal ray-cast optical invariants (`code/graph_builder.py`).
  3. Randomly selects TWO active designs (`left_out_designs`, configurable via `--num-holdout`)
     and leaves 100% of their data OUT when training the General GNN
     (`models/gnn_General_All_Designs.pt`), then tests how well the General GNN predicts
     zero-shot on those never-before-seen geometries.
  4. Trains all Design-Specific GNNs (`models/gnn_Design_01..N.pt`) and records Train,
     Validation, Test, and Unseen-Design losses at every epoch.
  5. Saves cleaned CSV datasets to `data/` and 9 diagnostic figures (including dedicated
     Left-Out Unseen Design plots and Linear/Log epoch loss curves per model) to `plots/`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
CODE_DIR = ROOT / "code"
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
PLOTS_DIR = ROOT / "plots"

# Ensure Matplotlib uses a writable local cache inside `code/.mplconfig`
MPL_DIR = CODE_DIR / ".mplconfig"
MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

VENV_DIR = CODE_DIR / ".venv"
VENV_PYTHON = VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

# Attach `code/` (and `code/.venv` site-packages only when running on that venv's Python)
VENV_SITE = VENV_DIR / "Lib" / "site-packages"
if (
    Path(sys.prefix).resolve() == VENV_DIR.resolve()
    and VENV_SITE.is_dir()
    and str(VENV_SITE) not in sys.path
):
    sys.path.insert(0, str(VENV_SITE))
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


def _reexec_in_venv_if_needed() -> None:
    """Re-launch under `code/.venv` if started with a different Python interpreter.

    Prevents ABI mismatches (e.g., Python 3.14 loading Python 3.12 PyTorch `.pyd` extensions).
    """
    if (
        VENV_PYTHON.is_file()
        and Path(sys.prefix).resolve() != VENV_DIR.resolve()
        and os.environ.get("_ARHCF_VENV_REEXEC") != "1"
    ):
        env = os.environ.copy()
        env["_ARHCF_VENV_REEXEC"] = "1"
        result = subprocess.run(
            [str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]],
            env=env,
        )
        raise SystemExit(result.returncode)


def print_summary_tables(quality_df, metrics_df, shifts_df, left_out_designs: list[str] | str):
    if isinstance(left_out_designs, str):
        held_list = [left_out_designs] if left_out_designs else []
    else:
        held_list = list(left_out_designs)
    held_set = set(held_list)
    held_banner = ", ".join(held_list) if held_list else "none"

    print("\n" + "=" * 116)
    print(f"1. SYNCHRONIZED SIMULATION DATA SUMMARY (HELD-OUT UNSEEN DESIGNS [{len(held_list)}]: {held_banner})")
    print("=" * 116)
    print(
        f"{'Design Name':<52} | {'Role in General GNN':<19} | {'Nodes':<5} | {'Edges':<5} | "
        f"{'Valid Evals':<11} | {'LP01 n_eff':<10} | {'LP11 (q/m3)':<14}"
    )
    print("-" * 120)
    for _, r in quality_df.iterrows():
        dname = str(r["design_name"])
        if dname in held_set:
            role = "HELD-OUT (UNSEEN)"
        elif int(r["valid_unique_evaluations"]) > 0:
            role = "SEEN (Train/Val)"
        else:
            role = "PENDING SIMS"
        n11_tot = int(r["valid_neff_lp11_count"])
        if "valid_neff_lp11_quad_count" in r and "valid_neff_lp11_mode3_count" in r:
            lp11_str = f"{n11_tot} ({int(r['valid_neff_lp11_quad_count'])}/{int(r['valid_neff_lp11_mode3_count'])})"
        else:
            lp11_str = str(n11_tot)
        print(
            f"{dname:<52} | {role:<19} | "
            f"{int(r['num_graph_nodes']):<5} | {int(r['num_graph_edges']):<5} | "
            f"{int(r['valid_unique_evaluations']):<11} | "
            f"{int(r['valid_neff_lp01_count']):<10} | {lp11_str:<14}"
        )

    print("\n" + "=" * 116)
    print("2. HELD-OUT TEST & ZERO-SHOT UNSEEN DESIGN PERFORMANCE")
    print("=" * 116)
    print(
        f"{'Model / Evaluation Scope':<54} | {'Test N':<6} | {'log10(CL) MAE':<13} | {'Pearson r':<9} | "
        f"{'LP01 n_eff MAE':<14} | {'LP01 Gain':<9} | {'LP11 n_eff MAE':<14}"
    )
    print("-" * 116)
    for _, r in metrics_df.iterrows():
        if int(r["n_test"]) == 0:
            continue
        mname = str(r["model_name"])
        if mname in ("General_GNN (Seen Slice)", "General_GNN (Unseen Slice)", "General_GNN (Zero-Shot Unseen All Slice)"):
            tag = "UNSEEN-ALL" if "All Slice" in mname else ("UNSEEN" if "Unseen" in mname else "Seen")
            mname = f"  -> {tag} Slice: {r['design_scope'][:31]}"
        cl_mae = f"{r['cl_log10_mae']:.4f}" if r["cl_log10_mae"] == r["cl_log10_mae"] else "-"
        cl_r = f"{r['cl_log10_pearson_r']:.3f}" if r.get("cl_log10_pearson_r") == r.get("cl_log10_pearson_r") else "-"
        n01_mae = f"{r['neff_lp01_mae']:.2e}" if r["neff_lp01_mae"] == r["neff_lp01_mae"] else "-"
        n01_gain = (
            f"{r['neff_lp01_improvement_factor']:.1f}x"
            if r["neff_lp01_improvement_factor"] == r["neff_lp01_improvement_factor"]
            else "-"
        )
        n11_mae = f"{r['neff_lp11_mae']:.2e}" if r["neff_lp11_mae"] == r["neff_lp11_mae"] else "-"
        print(
            f"{mname:<54} | {int(r['n_test']):<6} | {cl_mae:<13} | {cl_r:<9} | "
            f"{n01_mae:<14} | {n01_gain:<9} | {n11_mae:<14}"
        )

    print("\n" + "=" * 116)
    print(f"3. FIRST-ITERATION WARM-START EFFECTIVE INDICES (n_eff) & CONFINEMENT LOSS FOR ALL {len(shifts_df)} DESIGNS")
    print("=" * 116)
    print(
        f"{'Design Name':<48} | {'Cap LP01':<10} | {'GNN LP01':<10} | "
        f"{'Cap LP11':<10} | {'GNN LP11':<10} | {'Pred CL_FM [dB/km]':<18}"
    )
    print("-" * 116)
    for _, r in shifts_df.iterrows():
        label = f"* {r['design_name'][:46]}" if r["is_left_out_unseen"] else f"  {r['design_name'][:46]}"
        print(
            f"{label:<48} | "
            f"{r['capillary_nguess_lp01']:<10.6f} | {r['design_gnn_neff_lp01']:<10.6f} | "
            f"{r['capillary_nguess_lp11']:<10.6f} | {r['design_gnn_neff_lp11']:<10.6f} | "
            f"{r['design_gnn_pred_cl_fm_db_km']:<18.5f}"
        )
    print("  (* indicates randomly selected designs held out of General GNN training)")
    print("=" * 116 + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--num-holdout",
        type=int,
        default=2,
        help="Number of active designs to leave out of General GNN training (default: 2).",
    )
    parser.add_argument(
        "--holdout-design",
        default=None,
        help="Optional design substring (or comma-separated substrings) to leave out of General GNN.",
    )
    parser.add_argument(
        "--holdout-designs",
        nargs="+",
        default=None,
        help="Optional list of design substrings to leave out of General GNN.",
    )
    parser.add_argument(
        "--holdout-seed",
        type=int,
        default=None,
        help="Optional random seed for selecting the left-out designs (default: true random on each run).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip plot generation if only updating CSVs and model checkpoints.",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Regenerate all composite PNG and separate SVG/PDF plots from existing `data/` CSVs without retraining.",
    )
    args = parser.parse_args(argv)

    t0 = time.time()
    for folder in (CODE_DIR, DATA_DIR, MODELS_DIR, PLOTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    # Remove legacy plot #05 name if present so plots/ stays strictly clean with 01..09
    old_p5 = PLOTS_DIR / "05_training_curves_and_model_comparison.png"
    if old_p5.is_file():
        old_p5.unlink(missing_ok=True)

    if args.plots_only:
        import json
        import pandas as pd
        from data_sync import DESIGNS_DIR
        from plotting import generate_all_plots

        print("[Plots-Only Mode] Loading existing definitions and saved CSV results from `data/`...")
        definitions = {
            p.name: json.loads((p / "geometry.json").read_text(encoding="utf-8"))
            for p in sorted(DESIGNS_DIR.iterdir())
            if p.is_dir() and (p / "geometry.json").is_file()
        }
        quality_df = pd.read_csv(DATA_DIR / "data_quality_summary.csv")
        metrics_df = pd.read_csv(DATA_DIR / "model_metrics_summary.csv")
        combined_preds = pd.read_csv(DATA_DIR / "test_predictions_comparison.csv")
        unseen_df = pd.read_csv(DATA_DIR / "unseen_design_predictions.csv")
        shifts_df = pd.read_csv(DATA_DIR / "first_iteration_shifts_all_10_designs.csv")
        hist_df = pd.read_csv(DATA_DIR / "training_history.csv")

        left_out_rows = shifts_df[shifts_df["is_left_out_unseen"] == True]  # noqa: E712
        left_out_designs = sorted(str(d) for d in left_out_rows["design_name"].tolist())
        left_out_design = left_out_designs[0] if left_out_designs else ""

        results = dict(
            left_out_design=left_out_design,
            left_out_designs=left_out_designs,
            metrics_df=metrics_df,
            combined_preds=combined_preds,
            gen_pred_unseen_all=unseen_df[unseen_df["model_type"] == "General_GNN_ZeroShot_All"],
            gen_pred_unseen_test=unseen_df[unseen_df["model_type"] == "General_GNN_ZeroShot_Unseen"],
            unseen_design_supervised_all_pred=unseen_df[unseen_df["model_type"] == "Design_Specific_GNN_Supervised"],
            shifts_df=shifts_df,
            hist_df=hist_df,
        )
        generate_all_plots(definitions, results, PLOTS_DIR, verbose=True)
        print_summary_tables(quality_df, metrics_df, shifts_df, left_out_designs)
        print(f"Completed in {time.time() - t0:.1f}s.")
        return 0

    from data_sync import load_all_designs_and_data
    from plotting import generate_all_plots
    from trainer import train_and_evaluate_all_gnns

    print("[Step 1/3] Loading design definitions and FEM optimization logs...")
    definitions, clean_df, quality_df = load_all_designs_and_data(DATA_DIR, verbose=True)

    print(
        f"[Step 2/3] Building AR-HCF graphs and training General GNN "
        f"(Leave-{args.num_holdout}-Designs-Out) + Design-Specific GNNs..."
    )
    results = train_and_evaluate_all_gnns(
        definitions=definitions,
        clean_df=clean_df,
        data_dir=DATA_DIR,
        models_dir=MODELS_DIR,
        n_holdout=args.num_holdout,
        holdout_designs=args.holdout_designs,
        holdout_design=args.holdout_design,
        holdout_seed=args.holdout_seed,
        verbose=True,
    )

    if not args.no_plots:
        print("[Step 3/3] Rendering 9 composite PNG figures and separate SVG/PDF panels into `plots/`...")
        generate_all_plots(definitions, results, PLOTS_DIR, verbose=True)

    print_summary_tables(quality_df, results["metrics_df"], results["shifts_df"], results["left_out_designs"])
    print(f"Completed in {time.time() - t0:.1f}s.")
    print(f"  • Data CSVs saved to:   {DATA_DIR}")
    print(f"  • Model weights in:     {MODELS_DIR}")
    print(f"  • Figures saved to:     {PLOTS_DIR}")
    return 0


if __name__ == "__main__":
    _reexec_in_venv_if_needed()
    raise SystemExit(main())
