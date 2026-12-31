#!/usr/bin/env python3
"""Standalone 4-way warm-starter comparison for AR-HCF FEM modal analysis.

Compares the trained General GNN (zero-shot on its held-out unseen topology) against:
  1. Circular Marcatili-Schmeltzer capillary estimate (inscribed core radius).
  2. Existing azimuthal L^-3 ray-cast effective-radius estimate (reused verbatim).
  3. Ridge regressor predicting a correction to the ray-cast real effective index from
     the existing 16 global geometry descriptors (scaler & regressor fit strictly on
     `train_seen`, regularization `alpha` selected strictly on `val_seen`, using the
     exact same split as `General_GNN`).

Usage:
    python main.py                        # Full offline + 160-geometry closed-loop FEM benchmark + plots
    python main.py --n-geometries 160 --workers 6 --threads 6
    python main.py --offline-only         # Fit Ridge, evaluate offline splits, skip NGSolve solves
    python main.py --plots-only           # Recompute summaries & vector plots from cached CSVs
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
GNN_DIR = PROJECT_ROOT / "GNN"
TR_DIR = PROJECT_ROOT / "Time reduction"
CODE_DIR = ROOT / "code"
DATA_DIR = ROOT / "data"
PLOTS_DIR = ROOT / "plots"

MPL_DIR = CODE_DIR / ".mplconfig"
MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

VENV_DIR = GNN_DIR / "code" / ".venv"
VENV_PYTHON = VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _reexec_in_venv_if_needed() -> None:
    if (
        VENV_PYTHON.is_file()
        and Path(sys.prefix).resolve() != VENV_DIR.resolve()
        and os.environ.get("_ARHCF_WS_VENV_REEXEC") != "1"
    ):
        env = os.environ.copy()
        env["_ARHCF_WS_VENV_REEXEC"] = "1"
        res = subprocess.run(
            [str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]],
            env=env,
        )
        raise SystemExit(res.returncode)


def _attach_paths() -> None:
    for p in (str(TR_DIR / "code" / "fem"), str(TR_DIR / "code"), str(GNN_DIR / "code"), str(CODE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--n-geometries",
        type=int,
        default=160,
        help="Number of valid newly sampled unseen-design geometries to benchmark (default: 160).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Parallel NGSolve worker processes (default: 6).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=6,
        help="NGSolve threads per worker process (default: 6).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261217,
        help="Base random seed for sampling brand-new unseen geometries (default: 20261217).",
    )
    parser.add_argument(
        "--no-prod-k3",
        action="store_true",
        help="Skip the extra unmodified production Marcatili (k=3, ncv=20) solve when k=2 succeeds.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Discard cached FEM benchmark CSV for this design and run from scratch.",
    )
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Run only Ridge fitting and offline dataset evaluation (skip NGSolve FEM solves).",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Recompute summaries and regenerate plots from existing CSVs in `data/`.",
    )
    args = parser.parse_args(argv)

    _attach_paths()
    for folder in (DATA_DIR, PLOTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    from analysis import (
        compute_fem_summaries,
        compute_per_design_fem_summaries,
        generate_all_plots,
        print_full_summary,
        write_markdown_summary,
    )
    from benchmark import run_warm_start_fem_benchmark
    from geometry_sampler import (
        load_sampled_geometries_csv,
        sample_unseen_feasible_geometries,
        save_sampled_geometries_csv,
    )
    from warm_starters import (
        evaluate_offline_warm_starters,
        fit_ridge_residual_model,
        load_general_gnn_and_split,
    )

    t0 = time.perf_counter()
    include_prod_k3 = not args.no_prod_k3
    meta_path = DATA_DIR / "run_metadata.json"

    if args.plots_only:
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing {meta_path} for --plots-only.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        left_out_designs = sorted(meta.get("left_out_designs") or [str(meta["left_out_design"])])
        design_name = left_out_designs[0]
        split_info = dict(meta["split_info"])
        ridge_01 = json.loads((DATA_DIR / "ridge_model_lp01.json").read_text(encoding="utf-8"))
        r11_path = DATA_DIR / "ridge_model_lp11.json"
        ridge_11 = json.loads(r11_path.read_text(encoding="utf-8")) if r11_path.is_file() else None
        offline_seen = pd.read_csv(DATA_DIR / "offline_predictions_seen_test.csv")
        offline_unseen = pd.read_csv(DATA_DIR / "offline_predictions_unseen_all.csv")
        offline_summary = pd.read_csv(DATA_DIR / "offline_metrics_summary.csv")
        cv_lp01 = pd.read_csv(DATA_DIR / "ridge_alpha_cv_lp01.csv")
        cv11_path = DATA_DIR / "ridge_alpha_cv_lp11.csv"
        cv_lp11 = pd.read_csv(cv11_path) if cv11_path.is_file() else None
        coef_df = pd.read_csv(DATA_DIR / "ridge_coefficients.csv")
        combined_csv = DATA_DIR / "results_warm_start_unseen_combined.csv"
        if combined_csv.is_file():
            fem_df = pd.read_csv(combined_csv)
        else:
            frames = []
            for dn in left_out_designs:
                rc = DATA_DIR / f"results_warm_start_unseen_{dn[:9]}.csv"
                if rc.is_file():
                    frames.append(pd.read_csv(rc))
            fem_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    else:
        print("=" * 106, flush=True)
        print("[Step 1/4] Loading General GNN checkpoint and reconstructing its exact split...", flush=True)
        _, model, scaler, splits, split_info = load_general_gnn_and_split(GNN_DIR)
        left_out_designs = sorted(split_info.get("left_out_designs") or [split_info["left_out_design"]])
        design_name = left_out_designs[0]
        ckpt_path = Path(split_info["checkpoint_path"])
        print(
            f"  Left-out unseen designs: {', '.join(left_out_designs)}\n"
            f"  Checkpoint SHA-256     : {split_info['checkpoint_sha256'][:16]}...\n"
            f"  Exact split            : train_seen={split_info['n_train']}, val_seen={split_info['n_val']}, "
            f"test_seen={split_info['n_test_seen']}, unseen_all={split_info['n_unseen_total']} "
            f"(persisted={split_info['used_persisted_split']})",
            flush=True,
        )

        print("\n[Step 2/4] Fitting Ridge residual baseline (scaler+Ridge on train_seen, alpha on val_seen)...", flush=True)
        ridge_01, cv_lp01, coef_01 = fit_ridge_residual_model(splits["train_seen"], splits["val_seen"], mode="lp01")
        (DATA_DIR / "ridge_model_lp01.json").write_text(json.dumps(ridge_01, indent=2) + "\n", encoding="utf-8")
        cv_lp01.to_csv(DATA_DIR / "ridge_alpha_cv_lp01.csv", index=False)
        print(
            f"  LP_01 Ridge: n_train={ridge_01['n_train']}, n_val={ridge_01['n_val']}, "
            f"alpha={ridge_01['alpha']:.4g}, val RMSE={ridge_01['best_val_rmse']*1e6:.2f} ppm, "
            f"val MAE={ridge_01['best_val_mae']*1e6:.2f} ppm",
            flush=True,
        )

        ridge_11 = None
        cv_lp11 = None
        coef_frames = [coef_01]
        try:
            ridge_11, cv_lp11, coef_11 = fit_ridge_residual_model(splits["train_seen"], splits["val_seen"], mode="lp11")
            (DATA_DIR / "ridge_model_lp11.json").write_text(json.dumps(ridge_11, indent=2) + "\n", encoding="utf-8")
            cv_lp11.to_csv(DATA_DIR / "ridge_alpha_cv_lp11.csv", index=False)
            coef_frames.append(coef_11)
            print(
                f"  LP_11 Ridge: n_train={ridge_11['n_train']}, n_val={ridge_11['n_val']}, "
                f"alpha={ridge_11['alpha']:.4g}, val RMSE={ridge_11['best_val_rmse']*1e6:.2f} ppm, "
                f"val MAE={ridge_11['best_val_mae']*1e6:.2f} ppm",
                flush=True,
            )
        except RuntimeError as exc:
            print(f"  [Notice] Skipping LP_11 Ridge fit: {exc}", flush=True)

        coef_df = pd.concat(coef_frames, ignore_index=True)
        coef_df.to_csv(DATA_DIR / "ridge_coefficients.csv", index=False)

        offline_seen, offline_unseen, offline_summary = evaluate_offline_warm_starters(
            model=model,
            scaler=scaler,
            splits=splits,
            ridge_01=ridge_01,
            ridge_11=ridge_11,
        )
        offline_seen.to_csv(DATA_DIR / "offline_predictions_seen_test.csv", index=False)
        offline_unseen.to_csv(DATA_DIR / "offline_predictions_unseen_all.csv", index=False)
        offline_summary.to_csv(DATA_DIR / "offline_metrics_summary.csv", index=False)

        # Free PyTorch model from main process before spawning NGSolve workers
        del model, scaler, splits

        # Split target geometry count evenly across all held-out designs (e.g., 160 -> 80 + 80)
        n_hd = len(left_out_designs)
        base_n, rem_n = divmod(int(args.n_geometries), n_hd)
        per_design_targets = {
            dn: base_n + (1 if idx_d < rem_n else 0)
            for idx_d, dn in enumerate(left_out_designs)
        }

        expected_result_files = {f"results_warm_start_unseen_{dn[:9]}.csv" for dn in left_out_designs}
        expected_sample_files = {f"sampled_geometries_warm_start_unseen_{dn[:9]}.csv" for dn in left_out_designs}
        if len(left_out_designs) > 1:
            expected_result_files.add("results_warm_start_unseen_combined.csv")

        # Check whether existing results CSVs belong to the exact same GNN checkpoint, held-out set & Ridge model
        can_resume = not args.no_resume
        if can_resume and meta_path.is_file():
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            prev_designs = sorted(prev_meta.get("left_out_designs") or [prev_meta.get("left_out_design", "")])
            same_ckpt = prev_meta.get("checkpoint_sha256") == split_info["checkpoint_sha256"]
            same_designs = prev_designs == left_out_designs
            same_targets = prev_meta.get("per_design_targets") == per_design_targets
            same_prod = bool(prev_meta.get("include_prod_k3", True)) == include_prod_k3
            same_alpha = abs(float(prev_meta.get("ridge_alpha_lp01", -1.0)) - float(ridge_01["alpha"])) < 1e-12
            if not (same_ckpt and same_designs and same_targets and same_prod and same_alpha):
                print(
                    "  [Cache] Existing FEM benchmark CSVs were generated with a different checkpoint/holdout/config; "
                    "starting fresh to avoid mixing results.",
                    flush=True,
                )
                can_resume = False
        elif not meta_path.is_file():
            can_resume = False

        # Clean up stale per-design CSVs from earlier runs with different holdout designs
        for old_p in DATA_DIR.glob("results_warm_start_unseen_*.csv"):
            if old_p.name not in expected_result_files:
                old_p.unlink(missing_ok=True)
        for old_p in DATA_DIR.glob("sampled_geometries_warm_start_unseen_*.csv"):
            if old_p.name not in expected_sample_files:
                old_p.unlink(missing_ok=True)
        if len(left_out_designs) <= 1:
            (DATA_DIR / "results_warm_start_unseen_combined.csv").unlink(missing_ok=True)

        meta_record = dict(
            updated_at_utc=datetime.now(timezone.utc).isoformat(),
            left_out_design=design_name,
            left_out_designs=left_out_designs,
            per_design_targets=per_design_targets,
            checkpoint_path=str(ckpt_path),
            checkpoint_sha256=split_info["checkpoint_sha256"],
            ridge_alpha_lp01=float(ridge_01["alpha"]),
            ridge_alpha_lp11=float(ridge_11["alpha"]) if ridge_11 is not None else None,
            n_geometries_target=int(args.n_geometries),
            workers=int(args.workers),
            threads=int(args.threads),
            seed=int(args.seed),
            include_prod_k3=include_prod_k3,
            split_info=split_info,
        )
        meta_path.write_text(json.dumps(meta_record, indent=2) + "\n", encoding="utf-8")

        if args.offline_only:
            print("\n[Step 3/4] Skipping closed-loop NGSolve FEM solves (--offline-only).", flush=True)
            fem_df = pd.DataFrame()
        else:
            print(
                f"\n[Step 3/4] Running 4-way closed-loop FEM benchmark across {len(left_out_designs)} unseen "
                f"design(s) ({per_design_targets}, total={args.n_geometries}, workers={args.workers}, "
                f"threads={args.threads}, prod_k3={include_prod_k3})...",
                flush=True,
            )
            fem_frames: list[pd.DataFrame] = []
            for idx_d, dn in enumerate(left_out_designs):
                target_n = int(per_design_targets[dn])
                d_seed = int(args.seed) + idx_d * 1009
                samples_csv = DATA_DIR / f"sampled_geometries_warm_start_unseen_{dn[:9]}.csv"
                results_csv = DATA_DIR / f"results_warm_start_unseen_{dn[:9]}.csv"
                n_buffer = max(target_n + 25, int(round(target_n * 1.45)))

                print(
                    f"\n  --- [{idx_d + 1}/{len(left_out_designs)}] Unseen design: {dn} "
                    f"(target N={target_n}, seed={d_seed}) ---",
                    flush=True,
                )
                if can_resume and samples_csv.is_file():
                    samples = load_sampled_geometries_csv(samples_csv)
                    if len(samples) < n_buffer:
                        _, samples, audit = sample_unseen_feasible_geometries(
                            design_name=dn,
                            n_samples=n_buffer,
                            seed=d_seed,
                            max_attempts=max(600000, n_buffer * 2500),
                        )
                        save_sampled_geometries_csv(samples, samples_csv)
                        print(
                            f"  [Sampler] Sampled {audit['n_sampled']} unseen feasible geometries "
                            f"(history vectors={audit['historical_unique_vectors']}, "
                            f"feasibility={100.0*audit['feasibility_rate']:.1f}%, "
                            f"min_dist={audit['global_min_dist_to_history']:.4f}).",
                            flush=True,
                        )
                    else:
                        print(f"  [Sampler] Reloaded {len(samples)} cached geometries from {samples_csv.name}.", flush=True)
                else:
                    _, samples, audit = sample_unseen_feasible_geometries(
                        design_name=dn,
                        n_samples=n_buffer,
                        seed=d_seed,
                        max_attempts=max(600000, n_buffer * 2500),
                    )
                    save_sampled_geometries_csv(samples, samples_csv)
                    print(
                        f"  [Sampler] Sampled {audit['n_sampled']} unseen feasible geometries "
                        f"(history vectors={audit['historical_unique_vectors']}, "
                        f"feasibility={100.0*audit['feasibility_rate']:.1f}%, "
                        f"min_dist={audit['global_min_dist_to_history']:.4f}).",
                        flush=True,
                    )

                d_fem_df = run_warm_start_fem_benchmark(
                    design_name=dn,
                    checkpoint_path=ckpt_path,
                    ridge_lp01_artifact=ridge_01,
                    samples_csv=samples_csv,
                    results_csv=results_csv,
                    initial_samples=samples,
                    target_ok_count=target_n,
                    workers=args.workers,
                    ngs_threads=args.threads,
                    seed=d_seed,
                    include_prod_k3=include_prod_k3,
                    resume=can_resume,
                    verbose=True,
                )
                fem_frames.append(d_fem_df)

            fem_df = pd.concat(fem_frames, ignore_index=True) if fem_frames else pd.DataFrame()
            if len(left_out_designs) > 1 and len(fem_df) > 0:
                fem_df.to_csv(DATA_DIR / "results_warm_start_unseen_combined.csv", index=False)

    print("\n[Step 4/4] Computing pooled & per-design statistical summaries and generating plots...", flush=True)
    if len(fem_df) > 0:
        fem_summary, fem_pairwise, friedman_df = compute_fem_summaries(fem_df)
        fem_summary.to_csv(DATA_DIR / "fem_summary_by_method.csv", index=False)
        fem_pairwise.to_csv(DATA_DIR / "fem_pairwise_comparisons.csv", index=False)
        friedman_df.to_csv(DATA_DIR / "fem_friedman_tests.csv", index=False)

        per_summary, per_pairwise, per_friedman = compute_per_design_fem_summaries(fem_df, left_out_designs)
        if len(per_summary) > 0:
            per_summary.to_csv(DATA_DIR / "fem_summary_by_method_per_design.csv", index=False)
        if len(per_pairwise) > 0:
            per_pairwise.to_csv(DATA_DIR / "fem_pairwise_comparisons_per_design.csv", index=False)
        if len(per_friedman) > 0:
            per_friedman.to_csv(DATA_DIR / "fem_friedman_tests_per_design.csv", index=False)
    else:
        fem_summary, fem_pairwise, friedman_df = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        per_summary, per_pairwise = pd.DataFrame(), pd.DataFrame()

    saved_plots = generate_all_plots(
        design_name=left_out_designs,
        offline_seen=offline_seen,
        offline_unseen=offline_unseen,
        offline_summary=offline_summary,
        cv_lp01=cv_lp01,
        cv_lp11=cv_lp11,
        coef_df=coef_df,
        fem_df=fem_df,
        fem_summary=fem_summary,
        fem_pairwise=fem_pairwise,
        plots_dir=PLOTS_DIR,
        per_design_summary=per_summary,
    )

    summary_md = write_markdown_summary(
        out_path=ROOT / "warm_start_comparison_summary.md",
        left_out_designs=left_out_designs,
        split_info=split_info,
        ridge_01=ridge_01,
        ridge_11=ridge_11,
        offline_summary=offline_summary,
        fem_summary=fem_summary,
        fem_pairwise=fem_pairwise,
        friedman_df=friedman_df,
        per_design_summary=per_summary,
        per_design_pairwise=per_pairwise,
        fem_df=fem_df,
    )

    print_full_summary(
        design_name=left_out_designs,
        split_info=split_info,
        ridge_01=ridge_01,
        ridge_11=ridge_11,
        offline_summary=offline_summary,
        fem_summary=fem_summary,
        fem_pairwise=fem_pairwise,
        friedman_df=friedman_df,
        per_design_summary=per_summary,
    )

    elapsed_min = (time.perf_counter() - t0) / 60.0
    print(f"Completed in {elapsed_min:.2f} min.", flush=True)
    print(f"  Data CSVs  : {DATA_DIR}", flush=True)
    print(f"  Summary MD : {summary_md}", flush=True)
    for p in saved_plots:
        print(f"  Plot saved : {p}", flush=True)
    return 0


if __name__ == "__main__":
    _reexec_in_venv_if_needed()
    raise SystemExit(main())
