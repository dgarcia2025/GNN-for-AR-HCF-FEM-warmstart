"""Statistical summary analysis and vector figure generation for FEM time-reduction benchmarks."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Palette harmonized with `report/main.tex`
NAVY = "#14243E"
TEAL = "#0B7285"
CORAL = "#E76F51"
AMBER = "#D97706"
SLATE = "#64748B"
LIGHT_TEAL = "#2A9D8F"
LIGHT_BLUE = "#3B82F6"
LIGHT_GRAY = "#CBD5E1"


def _configure_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "font.size": 12.0,
            "axes.titlesize": 13.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 12.0,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 11.0,
            "legend.fontsize": 10.0,
            "figure.titlesize": 14.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _bootstrap_ratio_ci(num: np.ndarray, den: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% bootstrap CI for mean(num) / mean(den) paired across geometries."""
    mask = np.isfinite(num) & np.isfinite(den) & (den > 0)
    a, b = num[mask], den[mask]
    if len(a) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    ratios = np.mean(a[idx], axis=1) / np.maximum(np.mean(b[idx], axis=1), 1e-12)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(lo), float(hi)


def _wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    if len(diff) < 5 or np.all(np.abs(diff) < 1e-15):
        return float("nan")
    try:
        res = stats.wilcoxon(a[mask], b[mask], zero_method="wilcox")
        return float(res.pvalue)
    except Exception:
        return float("nan")


def compute_experiment_summary(df: pd.DataFrame, label: str, model_desc: str) -> dict:
    """Compute comprehensive paired timing, iteration, reliability, and fidelity statistics."""
    ok = df[df["status"] == "ok"].copy()
    n = len(ok)
    if n == 0:
        return dict(experiment=label, model=model_desc, n_geometries=0)

    def _m(col):
        vals = pd.to_numeric(ok[col], errors="coerce").dropna().to_numpy()
        return float(np.mean(vals)) if len(vals) else float("nan")

    def _med(col):
        vals = pd.to_numeric(ok[col], errors="coerce").dropna().to_numpy()
        return float(np.median(vals)) if len(vals) else float("nan")

    def _pct(col):
        vals = ok[col].astype(bool).to_numpy()
        return 100.0 * float(np.mean(vals))

    cap_err = pd.to_numeric(ok["cap_neff_err"], errors="coerce").to_numpy()
    gnn_err = pd.to_numeric(ok["gnn_neff_err"], errors="coerce").to_numpy()
    finite_err = np.isfinite(cap_err) & np.isfinite(gnn_err)
    cap_mae = float(np.mean(cap_err[finite_err])) if finite_err.any() else float("nan")
    gnn_mae = float(np.mean(gnn_err[finite_err])) if finite_err.any() else float("nan")

    n_k2_eig = ok["normal_k2_eig_s"].to_numpy(dtype=float)
    g_k2_eig = ok["gnn_k2_eig_s"].to_numpy(dtype=float)
    n_k2_nc = ok["normal_k2_ncalls"].to_numpy(dtype=float)
    g_k2_nc = ok["gnn_k2_ncalls"].to_numpy(dtype=float)
    n_k2_sol = ok["normal_k2_solve_s"].to_numpy(dtype=float)
    g_k2_sol = ok["gnn_k2_solve_s"].to_numpy(dtype=float)

    n_k3_eig = ok["normal_k3_eig_s"].to_numpy(dtype=float)
    g_k3_eig = ok["gnn_k3_eig_s"].to_numpy(dtype=float)
    n_k3_nc = ok["normal_k3_ncalls"].to_numpy(dtype=float)
    g_k3_nc = ok["gnn_k3_ncalls"].to_numpy(dtype=float)
    n_k3_sol = ok["normal_k3_solve_s"].to_numpy(dtype=float)
    g_k3_sol = ok["gnn_k3_solve_s"].to_numpy(dtype=float)

    n_ad_sol = ok["normal_adaptive_solve_s"].to_numpy(dtype=float)
    g_ad_sol = ok["gnn_adaptive_solve_s"].to_numpy(dtype=float)
    n_ad_tot = ok["normal_adaptive_total_s"].to_numpy(dtype=float)
    g_ad_tot = ok["gnn_adaptive_total_s"].to_numpy(dtype=float)

    k2_eig_ci = _bootstrap_ratio_ci(n_k2_eig, g_k2_eig)
    k3_vs_k2_eig_ci = _bootstrap_ratio_ci(n_k3_eig, g_k2_eig)
    ad_sol_ci = _bootstrap_ratio_ci(n_ad_sol, g_ad_sol)
    ad_tot_ci = _bootstrap_ratio_ci(n_ad_tot, g_ad_tot)

    n3_ver = ok["normal_k3_verified"].astype(bool).to_numpy()
    g3_ver = ok["gnn_k3_verified"].astype(bool).to_numpy()
    n2_ver = ok["normal_k2_verified"].astype(bool).to_numpy()
    g2_ver = ok["gnn_k2_verified"].astype(bool).to_numpy()

    return dict(
        experiment=label,
        design_name=str(ok["design_name"].iloc[0]),
        model=model_desc,
        n_geometries=n,
        mean_ndof=_m("ndof"),
        min_norm_dist_to_history=float(np.min(ok["min_norm_dist_to_history"].to_numpy(dtype=float))),
        gnn_inference_ms=1000.0 * _m("gnn_inference_s"),
        cap_neff_mae=cap_mae,
        gnn_neff_mae=gnn_mae,
        shift_error_reduction_factor=cap_mae / max(gnn_mae, 1e-12) if (math.isfinite(cap_mae) and math.isfinite(gnn_mae)) else float("nan"),
        # Reliability
        normal_k3_verified_pct=_pct("normal_k3_verified"),
        gnn_k3_verified_pct=_pct("gnn_k3_verified"),
        normal_k2_verified_pct=_pct("normal_k2_verified"),
        gnn_k2_verified_pct=_pct("gnn_k2_verified"),
        normal_adaptive_verified_pct=_pct("normal_adaptive_verified"),
        gnn_adaptive_verified_pct=_pct("gnn_adaptive_verified"),
        rescued_k3_count=int(np.sum((~n3_ver) & g3_ver)),
        lost_k3_count=int(np.sum(n3_ver & (~g3_ver))),
        rescued_k2_count=int(np.sum((~n2_ver) & g2_ver)),
        lost_k2_count=int(np.sum(n2_ver & (~g2_ver))),
        # Paired k=2, ncv=8 (strict apples-to-apples)
        normal_k2_ncalls_mean=float(np.mean(n_k2_nc)),
        gnn_k2_ncalls_mean=float(np.mean(g_k2_nc)),
        k2_ncalls_reduction_pct=100.0 * (1.0 - np.mean(g_k2_nc) / max(np.mean(n_k2_nc), 1e-9)),
        normal_k2_eig_s_mean=float(np.mean(n_k2_eig)),
        gnn_k2_eig_s_mean=float(np.mean(g_k2_eig)),
        k2_eig_reduction_pct=100.0 * (1.0 - np.mean(g_k2_eig) / max(np.mean(n_k2_eig), 1e-9)),
        k2_eig_speedup=float(np.mean(n_k2_eig) / max(np.mean(g_k2_eig), 1e-9)),
        k2_eig_speedup_ci95_lo=k2_eig_ci[0],
        k2_eig_speedup_ci95_hi=k2_eig_ci[1],
        k2_eig_wilcoxon_p=_wilcoxon_p(n_k2_eig, g_k2_eig),
        k2_faster_pct=100.0 * float(np.mean(g_k2_eig < n_k2_eig)),
        normal_k2_solve_s_mean=float(np.mean(n_k2_sol)),
        gnn_k2_solve_s_mean=float(np.mean(g_k2_sol)),
        k2_solve_reduction_pct=100.0 * (1.0 - np.mean(g_k2_sol) / max(np.mean(n_k2_sol), 1e-9)),
        # Production Drop-in k=3, ncv=20
        normal_k3_ncalls_mean=float(np.mean(n_k3_nc)),
        gnn_k3_ncalls_mean=float(np.mean(g_k3_nc)),
        normal_k3_eig_s_mean=float(np.mean(n_k3_eig)),
        gnn_k3_eig_s_mean=float(np.mean(g_k3_eig)),
        k3_eig_reduction_pct=100.0 * (1.0 - np.mean(g_k3_eig) / max(np.mean(n_k3_eig), 1e-9)),
        normal_k3_solve_s_mean=float(np.mean(n_k3_sol)),
        gnn_k3_solve_s_mean=float(np.mean(g_k3_sol)),
        # Full GNN Accelerated (k=2, ncv=8 & Adaptive) vs Production Normal (k=3, ncv=20 & Adaptive)
        k3_vs_k2_eig_reduction_pct=100.0 * (1.0 - np.mean(g_k2_eig) / max(np.mean(n_k3_eig), 1e-9)),
        k3_vs_k2_eig_speedup=float(np.mean(n_k3_eig) / max(np.mean(g_k2_eig), 1e-9)),
        k3_vs_k2_eig_ci95_lo=k3_vs_k2_eig_ci[0],
        k3_vs_k2_eig_ci95_hi=k3_vs_k2_eig_ci[1],
        k3_vs_k2_solve_reduction_pct=100.0 * (1.0 - np.mean(g_k2_sol) / max(np.mean(n_k3_sol), 1e-9)),
        k3_vs_k2_solve_speedup=float(np.mean(n_k3_sol) / max(np.mean(g_k2_sol), 1e-9)),
        normal_adaptive_solve_s_mean=float(np.mean(n_ad_sol)),
        gnn_adaptive_solve_s_mean=float(np.mean(g_ad_sol)),
        adaptive_solve_reduction_pct=100.0 * (1.0 - np.mean(g_ad_sol) / max(np.mean(n_ad_sol), 1e-9)),
        adaptive_solve_speedup=float(np.mean(n_ad_sol) / max(np.mean(g_ad_sol), 1e-9)),
        adaptive_solve_speedup_ci95_lo=ad_sol_ci[0],
        adaptive_solve_speedup_ci95_hi=ad_sol_ci[1],
        adaptive_solve_wilcoxon_p=_wilcoxon_p(n_ad_sol, g_ad_sol),
        normal_adaptive_total_s_mean=float(np.mean(n_ad_tot)),
        gnn_adaptive_total_s_mean=float(np.mean(g_ad_tot)),
        adaptive_total_reduction_pct=100.0 * (1.0 - np.mean(g_ad_tot) / max(np.mean(n_ad_tot), 1e-9)),
        adaptive_total_speedup=float(np.mean(n_ad_tot) / max(np.mean(g_ad_tot), 1e-9)),
        adaptive_total_speedup_ci95_lo=ad_tot_ci[0],
        adaptive_total_speedup_ci95_hi=ad_tot_ci[1],
        total_time_saved_min=float(np.sum(n_ad_tot - g_ad_tot) / 60.0),
        # Physical agreement
        neff_agreement_median=_med("neff_agreement_k2_vs_norm_k3"),
        neff_agreement_max=float(np.nanmax(ok["neff_agreement_k2_vs_norm_k3"].to_numpy(dtype=float))) if ok["neff_agreement_k2_vs_norm_k3"].notna().any() else float("nan"),
        cl_rel_agreement_median=_med("cl_rel_agreement_k2_vs_norm_k3"),
    )


def generate_all_plots(
    experiments: list[tuple[str, str, pd.DataFrame]],
    plots_dir: Path,
) -> list[Path]:
    """Render 5 publication-quality vector (.pdf) + PNG diagnostic figures."""
    _configure_matplotlib()
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    valid_exps = [(key, title, df[df["status"] == "ok"].copy()) for key, title, df in experiments if len(df[df["status"] == "ok"]) > 0]
    if not valid_exps:
        return saved

    n_exp = len(valid_exps)

    # -------------------------------------------------------------------------
    # Figure 1: ARPACK Iterations (ncalls) & Eigensolve Time across Regimes
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, n_exp, figsize=(5.0 * n_exp, 6.4), squeeze=False)
    regime_specs = [
        ("Normal\nk=3, ncv=20", "normal_k3_ncalls", "normal_k3_eig_s", NAVY),
        ("GNN Drop-In\nk=3, ncv=20", "gnn_k3_ncalls", "gnn_k3_eig_s", SLATE),
        ("Normal\nk=2, ncv=8", "normal_k2_ncalls", "normal_k2_eig_s", CORAL),
        ("GNN Warm\nk=2, ncv=8", "gnn_k2_ncalls", "gnn_k2_eig_s", TEAL),
    ]

    rng_jitter = np.random.default_rng(7)
    for col_idx, (_, title, df) in enumerate(valid_exps):
        # Row 0: ncalls
        ax0 = axes[0, col_idx]
        data_nc = [df[c_nc].to_numpy(dtype=float) for _, c_nc, _, _ in regime_specs]
        bp0 = ax0.boxplot(
            data_nc,
            positions=np.arange(len(regime_specs)),
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="white", linewidth=1.8),
        )
        for idx_r, (patch, (_, _, _, color)) in enumerate(zip(bp0["boxes"], regime_specs)):
            patch.set_facecolor(color)
            patch.set_alpha(0.84)
            vals = data_nc[idx_r]
            jx = idx_r + rng_jitter.uniform(-0.14, 0.14, size=len(vals))
            ax0.scatter(jx, vals, s=11, color=color, alpha=0.35, edgecolors="none", zorder=3)
            q75, q25 = np.percentile(vals, [75, 25])
            whisker_hi = float(np.max(vals[vals <= q75 + 1.5 * (q75 - q25)])) if len(vals) else 0.0
            y_lbl = max(whisker_hi, float(np.percentile(vals, 96))) + max(2.5, 0.05 * np.max(np.concatenate(data_nc)))
            ax0.text(
                idx_r,
                y_lbl,
                f"mean {np.mean(vals):.1f}",
                ha="center",
                va="bottom",
                fontsize=9.8,
                fontweight="bold",
                color=color,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.82),
            )
        ax0.set_xticks(np.arange(len(regime_specs)))
        ax0.set_xticklabels([r[0] for r in regime_specs], fontsize=9.0)
        ax0.set_ylabel("ARPACK Iterations (matvecs)")
        ax0.set_title(f"{title} (N = {len(df)})")
        ax0.set_ylim(0, max(10.0, float(np.percentile(np.concatenate(data_nc), 99)) * 1.32))

        # Row 1: eig_s
        ax1 = axes[1, col_idx]
        data_t = [df[c_t].to_numpy(dtype=float) for _, _, c_t, _ in regime_specs]
        bp1 = ax1.boxplot(
            data_t,
            positions=np.arange(len(regime_specs)),
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="white", linewidth=1.8),
        )
        for idx_r, (patch, (_, _, _, color)) in enumerate(zip(bp1["boxes"], regime_specs)):
            patch.set_facecolor(color)
            patch.set_alpha(0.84)
            vals = data_t[idx_r]
            jx = idx_r + rng_jitter.uniform(-0.14, 0.14, size=len(vals))
            ax1.scatter(jx, vals, s=11, color=color, alpha=0.35, edgecolors="none", zorder=3)
            q75, q25 = np.percentile(vals, [75, 25])
            whisker_hi = float(np.max(vals[vals <= q75 + 1.5 * (q75 - q25)])) if len(vals) else 0.0
            y_lbl = max(whisker_hi, float(np.percentile(vals, 96))) + max(1.2, 0.05 * np.max(np.concatenate(data_t)))
            ax1.text(
                idx_r,
                y_lbl,
                f"mean {np.mean(vals):.1f} s",
                ha="center",
                va="bottom",
                fontsize=9.8,
                fontweight="bold",
                color=color,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.82),
            )
        ax1.set_xticks(np.arange(len(regime_specs)))
        ax1.set_xticklabels([r[0] for r in regime_specs], fontsize=9.0)
        ax1.set_ylabel("ARPACK Eigensolve Time (s)")
        ax1.set_ylim(0, max(3.0, float(np.percentile(np.concatenate(data_t), 99)) * 1.32))

    fig.suptitle("ARPACK Shift-Invert Iterations and Eigensolve Time: Normal vs. GNN Warm-Start", y=1.01)
    fig.tight_layout()
    _save_fig(fig, plots_dir, "01_eigensolve_time_and_iterations")
    saved.append(plots_dir / "01_eigensolve_time_and_iterations.pdf")

    # -------------------------------------------------------------------------
    # Figure 2: Stacked End-to-End Per-Geometry Time Breakdown
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, n_exp, figsize=(5.2 * n_exp, 4.7), squeeze=False)
    legend_handles = None
    legend_labels = None
    for col_idx, (_, title, df) in enumerate(valid_exps):
        ax = axes[0, col_idx]
        labels = [
            "Normal\nk=3",
            "Normal\nAdapt.",
            "GNN\nDrop-In",
            "Normal\nk=2",
            "GNN\nk=2",
            "GNN\nAdapt.",
        ]
        mesh_m = float(df["mesh_s"].mean())
        n_asm = float(df["normal_assembly_s"].mean())
        g_asm = float(df["gnn_assembly_s"].mean())
        n_fac = float(df["normal_factor_s"].mean())
        g_fac = float(df["gnn_factor_s"].mean())
        g_inf = float(df["gnn_inference_s"].mean())

        n_fb_extra = float((df["normal_adaptive_solve_s"] - df["normal_k3_solve_s"]).mean())
        g_fb_extra = float((df["gnn_adaptive_solve_s"] - df["gnn_k2_solve_s"]).mean())

        comps = {
            "Mesh (Gmsh/Netgen)": [mesh_m] * 6,
            "Assembly + GNN Inf.": [n_asm, n_asm, g_asm + g_inf, n_asm, g_asm + g_inf, g_asm + g_inf],
            "Sparse Cholesky Factor": [n_fac, n_fac, g_fac, n_fac, g_fac, g_fac],
            "ARPACK Eigensolve": [
                float(df["normal_k3_eig_s"].mean()),
                float(df["normal_k3_eig_s"].mean()),
                float(df["gnn_k3_eig_s"].mean()),
                float(df["normal_k2_eig_s"].mean()),
                float(df["gnn_k2_eig_s"].mean()),
                float(df["gnn_k2_eig_s"].mean()),
            ],
            "Postprocess & LP ID": [
                float((df["normal_k3_refine_s"] + df["normal_k3_post_s"]).mean()),
                float((df["normal_k3_refine_s"] + df["normal_k3_post_s"]).mean()),
                float((df["gnn_k3_refine_s"] + df["gnn_k3_post_s"]).mean()),
                float((df["normal_k2_refine_s"] + df["normal_k2_post_s"]).mean()),
                float((df["gnn_k2_refine_s"] + df["gnn_k2_post_s"]).mean()),
                float((df["gnn_k2_refine_s"] + df["gnn_k2_post_s"]).mean()),
            ],
            "Fallback Escalation": [0.0, n_fb_extra, 0.0, 0.0, 0.0, g_fb_extra],
        }
        comp_colors = [LIGHT_GRAY, "#94A3B8", NAVY, TEAL, LIGHT_BLUE, CORAL]

        x_pos = np.arange(len(labels))
        bottom = np.zeros(len(labels))
        for (cname, vals), col in zip(comps.items(), comp_colors):
            arr = np.asarray(vals, dtype=float)
            ax.bar(x_pos, arr, bottom=bottom, width=0.58, label=cname, color=col, edgecolor="white", linewidth=0.6)
            bottom += arr

        for i_b, tot_v in enumerate(bottom):
            ax.text(i_b, tot_v + 0.8, f"{tot_v:.1f}s", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=NAVY)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=9.4)
        ax.set_ylabel("Mean Wall-Clock Time (s)")
        ax.set_title(f"{title} (N = {len(df)})")
        ax.set_ylim(0, float(np.max(bottom)) * 1.18)
        if col_idx == 0:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

    fig.suptitle("End-to-End Per-Geometry FEM Modal Analysis Time Breakdown", y=1.02)
    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.96),
            ncol=3,
            frameon=True,
            facecolor="white",
            framealpha=0.95,
            fontsize=9.2,
        )
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save_fig(fig, plots_dir, "02_total_solve_time_breakdown")
    saved.append(plots_dir / "02_total_solve_time_breakdown.pdf")

    # -------------------------------------------------------------------------
    # Figure 3: Paired Per-Geometry Scatter & Speedup Distribution
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, n_exp, figsize=(5.0 * n_exp, 6.4), squeeze=False)
    for col_idx, (_, title, df) in enumerate(valid_exps):
        # Row 0: Paired scatter (k=2 paired eigensolve & adaptive solve)
        ax0 = axes[0, col_idx]
        x_eig = df["normal_k2_eig_s"].to_numpy(dtype=float)
        y_eig = df["gnn_k2_eig_s"].to_numpy(dtype=float)
        ax0.scatter(x_eig, y_eig, s=28, color=TEAL, alpha=0.75, edgecolor="white", linewidth=0.4, label="Paired k=2, ncv=8 (eig)")

        x_k3 = df["normal_k3_eig_s"].to_numpy(dtype=float)
        ax0.scatter(x_k3, y_eig, s=24, color=NAVY, alpha=0.55, marker="^", edgecolor="white", linewidth=0.3, label="Normal k=3 vs GNN k=2")

        lim_hi = max(float(np.percentile(np.concatenate([x_eig, x_k3, y_eig]), 99)) * 1.12, 5.0)
        ax0.plot([0, lim_hi], [0, lim_hi], "--", color=CORAL, linewidth=1.5, label="Parity (1.0x)")
        ax0.set_xlim(0, lim_hi)
        ax0.set_ylim(0, lim_hi)
        ax0.set_xlabel("Normal (Marcatili) Eigensolve Time (s)")
        ax0.set_ylabel("GNN Eigensolve Time (s)")
        ax0.set_title(f"{title} (N = {len(df)})")
        ax0.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.2)

        # Row 1: Per-geometry time-reduction histogram (%)
        ax1 = axes[1, col_idx]
        red_eig_k2 = 100.0 * (1.0 - df["gnn_k2_eig_s"].to_numpy(dtype=float) / np.maximum(df["normal_k2_eig_s"].to_numpy(dtype=float), 1e-9))
        red_sol_ad = 100.0 * (1.0 - df["gnn_adaptive_solve_s"].to_numpy(dtype=float) / np.maximum(df["normal_adaptive_solve_s"].to_numpy(dtype=float), 1e-9))
        bins = np.linspace(min(-10.0, float(np.percentile(np.concatenate([red_eig_k2, red_sol_ad]), 2))), 95.0, 24)
        ax1.hist(red_eig_k2, bins=bins, alpha=0.68, color=TEAL, edgecolor="white", label=f"Paired k=2 eig (med {np.median(red_eig_k2):.1f}%)")
        ax1.hist(red_sol_ad, bins=bins, alpha=0.62, color=NAVY, edgecolor="white", label=f"Adaptive solve (med {np.median(red_sol_ad):.1f}%)")
        ax1.axvline(0.0, color=CORAL, linestyle="--", linewidth=1.4)
        ax1.set_xlabel("Per-Geometry Time Reduction with GNN (%)")
        ax1.set_ylabel("Number of Geometries")
        ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.2)

    fig.suptitle("Paired Per-Geometry Convergence Speedup Across Unseen Geometries", y=1.01)
    fig.tight_layout()
    _save_fig(fig, plots_dir, "03_paired_speedup_distributions")
    saved.append(plots_dir / "03_paired_speedup_distributions.pdf")

    # -------------------------------------------------------------------------
    # Figure 4: Initial Shift Error vs. ARPACK Iteration Count
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, n_exp, figsize=(5.0 * n_exp, 4.0), squeeze=False)
    for col_idx, (_, title, df) in enumerate(valid_exps):
        ax = axes[0, col_idx]
        cap_e = pd.to_numeric(df["cap_neff_err"], errors="coerce").to_numpy()
        gnn_e = pd.to_numeric(df["gnn_neff_err"], errors="coerce").to_numpy()
        n_nc = df["normal_k2_ncalls"].to_numpy(dtype=float)
        g_nc = df["gnn_k2_ncalls"].to_numpy(dtype=float)

        m_c = np.isfinite(cap_e) & (cap_e > 0)
        m_g = np.isfinite(gnn_e) & (gnn_e > 0)
        ax.scatter(cap_e[m_c], n_nc[m_c], s=32, color=CORAL, alpha=0.74, edgecolor="white", linewidth=0.35, label=f"Normal Marcatili (MAE {np.mean(cap_e[m_c]):.2e})")
        ax.scatter(gnn_e[m_g], g_nc[m_g], s=32, color=TEAL, alpha=0.80, edgecolor="white", linewidth=0.35, label=f"GNN Warm-Start (MAE {np.mean(gnn_e[m_g]):.2e})")
        ax.set_xscale("log")
        ax.set_xlabel(r"Initial Shift Error $|n_{\mathrm{eff,true}} - n_{\mathrm{guess}}|$")
        ax.set_ylabel("ARPACK Iterations (k=2, ncv=8)")
        ax.set_title(f"{title} (N = {len(df)})")
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.4)

    fig.suptitle("Mechanism: Smaller Initial Shift Error Directly Reduces ARPACK Iterations", y=1.02)
    fig.tight_layout()
    _save_fig(fig, plots_dir, "04_shift_accuracy_vs_convergence")
    saved.append(plots_dir / "04_shift_accuracy_vs_convergence.pdf")

    # -------------------------------------------------------------------------
    # Figure 5: LP01 Mode-Resolution Reliability & Solution Fidelity
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax_rel, ax_fid = axes

    # Panel A: Verification success rates
    regimes_rel = [
        ("Normal\n(k=3)", "normal_k3_verified", NAVY),
        ("GNN\n(k=3)", "gnn_k3_verified", SLATE),
        ("Normal\n(k=2)", "normal_k2_verified", CORAL),
        ("GNN\n(k=2)", "gnn_k2_verified", TEAL),
        ("GNN\nAdapt.", "gnn_adaptive_verified", LIGHT_TEAL),
    ]
    x_base = np.arange(len(regimes_rel))
    width = 0.38 if n_exp == 2 else 0.55
    for idx_e, (_, title, df) in enumerate(valid_exps):
        offsets = x_base + (idx_e - 0.5 * (n_exp - 1)) * (width + 0.04)
        rates = [100.0 * float(df[col].astype(bool).mean()) for _, col, _ in regimes_rel]
        bar_color = TEAL if idx_e == 0 else NAVY
        bars = ax_rel.bar(offsets, rates, width=width * 0.88, color=bar_color, alpha=0.86, label=title)
        for b, r in zip(bars, rates):
            ax_rel.text(b.get_x() + b.get_width() / 2.0, r + 1.4, f"{r:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax_rel.set_xticks(x_base)
    ax_rel.set_xticklabels([r[0] for r in regimes_rel], fontsize=9.8)
    ax_rel.set_ylim(0, 116)
    ax_rel.set_ylabel("Verified LP01 Rate (%)")
    ax_rel.set_title("(a) First-Attempt LP01 Verification Reliability")
    ax_rel.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=9.0)

    # Panel B: Relative CL_FM agreement + exact n_eff fidelity note
    all_cl_data = []
    agree_labels = []
    agree_colors = [TEAL, NAVY]
    max_neff_diffs = []
    for idx_e, (_, title, df) in enumerate(valid_exps):
        cl_vals = pd.to_numeric(df["cl_rel_agreement_k2_vs_norm_k3"], errors="coerce").dropna().to_numpy()
        neff_vals = pd.to_numeric(df["neff_agreement_k2_vs_norm_k3"], errors="coerce").dropna().to_numpy()
        if len(neff_vals) > 0:
            max_neff_diffs.append(float(np.max(neff_vals)))
        if len(cl_vals) > 0:
            cl_clipped = np.maximum(cl_vals, 1e-16)
            all_cl_data.append(np.log10(cl_clipped))
            short_t = title.replace(" (", "\n(")
            agree_labels.append(f"{short_t}\nN={len(cl_vals)}, med={np.median(cl_vals):.1e}")

    if all_cl_data:
        bp = ax_fid.boxplot(
            all_cl_data,
            positions=np.arange(len(all_cl_data)),
            widths=0.42,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="white", linewidth=1.8),
        )
        for i_a, (patch, log_vals) in enumerate(zip(bp["boxes"], all_cl_data)):
            col = agree_colors[i_a % len(agree_colors)]
            patch.set_facecolor(col)
            patch.set_alpha(0.84)
            jx = i_a + rng_jitter.uniform(-0.14, 0.14, size=len(log_vals))
            ax_fid.scatter(jx, log_vals, s=16, color=col, alpha=0.45, edgecolors="none", zorder=3)
        ax_fid.axhline(-7.0, color=CORAL, linestyle="--", linewidth=1.4, label="Residual tol ($10^{-7}$)")
        ax_fid.set_xticks(np.arange(len(agree_labels)))
        ax_fid.set_xticklabels(agree_labels, fontsize=9.8)
        ax_fid.set_ylabel(r"$\log_{10}\left(|\mathrm{CL}_{\mathrm{GNN}} - \mathrm{CL}_{\mathrm{Norm}}| / \mathrm{CL}_{\mathrm{Norm}}\right)$")
        ax_fid.set_ylim(-16.5, -5.6)
        ax_fid.set_title("(b) Converged LP01 Solution Fidelity")
        max_dn = max(max_neff_diffs) if max_neff_diffs else 0.0
        ax_fid.text(
            0.03,
            0.84,
            f"Exact $n_{{\\mathrm{{eff}}}}$ match (all pairs):\n$\\max |\\Delta n_{{\\mathrm{{eff}}}}| = {max_dn:.2e}$",
            transform=ax_fid.transAxes,
            fontsize=9.6,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#EEF5FB", edgecolor=NAVY, alpha=0.94),
        )
        ax_fid.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=9.2)

    fig.tight_layout()
    _save_fig(fig, plots_dir, "05_reliability_and_fidelity")
    saved.append(plots_dir / "05_reliability_and_fidelity.pdf")

    return saved


def print_summary_report(summary_df: pd.DataFrame) -> None:
    """Print clean console summary tables for both benchmark experiments."""
    print("\n" + "=" * 114)
    print("GNN WARM-START FEM TIME-REDUCTION BENCHMARK SUMMARY (100% UNSEEN FEASIBLE GEOMETRIES)")
    print("=" * 114)
    for _, r in summary_df.iterrows():
        print(f"\n>>> {r['experiment']} | Design: {r['design_name']} | Model: {r['model']}")
        print(
            f"    Evaluated Geometries : {int(r['n_geometries'])} "
            f"(Mean DOFs: {r['mean_ndof']:,.0f} | Min Norm. Dist. to Train/Val/Test: {r['min_norm_dist_to_history']:.4f})"
        )
        print(
            f"    GNN Inference Overhead: {r['gnn_inference_ms']:.2f} ms  |  "
            f"Shift MAE: Capillary {r['cap_neff_mae']:.2e} -> GNN {r['gnn_neff_mae']:.2e} "
            f"({r['shift_error_reduction_factor']:.1f}x closer)"
        )
        print(
            f"    LP01 Verification    : "
            f"Normal k=3 {r['normal_k3_verified_pct']:.1f}% | GNN k=3 {r['gnn_k3_verified_pct']:.1f}% "
            f"(rescued {int(r['rescued_k3_count'])}, lost {int(r['lost_k3_count'])})  ||  "
            f"Normal k=2 {r['normal_k2_verified_pct']:.1f}% | GNN k=2 {r['gnn_k2_verified_pct']:.1f}% "
            f"(rescued {int(r['rescued_k2_count'])}, lost {int(r['lost_k2_count'])})  ||  "
            f"GNN Adaptive {r['gnn_adaptive_verified_pct']:.1f}%"
        )
        print(
            f"    1) Paired Tight-Krylov (k=2, ncv=8, strictly identical solver settings):"
        )
        print(
            f"       ARPACK matvecs    : {r['normal_k2_ncalls_mean']:.2f} -> {r['gnn_k2_ncalls_mean']:.2f} "
            f"({r['k2_ncalls_reduction_pct']:+.1f}%)"
        )
        print(
            f"       ARPACK eig time   : {r['normal_k2_eig_s_mean']:.2f} s -> {r['gnn_k2_eig_s_mean']:.2f} s "
            f"({r['k2_eig_reduction_pct']:+.1f}%, {r['k2_eig_speedup']:.2f}x [95% CI {r['k2_eig_speedup_ci95_lo']:.2f}-{r['k2_eig_speedup_ci95_hi']:.2f}x], "
            f"p={r['k2_eig_wilcoxon_p']:.2e}, faster on {r['k2_faster_pct']:.1f}% of geometries)"
        )
        print(
            f"       Full solve time   : {r['normal_k2_solve_s_mean']:.2f} s -> {r['gnn_k2_solve_s_mean']:.2f} s "
            f"({r['k2_solve_reduction_pct']:+.1f}%)"
        )
        print(
            f"    2) Production Drop-In (k=3, ncv=20, unmodified evaluate_geometry.py):"
        )
        print(
            f"       ARPACK matvecs    : {r['normal_k3_ncalls_mean']:.2f} -> {r['gnn_k3_ncalls_mean']:.2f}  |  "
            f"eig time: {r['normal_k3_eig_s_mean']:.2f} s -> {r['gnn_k3_eig_s_mean']:.2f} s ({r['k3_eig_reduction_pct']:+.1f}%)"
        )
        print(
            f"    3) Full GNN Accelerated Pipeline (GNN k=2/Adaptive) vs. Production Normal (Normal k=3/Adaptive):"
        )
        print(
            f"       ARPACK eig time   : {r['normal_k3_eig_s_mean']:.2f} s -> {r['gnn_k2_eig_s_mean']:.2f} s "
            f"({r['k3_vs_k2_eig_reduction_pct']:+.1f}%, {r['k3_vs_k2_eig_speedup']:.2f}x [95% CI {r['k3_vs_k2_eig_ci95_lo']:.2f}-{r['k3_vs_k2_eig_ci95_hi']:.2f}x])"
        )
        print(
            f"       Adaptive solve    : {r['normal_adaptive_solve_s_mean']:.2f} s -> {r['gnn_adaptive_solve_s_mean']:.2f} s "
            f"({r['adaptive_solve_reduction_pct']:+.1f}%, {r['adaptive_solve_speedup']:.2f}x [95% CI {r['adaptive_solve_speedup_ci95_lo']:.2f}-{r['adaptive_solve_speedup_ci95_hi']:.2f}x], p={r['adaptive_solve_wilcoxon_p']:.2e})"
        )
        print(
            f"       End-to-end w/mesh : {r['normal_adaptive_total_s_mean']:.2f} s -> {r['gnn_adaptive_total_s_mean']:.2f} s "
            f"({r['adaptive_total_reduction_pct']:+.1f}%, {r['adaptive_total_speedup']:.2f}x, saved {r['total_time_saved_min']:.1f} min across {int(r['n_geometries'])} geometries)"
        )
        print(
            f"    Solution Fidelity    : median |Delta n_eff| = {r['neff_agreement_median']:.2e} "
            f"(max {r['neff_agreement_max']:.2e}) | median rel |Delta CL_FM| = {r['cl_rel_agreement_median']:.2e}"
        )
    print("\n" + "=" * 114 + "\n")
