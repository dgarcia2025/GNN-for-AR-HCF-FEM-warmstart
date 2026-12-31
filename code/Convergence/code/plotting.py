"""Publication-grade, adaptive visualization suite for AR-HCF convergence and data variability.

Generates:
  1. Combined multi-panel PNG figures:
       - `plots/per_design/<Design_Name>_convergence.png` (6-panel dashboard per active design)
       - `plots/01_all_designs_convergence_overview.png`
       - `plots/02_metric_variability_and_distributions.png`
       - `plots/03_solver_reliability_and_runtime_stats.png`
       - `plots/04_parameter_variability_across_designs.png`
  2. Individual standalone `.svg` and `.pdf` figures for every plot contained in each
     combined figure, organized into subfolders under `plots/panels/`:
       - `plots/panels/01_all_designs_convergence_overview/{svg,pdf}/`
       - `plots/panels/02_metric_variability_and_distributions/{svg,pdf}/`
       - `plots/panels/03_solver_reliability_and_runtime_stats/{svg,pdf}/`
       - `plots/panels/04_parameter_variability_across_designs/{svg,pdf}/`
       - `plots/panels/per_design/<Design_Name>/{svg,pdf}/`
"""
from __future__ import annotations

import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Preserve crisp, searchable/editable vector text in PDF and SVG exports
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)

PALETTE = [
    "#1d3557",
    "#e63946",
    "#2a9d8f",
    "#f4a261",
    "#457b9d",
    "#6a4c93",
    "#1982c4",
    "#8ac926",
    "#ff595e",
    "#6c757d",
    "#b56576",
    "#355070",
]

STATUS_COLORS = {
    "ok": "#2a9d8f",
    "unresolved_modes": "#e63946",
    "resource_limit": "#f4a261",
    "initial": "#6c757d",
    "accepted": "#1982c4",
    "rejected_line_search": "#e76f51",
}


def _design_color_map(design_names: list[str]) -> dict[str, str]:
    return {d: PALETTE[i % len(PALETTE)] for i, d in enumerate(sorted(design_names))}


def _style_axis(ax, grid_axis: str = "both"):
    ax.set_facecolor("#fbfcfd")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", axis=grid_axis, alpha=0.28, linestyle="-", linewidth=0.7)
    ax.grid(True, which="minor", axis=grid_axis, alpha=0.12, linestyle=":", linewidth=0.5)


def _safe_rolling_quantiles(y: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = pd.Series(y)
    med = s.rolling(window=win, min_periods=1, center=True).median().to_numpy()
    q25 = s.rolling(window=win, min_periods=1, center=True).quantile(0.25).to_numpy()
    q75 = s.rolling(window=win, min_periods=1, center=True).quantile(0.75).to_numpy()
    return med, q25, q75


def _safe_violin_and_box(
    ax,
    groups: list[np.ndarray],
    positions: list[float],
    colors: list[str],
    widths: float = 0.55,
):
    """Draw half-violins (when variance > 0 & n >= 3) overlaid with clean boxplots."""
    for arr, pos, col in zip(groups, positions, colors):
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        if arr.size >= 3 and float(np.std(arr)) > 1e-12:
            vp = ax.violinplot(
                [arr],
                positions=[pos],
                widths=widths * 1.15,
                showmeans=False,
                showmedians=False,
                showextrema=False,
            )
            for body in vp["bodies"]:
                body.set_facecolor(col)
                body.set_edgecolor(col)
                body.set_alpha(0.24)
        ax.boxplot(
            [arr],
            positions=[pos],
            widths=widths * 0.52,
            patch_artist=True,
            showfliers=False,
            whis=(5, 95),
            medianprops=dict(color="#111827", linewidth=1.8),
            whiskerprops=dict(color="#495057", linewidth=1.1),
            capprops=dict(color="#495057", linewidth=1.1),
            boxprops=dict(facecolor=col, edgecolor="#212529", linewidth=1.0, alpha=0.68),
        )


def _save_standalone_panel(
    draw_fn,
    panel_dir: Path,
    stem: str,
    figsize: tuple[float, float] = (7.8, 5.2),
    suptitle: str | None = None,
):
    """Render a single panel via `draw_fn(ax)` and export both `.svg` and `.pdf` into subfolders."""
    svg_dir = panel_dir / "svg"
    pdf_dir = panel_dir / "pdf"
    svg_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    draw_fn(ax)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11.0, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
    else:
        fig.tight_layout()

    fig.savefig(svg_dir / f"{stem}.svg", format="svg", bbox_inches="tight")
    fig.savefig(pdf_dir / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Per-Design Dashboard Panels (Single Source of Truth)
# =============================================================================

def _draw_design_bayes_convergence(ax, bayes_df: pd.DataFrame, bayes_ok: pd.DataFrame, stat_row: pd.Series):
    _style_axis(ax)
    if len(bayes_ok) > 0:
        x_ok = bayes_ok["evaluation_id"].to_numpy(dtype=float)
        y_ok = bayes_ok["cl_fm"].to_numpy(dtype=float)
        y_best = bayes_ok["best_cl_fm_stage"].to_numpy(dtype=float)

        ax.scatter(
            x_ok, y_ok, s=16, alpha=0.38, color="#457b9d", edgecolors="none",
            label=f"Valid 'ok' evals (n={len(bayes_ok)})", zorder=2,
        )
        win = max(10, min(60, len(bayes_ok) // 12))
        med_log, q25_log, q75_log = _safe_rolling_quantiles(np.log10(y_ok), win)
        ax.fill_between(
            x_ok, 10 ** q25_log, 10 ** q75_log, color="#457b9d", alpha=0.18,
            label=f"Rolling IQR (w={win})", zorder=3,
        )
        ax.plot(
            x_ok, 10 ** med_log, color="#1d3557", lw=1.4, ls="-.", alpha=0.85,
            label="Rolling median", zorder=4,
        )
        ax.step(
            x_ok, y_best, where="post", color="#e63946", lw=2.3,
            label=f"Best so far (min={y_best[-1]:.4g} dB/km)", zorder=5,
        )

        b_idx = int(np.argmin(y_ok))
        ax.scatter(
            [x_ok[b_idx]], [y_ok[b_idx]], s=140, marker="*", color="#ffb703",
            edgecolors="black", linewidths=0.9, zorder=6,
            label=f"Bayes Best @ eval #{int(x_ok[b_idx])}",
        )

        ax.axhline(0.2, color="#2a9d8f", ls="--", lw=1.3, alpha=0.85, label="Target CL_FM = 0.2 dB/km")
        ax.set_yscale("log")

        y_lo = max(min(y_ok.min(), 0.2) * 0.45, 1e-6)
        y_hi = max(y_ok.max(), 1.0) * 2.5
        ax.set_ylim(y_lo, y_hi)

        unres = bayes_df[bayes_df["status"] == "unresolved_modes"]["evaluation_id"].to_numpy(dtype=float)
        reslim = bayes_df[bayes_df["status"] == "resource_limit"]["evaluation_id"].to_numpy(dtype=float)
        rug_y_unres = y_lo * 1.28
        rug_y_reslim = y_lo * 1.65
        if len(unres) > 0:
            ax.scatter(
                unres, np.full_like(unres, rug_y_unres), marker="|", s=28,
                color="#e63946", alpha=0.65, label=f"unresolved_modes (n={len(unres)})",
            )
        if len(reslim) > 0:
            ax.scatter(
                reslim, np.full_like(reslim, rug_y_reslim), marker="|", s=28,
                color="#f4a261", alpha=0.75, label=f"resource_limit (n={len(reslim)})",
            )

        imp = stat_row["bayes_improvement_first_to_best"]
        imp_str = f"{imp:.1f}x" if math.isfinite(imp) else "-"
        ax.set_title(
            f"Stage 1: Bayesian Optimization Convergence\n"
            f"OK: {len(bayes_ok)}/{len(bayes_df)} ({stat_row['bayes_ok_rate_pct']:.1f}%) | "
            f"1st={y_ok[0]:.3g} -> Best={y_ok[b_idx]:.4g} dB/km ({imp_str})",
            fontsize=10.2, fontweight="bold",
        )
        ax.legend(fontsize=7.6, loc="upper right", framealpha=0.92)
    else:
        ax.text(
            0.5, 0.5,
            f"No valid 'ok' Bayesian evaluations yet\n(Total logged: {len(bayes_df)})",
            ha="center", va="center", transform=ax.transAxes, fontsize=10.5, color="#495057",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8f9fa", edgecolor="#adb5bd"),
        )
        ax.set_title("Stage 1: Bayesian Optimization Convergence", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Bayesian Evaluation ID")
    ax.set_ylabel("LP_01 Confinement Loss CL_FM [dB/km]")


def _draw_design_adjoint_convergence(ax, adj_df: pd.DataFrame, stat_row: pd.Series):
    _style_axis(ax)
    stage_label = str(stat_row["campaign_stage"])
    adj_eval = adj_df[adj_df["is_eval_adjoint"]].copy()
    if len(adj_eval) > 0:
        x_a = adj_eval["evaluation_id"].to_numpy(dtype=float)
        j_a = adj_eval["objective"].to_numpy(dtype=float)
        j_best = adj_eval["best_objective_so_far"].to_numpy(dtype=float)
        st_a = adj_eval["status"].astype(str).to_numpy()

        acc_mask = np.isin(st_a, ["initial", "accepted"])
        j_core = j_a[acc_mask] if np.any(acc_mask) else j_a
        core_min = float(np.min(j_core))
        core_max = float(np.max(j_core))
        core_span = max(core_max - core_min, 0.25)
        q85 = float(np.percentile(j_a, 85)) if len(j_a) >= 4 else float(np.max(j_a))
        extreme_threshold = max(core_max, q85) + max(2.5 * core_span, 2.0)
        if float(np.max(j_a)) > extreme_threshold:
            y_cap = max(core_max, q85) + 0.50 * core_span
        else:
            y_cap = float(np.max(j_a)) + 0.14 * max(float(np.max(j_a)) - core_min, 0.25)
        y_floor = core_min - 0.16 * max(y_cap - core_min, 0.25)
        clipped_mask = j_a > y_cap

        for status_key, marker, sz, lbl in (
            ("rejected_line_search", "x", 36, "Rejected line-search trial"),
            ("initial", "D", 44, "Initial / restart checkpoint"),
            ("accepted", "o", 56, "Accepted adjoint step"),
        ):
            m = (st_a == status_key) & (~clipped_mask)
            if np.any(m):
                ax.scatter(
                    x_a[m], j_a[m], marker=marker, s=sz,
                    color=STATUS_COLORS.get(status_key, "#6c757d"),
                    edgecolors="black" if status_key in ("initial", "accepted") else None,
                    linewidths=0.7 if status_key in ("initial", "accepted") else 1.2,
                    alpha=0.88 if status_key != "rejected_line_search" else 0.72,
                    label=f"{lbl} (n={int((st_a == status_key).sum())})",
                    zorder=4 if status_key == "accepted" else 3,
                )

        if np.any(clipped_mask):
            clip_y = y_cap - 0.05 * (y_cap - y_floor)
            ax.scatter(
                x_a[clipped_mask], np.full(int(clipped_mask.sum()), clip_y),
                marker="^", s=50, color="#e76f51", edgecolors="black", linewidths=0.7,
                label=f"Clipped high-penalty trials (max={j_a.max():.1f})", zorder=5,
            )
            clip_pairs = sorted(zip(x_a[clipped_mask], j_a[clipped_mask]), key=lambda t: t[0])
            x_span = max(float(x_a.max() - x_a.min()), 1.0)
            last_lbl_x = -1e12
            for idx_c, (xv, jv) in enumerate(clip_pairs):
                y_off = (-19 if (idx_c % 2 == 1) else -10) if (xv - last_lbl_x < 0.08 * x_span) else -11
                ax.annotate(
                    f"{jv:.1f}", (xv, clip_y),
                    textcoords="offset points", xytext=(0, y_off),
                    ha="center", fontsize=7.0, color="#b5171e", fontweight="bold",
                )
                last_lbl_x = xv

        ax.step(
            x_a, j_best, where="post", color="#1d3557", lw=2.3,
            label=f"Best accepted J (min={j_best[-1]:.4f})", zorder=5,
        )

        acc_rows = adj_eval[adj_eval["is_valid_adjoint"]]
        if len(acc_rows) > 0:
            best_row = acc_rows.loc[int(acc_rows["objective"].idxmin())]
            ax.scatter(
                [best_row["evaluation_id"]], [best_row["objective"]],
                s=150, marker="*", color="#ffb703", edgecolors="black", linewidths=0.9, zorder=6,
                label=f"Best Adjoint @ eval #{int(best_row['evaluation_id'])}",
            )

        ax.set_ylim(y_floor, y_cap)
        if int(stat_row["adj_repeat_restarts"]) > 3:
            ax.text(
                0.50, 0.10,
                f"Note: {int(stat_row['adj_repeat_restarts'])} repeated session-restart\n"
                f"checkpoints at converged optimum ({int(stat_row['adj_unique_param_evals'])} unique pts)",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=7.8,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff3cd", edgecolor="#e0a800", alpha=0.92),
            )

        j0 = stat_row["adj_initial_obj"]
        jb = stat_row["adj_best_obj"]
        ax.set_title(
            f"Stage 2: Adjoint Method Convergence (Objective J)\n"
            f"J: {j0:.3f} -> {jb:.3f} (Δ={jb - j0:+.3f}) | "
            f"HOMER: {stat_row['adj_initial_homer']:.1f} -> {stat_row['adj_best_homer']:.1f}",
            fontsize=10.2, fontweight="bold",
        )
        ax.legend(fontsize=7.5, loc="upper right", framealpha=0.92)
    else:
        b_best = stat_row["bayes_best_cl_fm"]
        b_txt = f"Current Bayes Best CL_FM: {b_best:.4g} dB/km" if math.isfinite(b_best) else "No valid seed yet"
        ax.text(
            0.5, 0.5,
            f"Stage 2 (Adjoint Method): Not Started Yet\n\n"
            f"Current Campaign Stage: {stage_label.upper()}\n{b_txt}",
            ha="center", va="center", transform=ax.transAxes, fontsize=10.2, color="#495057",
            bbox=dict(boxstyle="round,pad=0.65", facecolor="#f8f9fa", edgecolor="#adb5bd"),
        )
        ax.set_title("Stage 2: Adjoint Method Convergence (Pending)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Adjoint Evaluation ID")
    ax.set_ylabel("Adjoint Objective J = 2·log10(CL_FM) - log10(CL_HOM) + Pen")


def _draw_design_compute_hours(ax, df: pd.DataFrame, stat_row: pd.Series):
    _style_axis(ax)
    valid_all = df[df["is_valid_bayes"] | df["is_eval_adjoint"]].copy()
    if len(valid_all) > 0:
        b_pts = valid_all[valid_all["stage"] == "bayesian"]
        a_pts = valid_all[valid_all["stage"] == "adjoint"]

        if len(b_pts) > 0:
            ax.scatter(
                b_pts["cumulative_compute_hours"], b_pts["cl_fm"],
                s=14, alpha=0.28, color="#457b9d", label="Bayesian CL_FM (valid)", zorder=2,
            )
        if len(a_pts) > 0:
            ax.scatter(
                a_pts["cumulative_compute_hours"], a_pts["cl_fm"],
                s=28, alpha=0.80, color="#e63946", marker="o", label="Adjoint CL_FM (trials)", zorder=4,
            )
            hom_pts = a_pts[a_pts["cl_hom"].notna() & (a_pts["cl_hom"] > 0)]
            if len(hom_pts) > 0:
                ax.scatter(
                    hom_pts["cumulative_compute_hours"], hom_pts["cl_hom"],
                    s=28, alpha=0.80, color="#2a9d8f", marker="^", label="Adjoint CL_HOM (LP_11)", zorder=4,
                )
            handoff_hr = float(b_pts["cumulative_compute_hours"].max()) if len(b_pts) > 0 else 0.0
            ax.axvline(handoff_hr, color="#343a40", ls="--", lw=1.3, label=f"Bayes -> Adj ({handoff_hr:.1f}h)")

        best_line = df[df["best_cl_fm_overall"].notna()].copy()
        if len(best_line) > 0:
            ax.step(
                best_line["cumulative_compute_hours"], best_line["best_cl_fm_overall"],
                where="post", color="#1d3557", lw=2.2, label="Running Best CL_FM", zorder=5,
            )

        ax.axhline(0.2, color="#6c757d", ls=":", lw=1.2, label="0.2 dB/km threshold")
        ax.set_yscale("log")
        ax.set_title(
            f"Full Trajectory vs Solver Compute Hours\n"
            f"Total={stat_row['total_compute_hours']:.1f}h "
            f"(Bayes={stat_row['bayes_compute_hours']:.1f}h, Adj={stat_row['adj_compute_hours']:.1f}h)",
            fontsize=10.2, fontweight="bold",
        )
        ax.legend(fontsize=7.4, loc="upper right", framealpha=0.92)
    else:
        ax.text(0.5, 0.5, "No valid timing/loss evaluations yet", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Full Trajectory vs Solver Compute Hours", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Cumulative Solver Compute Time [Hours]")
    ax.set_ylabel("Confinement Loss [dB/km] (log scale)")


def _draw_design_phase_variability(
    ax,
    bayes_ok: pd.DataFrame,
    adj_eval: pd.DataFrame,
    stat_row: pd.Series,
):
    _style_axis(ax, grid_axis="y")
    phase_groups, phase_labels, phase_colors = [], [], []
    if len(bayes_ok) >= 4:
        splits = np.array_split(bayes_ok["log10_cl_fm"].to_numpy(dtype=float), 4)
        for q_i, arr in enumerate(splits, start=1):
            phase_groups.append(arr)
            phase_labels.append(f"Bayes Q{q_i}\n(n={len(arr)})")
            phase_colors.append("#457b9d")
    elif len(bayes_ok) > 0:
        phase_groups.append(bayes_ok["log10_cl_fm"].to_numpy(dtype=float))
        phase_labels.append(f"Bayes\n(n={len(bayes_ok)})")
        phase_colors.append("#457b9d")

    if len(adj_eval) > 0:
        phase_groups.append(adj_eval["log10_cl_fm"].to_numpy(dtype=float))
        phase_labels.append(f"Adjoint\n(n={len(adj_eval)})")
        phase_colors.append("#e63946")

    if phase_groups:
        positions = list(range(1, len(phase_groups) + 1))
        _safe_violin_and_box(ax, phase_groups, positions, phase_colors)
        ax.axhline(math.log10(0.2), color="#2a9d8f", ls="--", lw=1.2, alpha=0.85, label="log10(0.2) = -0.699")
        ax.set_xticks(positions)
        ax.set_xticklabels(phase_labels, fontsize=8.8)

        stats_lines = []
        if len(bayes_ok) > 0:
            stats_lines.append(
                f"Bayes CL_FM: μ={stat_row['bayes_cl_mean']:.3g}, σ={stat_row['bayes_cl_std']:.3g} (CV={stat_row['bayes_cl_cv']:.2f})\n"
                f"  Med={stat_row['bayes_cl_median']:.3g} [IQR {stat_row['bayes_cl_iqr']:.3g}] | "
                f"Span={stat_row['bayes_cl_orders_of_magnitude']:.2f} dec\n"
                f"  log10 SD={stat_row['bayes_log10_cl_std']:.3f}, IQR={stat_row['bayes_log10_cl_iqr']:.3f}"
            )
        if len(adj_eval) > 0:
            stats_lines.append(
                f"Adjoint CL_FM: μ={stat_row['adj_cl_mean']:.4g}, σ={stat_row['adj_cl_std']:.3g} "
                f"(log10 SD={stat_row['adj_log10_cl_std']:.3f})"
            )
        ax.text(
            0.03, 0.97, "\n".join(stats_lines),
            transform=ax.transAxes, va="top", ha="left", fontsize=7.6, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#adb5bd", alpha=0.92),
        )
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(ylo, yhi + 0.34 * max(yhi - ylo, 0.5))
        ax.legend(fontsize=7.6, loc="lower left")
    else:
        ax.text(0.5, 0.5, "Insufficient valid data for phase variability", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Data Variability Across Campaign Phases", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("log10(CL_FM [dB/km])")


def _draw_design_status_runtime(ax, df: pd.DataFrame):
    _style_axis(ax, grid_axis="y")
    rt_groups, rt_labels, rt_colors = [], [], []
    status_order = [
        ("bayesian", "ok", "Bayes\nok"),
        ("bayesian", "unresolved_modes", "Bayes\nunres."),
        ("bayesian", "resource_limit", "Bayes\nres_lim"),
        ("adjoint", "initial", "Adj\ninit"),
        ("adjoint", "accepted", "Adj\nacc"),
        ("adjoint", "rejected_line_search", "Adj\nrej"),
    ]
    total_n = max(len(df), 1)
    for stg, st, short_lbl in status_order:
        sub = df[(df["stage"] == stg) & (df["status"] == st)]
        if len(sub) > 0:
            vals = sub["elapsed_seconds"].dropna().to_numpy(dtype=float)
            if vals.size > 0:
                pct = 100.0 * len(sub) / total_n
                rt_groups.append(vals)
                rt_labels.append(f"{short_lbl}\n{len(sub)} ({pct:.0f}%)")
                rt_colors.append(STATUS_COLORS.get(st, "#6c757d"))

    if rt_groups:
        pos = list(range(1, len(rt_groups) + 1))
        _safe_violin_and_box(ax, rt_groups, pos, rt_colors, widths=0.58)
        ax.set_xticks(pos)
        ax.set_xticklabels(rt_labels, fontsize=8.2)
        for p_i, arr in zip(pos, rt_groups):
            mu = float(np.mean(arr))
            sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            ax.text(
                p_i, float(np.percentile(arr, 95)) + 0.03 * max(float(np.max(arr)), 1.0),
                f"{mu:.0f}±{sd:.0f}s", ha="center", va="bottom", fontsize=7.3, color="#212529",
            )
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(max(0.0, ylo), yhi * 1.14)
    else:
        ax.text(0.5, 0.5, "No runtime logs available", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Solver Status Breakdown & Runtime Variability", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Evaluation Runtime [seconds]")


def _draw_design_param_spread(
    ax,
    design_param_df: pd.DataFrame,
    title: str | None = None,
    show_legend: bool = True,
):
    _style_axis(ax, grid_axis="x")
    if len(design_param_df) > 0 and design_param_df["n_valid_bayes"].max() > 0:
        sub_p = design_param_df.copy()
        n_p = len(sub_p)
        y_pos = np.arange(n_p)

        for idx_p, (_, prow) in enumerate(sub_p.iterrows()):
            p05, p95 = prow["norm_p05"], prow["norm_p95"]
            q25, q75 = prow["norm_q25"], prow["norm_q75"]
            med = prow["norm_median"]
            if math.isfinite(p05) and math.isfinite(p95):
                ax.plot([p05, p95], [idx_p, idx_p], color="#adb5bd", lw=3.0, solid_capstyle="round", zorder=2)
            if math.isfinite(q25) and math.isfinite(q75):
                ax.plot([q25, q75], [idx_p, idx_p], color="#457b9d", lw=7.0, solid_capstyle="round", zorder=3)
            if math.isfinite(med):
                ax.scatter([med], [idx_p], color="white", edgecolors="#1d3557", s=24, zorder=4)
            if math.isfinite(prow["bayes_best_norm"]):
                ax.scatter([prow["bayes_best_norm"]], [idx_p], marker="^", s=52, color="#f4a261", edgecolors="black", linewidths=0.6, zorder=5)
            if math.isfinite(prow["adjoint_best_norm"]):
                ax.scatter([prow["adjoint_best_norm"]], [idx_p], marker="*", s=85, color="#e63946", edgecolors="black", linewidths=0.6, zorder=6)

            r_val = prow["spearman_r_vs_log10_cl"]
            sd_val = prow["norm_std"]
            tag = f"σ={sd_val:.2f}" if math.isfinite(sd_val) else ""
            if math.isfinite(r_val):
                tag += f" r={r_val:+.2f}"
            ax.text(1.02, idx_p, tag, va="center", ha="left", fontsize=7.4 if n_p <= 12 else 6.8, color="#343a40")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub_p["parameter"].tolist(), fontsize=8.4 if n_p <= 12 else 7.4)
        ax.invert_yaxis()
        ax.set_xlim(-0.04, 1.38)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.axvline(0.0, color="#ced4da", lw=0.8)
        ax.axvline(1.0, color="#ced4da", lw=0.8)

        if show_legend:
            handles = [
                plt.Line2D([0], [0], color="#adb5bd", lw=3.0, label="5–95% span"),
                plt.Line2D([0], [0], color="#457b9d", lw=6.5, label="IQR (25–75%)"),
                plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#f4a261", markeredgecolor="k", markersize=7, label="Bayes Best"),
                plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#e63946", markeredgecolor="k", markersize=9, label="Adjoint Best"),
            ]
            ax.legend(handles=handles, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=2, frameon=True)
    else:
        ax.text(0.5, 0.5, "No parameter samples yet", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(title or "Normalized Parameter Spread & Optima ([0, 1] Bounds)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Normalized Value Within Design Bounds")


def _plot_single_design_dashboard(
    dname: str,
    defn: dict,
    df: pd.DataFrame,
    stat_row: pd.Series,
    design_param_df: pd.DataFrame,
    out_path: Path,
    panels_dir: Path,
):
    """Render a 6-panel (2x3) PNG dashboard and export each panel individually as SVG + PDF."""
    stage_label = str(stat_row["campaign_stage"])
    design_title = f"{defn.get('name', dname)} ({stage_label.upper()})"

    bayes_df = df[df["stage"] == "bayesian"].copy()
    adj_df = df[df["stage"] == "adjoint"].copy()
    bayes_ok = bayes_df[bayes_df["is_valid_bayes"]].copy()
    adj_eval = adj_df[adj_df["is_eval_adjoint"]].copy()

    # 1. Combined 2x3 PNG dashboard
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 10.8), dpi=200)
    _draw_design_bayes_convergence(axes[0, 0], bayes_df, bayes_ok, stat_row)
    _draw_design_adjoint_convergence(axes[0, 1], adj_df, stat_row)
    _draw_design_compute_hours(axes[0, 2], df, stat_row)
    _draw_design_phase_variability(axes[1, 0], bayes_ok, adj_eval, stat_row)
    _draw_design_status_runtime(axes[1, 1], df)
    _draw_design_param_spread(axes[1, 2], design_param_df, show_legend=True)

    fig.suptitle(
        f"{defn.get('name', dname)} — Bayesian & Adjoint Convergence & Statistical Variability ({stage_label.upper()})",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    # 2. Individual standalone SVG + PDF panels
    n_p = max(len(design_param_df), 8)
    param_fig_h = max(5.2, 0.34 * n_p + 1.8)
    _save_standalone_panel(
        lambda ax: _draw_design_bayes_convergence(ax, bayes_df, bayes_ok, stat_row),
        panels_dir, "01_bayesian_convergence", figsize=(7.6, 5.2), suptitle=design_title,
    )
    _save_standalone_panel(
        lambda ax: _draw_design_adjoint_convergence(ax, adj_df, stat_row),
        panels_dir, "02_adjoint_convergence", figsize=(7.6, 5.2), suptitle=design_title,
    )
    _save_standalone_panel(
        lambda ax: _draw_design_compute_hours(ax, df, stat_row),
        panels_dir, "03_trajectory_vs_compute_hours", figsize=(7.6, 5.2), suptitle=design_title,
    )
    _save_standalone_panel(
        lambda ax: _draw_design_phase_variability(ax, bayes_ok, adj_eval, stat_row),
        panels_dir, "04_phase_variability", figsize=(7.6, 5.2), suptitle=design_title,
    )
    _save_standalone_panel(
        lambda ax: _draw_design_status_runtime(ax, df),
        panels_dir, "05_status_and_runtime_variability", figsize=(7.6, 5.2), suptitle=design_title,
    )
    _save_standalone_panel(
        lambda ax: _draw_design_param_spread(ax, design_param_df, show_legend=True),
        panels_dir, "06_normalized_parameter_spread", figsize=(7.8, param_fig_h), suptitle=design_title,
    )


# =============================================================================
# Figure 1 Panels: Cross-Design Convergence Overview
# =============================================================================

def _draw_overview_bayes_vs_eval(ax, active_designs, per_design_dfs, by_df, cmap):
    _style_axis(ax)
    for dname in active_designs:
        df = per_design_dfs[dname]
        b_ok = df[df["is_valid_bayes"]]
        if len(b_ok) == 0:
            continue
        row = by_df[by_df["design_name"] == dname].iloc[0]
        ax.step(
            b_ok["evaluation_id"], b_ok["best_cl_fm_stage"], where="post",
            lw=2.1, color=cmap[dname],
            label=f"{row['short_name']} (best={row['bayes_best_cl_fm']:.3g}, n={int(row['bayes_ok_evals'])}/{int(row['bayes_total_evals'])})",
        )
    ax.axhline(0.2, color="#212529", ls="--", lw=1.2, alpha=0.75, label="Target 0.2 dB/km")
    ax.set_yscale("log")
    ax.set_xlabel("Bayesian Evaluation Index")
    ax.set_ylabel("Best-So-Far LP_01 CL_FM [dB/km]")
    ax.set_title("Bayesian Convergence Across Active Designs (vs Evaluation #)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.92)


def _draw_overview_bayes_vs_hours(ax, active_designs, per_design_dfs, by_df, cmap):
    _style_axis(ax)
    for dname in active_designs:
        df = per_design_dfs[dname]
        b_ok = df[df["is_valid_bayes"]]
        if len(b_ok) == 0:
            continue
        row = by_df[by_df["design_name"] == dname].iloc[0]
        ax.step(
            b_ok["stage_compute_hours"], b_ok["best_cl_fm_stage"], where="post",
            lw=2.1, color=cmap[dname],
            label=f"{row['short_name']} ({row['bayes_compute_hours']:.1f}h)",
        )
    ax.axhline(0.2, color="#212529", ls="--", lw=1.2, alpha=0.75, label="Target 0.2 dB/km")
    ax.set_yscale("log")
    ax.set_xlabel("Bayesian Compute Time [Hours]")
    ax.set_ylabel("Best-So-Far LP_01 CL_FM [dB/km]")
    ax.set_title("Bayesian Convergence Speed (vs Cumulative Solver Compute Hours)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.92)


def _draw_overview_adjoint(ax, active_designs, per_design_dfs, by_df, cmap):
    _style_axis(ax)
    adj_active = [d for d in active_designs if len(per_design_dfs[d][per_design_dfs[d]["is_eval_adjoint"]]) > 0]
    if adj_active:
        for dname in adj_active:
            df = per_design_dfs[dname]
            a_eval = df[df["is_eval_adjoint"]]
            row = by_df[by_df["design_name"] == dname].iloc[0]
            j_init = float(row["adj_initial_obj"])
            delta_best = a_eval["best_objective_so_far"].to_numpy(dtype=float) - j_init
            ax.step(
                a_eval["evaluation_id"], delta_best, where="post",
                lw=2.2, color=cmap[dname],
                label=f"{row['short_name']} (ΔJ={row['adj_obj_delta']:.3f}, CL {row['adj_cl_fm_reduction_pct']:+.1f}%)",
            )
            acc = a_eval[a_eval["status"] == "accepted"]
            if len(acc) > 0:
                ax.scatter(
                    acc["evaluation_id"],
                    acc["best_objective_so_far"].to_numpy(dtype=float) - j_init,
                    s=36, color=cmap[dname], edgecolors="black", linewidths=0.7, zorder=5,
                )
        ax.axhline(0.0, color="#6c757d", ls=":", lw=1.1)
        ax.set_xlabel("Adjoint Evaluation Index")
        ax.set_ylabel("Objective Improvement (Best J - Initial J)")
        ax.set_title("Adjoint Method Convergence Across Designs (Normalized to J_initial)", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8.0, loc="lower left", framealpha=0.92)
    else:
        ax.text(
            0.5, 0.5, "No designs have entered Stage 2 (Adjoint Method) yet",
            ha="center", va="center", transform=ax.transAxes, fontsize=10.5, color="#495057",
        )
        ax.set_title("Adjoint Method Convergence Across Designs", fontsize=11, fontweight="bold")


def _draw_overview_stage_reduction(ax, by_df):
    _style_axis(ax, grid_axis="y")
    sub_b = by_df[by_df["bayes_ok_evals"] > 0].copy()
    if len(sub_b) > 0:
        x = np.arange(len(sub_b))
        w = 0.26
        ax.bar(x - w, sub_b["bayes_first_cl_fm"], w, color="#adb5bd", edgecolor="black", label="1st Valid Bayes Eval")
        ax.bar(x, sub_b["bayes_best_cl_fm"], w, color="#457b9d", edgecolor="black", label="Bayesian Best")
        adj_vals = sub_b["adj_best_cl_fm"].to_numpy(dtype=float)
        has_adj = np.isfinite(adj_vals)
        if np.any(has_adj):
            ax.bar(x[has_adj] + w, adj_vals[has_adj], w, color="#e63946", edgecolor="black", label="Adjoint Best")

        for xi, (_, r) in zip(x, sub_b.iterrows()):
            if math.isfinite(r["adj_best_cl_fm"]):
                val = r["adj_best_cl_fm"]
                x_txt = xi + w
            elif math.isfinite(r["bayes_best_cl_fm"]):
                val = r["bayes_best_cl_fm"]
                x_txt = xi
            else:
                continue
            lbl_v = f"{val:.2e}" if val < 0.01 else f"{val:.4f}"
            ax.text(
                x_txt, val * 1.25, lbl_v,
                ha="center", va="bottom", fontsize=7.2, rotation=90, color="#111827", fontweight="bold",
            )
        ax.axhline(0.2, color="#2a9d8f", ls="--", lw=1.2, label="Target 0.2 dB/km")
        ax.set_yscale("log")
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(ylo, yhi * 3.0)
        ax.set_xticks(x)
        ax.set_xticklabels(sub_b["short_name"].tolist(), fontsize=8.4, rotation=15, ha="right")
        ax.set_ylabel("LP_01 Confinement Loss CL_FM [dB/km] (log)")
        ax.set_title("Stage-by-Stage Loss Reduction (Initial -> Bayes -> Adjoint)", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8.0, loc="upper right", framealpha=0.92)
    else:
        ax.text(0.5, 0.5, "No valid evaluations yet", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Stage-by-Stage Loss Reduction", fontsize=11, fontweight="bold")


def plot_all_designs_overview(
    campaign_data: dict,
    stats_bundle: dict,
    plots_dir: Path,
):
    """Figure 1: Cross-design Bayesian & Adjoint convergence comparison + individual SVG/PDFs."""
    by_df: pd.DataFrame = stats_bundle["by_design_df"]
    active_designs: list[str] = campaign_data["active_designs"]
    pending_designs: list[str] = campaign_data["pending_designs"]
    per_design_dfs: dict[str, pd.DataFrame] = campaign_data["per_design_dfs"]
    cmap = _design_color_map(campaign_data["design_names"])

    fig, axes = plt.subplots(2, 2, figsize=(17.5, 11.2), dpi=200)
    _draw_overview_bayes_vs_eval(axes[0, 0], active_designs, per_design_dfs, by_df, cmap)
    _draw_overview_bayes_vs_hours(axes[0, 1], active_designs, per_design_dfs, by_df, cmap)
    _draw_overview_adjoint(axes[1, 0], active_designs, per_design_dfs, by_df, cmap)
    _draw_overview_stage_reduction(axes[1, 1], by_df)

    pending_note = (
        f"Pending designs (0 evals so far): {', '.join(d[:10] for d in pending_designs)}"
        if pending_designs
        else "All discovered designs have active optimization data."
    )
    fig.suptitle(
        f"AR-HCF Two-Stage Optimization Convergence Overview ({len(active_designs)}/{len(campaign_data['design_names'])} Active Designs)",
        fontsize=14, fontweight="bold", y=0.985,
    )
    fig.text(0.5, 0.008, pending_note, ha="center", fontsize=8.8, color="#495057", style="italic")
    fig.tight_layout(rect=[0, 0.025, 1, 0.955])
    fig.savefig(plots_dir / "01_all_designs_convergence_overview.png", bbox_inches="tight")
    plt.close(fig)

    pdir = plots_dir / "panels" / "01_all_designs_convergence_overview"
    _save_standalone_panel(
        lambda ax: _draw_overview_bayes_vs_eval(ax, active_designs, per_design_dfs, by_df, cmap),
        pdir, "01_bayesian_convergence_vs_eval", figsize=(8.4, 5.4),
    )
    _save_standalone_panel(
        lambda ax: _draw_overview_bayes_vs_hours(ax, active_designs, per_design_dfs, by_df, cmap),
        pdir, "02_bayesian_convergence_vs_hours", figsize=(8.4, 5.4),
    )
    _save_standalone_panel(
        lambda ax: _draw_overview_adjoint(ax, active_designs, per_design_dfs, by_df, cmap),
        pdir, "03_adjoint_objective_convergence", figsize=(8.4, 5.4),
    )
    _save_standalone_panel(
        lambda ax: _draw_overview_stage_reduction(ax, by_df),
        pdir, "04_stage_by_stage_loss_reduction", figsize=(8.4, 5.4),
    )


# =============================================================================
# Figure 2 Panels: Metric Variability & Distributions
# =============================================================================

def _draw_var_distributions(ax, active_b: pd.DataFrame, per_design_dfs: dict[str, pd.DataFrame]):
    _style_axis(ax, grid_axis="y")
    if len(active_b) > 0:
        groups, positions, colors, tick_pos, tick_lbls = [], [], [], [], []
        cursor = 1.0
        for _, r in active_b.iterrows():
            dname = r["design_name"]
            df = per_design_dfs[dname]
            b_vals = df[df["is_valid_bayes"]]["log10_cl_fm"].dropna().to_numpy(dtype=float)
            a_vals = df[df["is_eval_adjoint"]]["log10_cl_fm"].dropna().to_numpy(dtype=float)

            if len(a_vals) > 0:
                groups.extend([b_vals, a_vals])
                positions.extend([cursor - 0.18, cursor + 0.18])
                colors.extend(["#457b9d", "#e63946"])
            else:
                groups.append(b_vals)
                positions.append(cursor)
                colors.append("#457b9d")
            tick_pos.append(cursor)
            tick_lbls.append(f"{r['short_name']}\n(OOM={r['bayes_cl_orders_of_magnitude']:.1f})")
            cursor += 1.0

        _safe_violin_and_box(ax, groups, positions, colors, widths=0.34)
        ax.axhline(math.log10(0.2), color="#2a9d8f", ls="--", lw=1.2, label="Target log10(0.2) = -0.70")
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_lbls, fontsize=8.3, rotation=12, ha="right")
        handles = [
            mpatches.Patch(color="#457b9d", alpha=0.7, label="Stage 1: Bayesian (all valid)"),
            mpatches.Patch(color="#e63946", alpha=0.7, label="Stage 2: Adjoint (all evals)"),
            plt.Line2D([0], [0], color="#2a9d8f", ls="--", lw=1.3, label="0.2 dB/km target"),
        ]
        ax.legend(handles=handles, fontsize=8.0, loc="upper left", framealpha=0.92)
    else:
        ax.text(0.5, 0.5, "No valid evaluations yet", ha="center", va="center", transform=ax.transAxes)
    ax.set_ylabel("log10(CL_FM [dB/km])")
    ax.set_title("Confinement Loss Distribution & Dynamic Range (Orders of Magnitude)", fontsize=11, fontweight="bold")


def _draw_var_dispersion_metrics(ax, active_b: pd.DataFrame):
    _style_axis(ax, grid_axis="y")
    if len(active_b) > 0:
        x = np.arange(len(active_b))
        w = 0.21
        b_sd = active_b["bayes_log10_cl_std"].to_numpy(dtype=float)
        b_iqr = active_b["bayes_log10_cl_iqr"].to_numpy(dtype=float)
        b_mad = active_b["bayes_log10_cl_mad"].to_numpy(dtype=float)
        a_sd = active_b["adj_log10_cl_std"].fillna(0.0).to_numpy(dtype=float)

        ax.bar(x - 1.5 * w, b_sd, w, color="#1d3557", edgecolor="black", label="Bayes SD(log10 CL)")
        ax.bar(x - 0.5 * w, b_iqr, w, color="#457b9d", edgecolor="black", label="Bayes IQR(log10 CL)")
        ax.bar(x + 0.5 * w, b_mad, w, color="#2a9d8f", edgecolor="black", label="Bayes MAD(log10 CL)")
        ax.bar(x + 1.5 * w, a_sd, w, color="#e63946", edgecolor="black", label="Adjoint SD(log10 CL)")

        for xi, (_, r) in zip(x, active_b.iterrows()):
            cv = r["bayes_cl_cv"]
            if math.isfinite(cv):
                grp_top = max(
                    r["bayes_log10_cl_std"],
                    r["bayes_log10_cl_iqr"],
                    r["bayes_log10_cl_mad"],
                    r["adj_log10_cl_std"] if math.isfinite(r["adj_log10_cl_std"]) else 0.0,
                )
                ax.text(
                    xi, grp_top + 0.03,
                    f"Raw CV={cv:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1d3557",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(active_b["short_name"].tolist(), fontsize=8.3, rotation=12, ha="right")
        ax.set_ylabel("Dispersion in log10(CL_FM [dB/km])")
        ax.set_title("Statistical Spread Metrics (with Raw CL_FM Coefficient of Variation)", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8.0, loc="upper left", ncol=2, framealpha=0.92)
        _, yhi = ax.get_ylim()
        ax.set_ylim(0.0, yhi * 1.15)
    else:
        ax.text(0.5, 0.5, "No dispersion stats yet", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Statistical Spread Metrics", fontsize=11, fontweight="bold")


def _draw_var_q1_vs_q4(ax, active_b: pd.DataFrame):
    _style_axis(ax, grid_axis="y")
    q_sub = active_b[active_b["bayes_q1_log10_cl_median"].notna() & active_b["bayes_q4_log10_cl_median"].notna()]
    if len(q_sub) > 0:
        x = np.arange(len(q_sub))
        q1_m = q_sub["bayes_q1_log10_cl_median"].to_numpy(dtype=float)
        q4_m = q_sub["bayes_q4_log10_cl_median"].to_numpy(dtype=float)
        q1_half_iqr = 0.5 * q_sub["bayes_q1_log10_cl_iqr"].to_numpy(dtype=float)
        q4_half_iqr = 0.5 * q_sub["bayes_q4_log10_cl_iqr"].to_numpy(dtype=float)

        ax.errorbar(
            x - 0.14, q1_m, yerr=q1_half_iqr, fmt="o", markersize=7, capsize=5, elinewidth=2.0,
            color="#457b9d", ecolor="#457b9d", label="Early Bayes (Q1: first 25% evals, Med ± ½IQR)",
        )
        ax.errorbar(
            x + 0.14, q4_m, yerr=q4_half_iqr, fmt="s", markersize=7, capsize=5, elinewidth=2.0,
            color="#e63946", ecolor="#e63946", label="Late Bayes (Q4: final 25% evals, Med ± ½IQR)",
        )
        for xi, m1, m4, (_, r) in zip(x, q1_m, q4_m, q_sub.iterrows()):
            ax.annotate(
                "", xy=(xi + 0.12, m4), xytext=(xi - 0.12, m1),
                arrowprops=dict(arrowstyle="->", color="#495057", lw=1.2, alpha=0.7),
            )
            ax.text(
                xi, max(m1 + q1_half_iqr[xi], m4 + q4_half_iqr[xi]) + 0.12,
                f"IQR {r['bayes_q4_over_q1_iqr_ratio']:.2f}x",
                ha="center", va="bottom", fontsize=7.6, color="#212529",
            )
        ax.axhline(math.log10(0.2), color="#2a9d8f", ls="--", lw=1.2, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(q_sub["short_name"].tolist(), fontsize=8.3, rotation=12, ha="right")
        ax.set_ylabel("log10(CL_FM [dB/km])")
        ax.set_title("Exploration-to-Exploitation Shift: Bayesian Q1 vs Q4 Median & IQR", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8.0, loc="lower left", framealpha=0.92)
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(ylo, yhi + 0.12 * max(yhi - ylo, 1.0))
    else:
        ax.text(0.5, 0.5, "Need >= 8 valid evals per design for Q1 vs Q4 comparison", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Exploration-to-Exploitation Shift (Q1 vs Q4)", fontsize=11, fontweight="bold")


def _draw_var_adjoint_tradeoff(ax, by_df: pd.DataFrame, per_design_dfs: dict[str, pd.DataFrame], cmap: dict[str, str]):
    _style_axis(ax)
    adj_rows = by_df[by_df["adj_total_evals"] > 0]
    if len(adj_rows) > 0:
        all_fm, all_hom = [], []
        for _, r in adj_rows.iterrows():
            dname = r["design_name"]
            df = per_design_dfs[dname]
            sub = df[df["is_eval_adjoint"] & df["cl_hom"].notna() & (df["cl_hom"] > 0)]
            if len(sub) == 0:
                continue
            col = cmap[dname]
            acc = sub[sub["is_valid_adjoint"]]
            rej = sub[~sub["is_valid_adjoint"]]
            if len(rej) > 0:
                ax.scatter(rej["cl_fm"], rej["cl_hom"], s=24, marker="x", color=col, alpha=0.55)
            if len(acc) > 0:
                ax.scatter(
                    acc["cl_fm"], acc["cl_hom"], s=42, marker="o", color=col, edgecolors="black",
                    linewidths=0.6, alpha=0.88,
                    label=f"{r['short_name']} (HOMER {r['adj_initial_homer']:.1f}->{r['adj_best_homer']:.1f})",
                )
            if math.isfinite(r["adj_initial_cl_fm"]) and math.isfinite(r["adj_best_cl_fm"]):
                ax.annotate(
                    "", xy=(r["adj_best_cl_fm"], r["adj_best_cl_hom"]),
                    xytext=(r["adj_initial_cl_fm"], r["adj_initial_cl_hom"]),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.6), zorder=6,
                )
                ax.scatter(
                    [r["adj_best_cl_fm"]], [r["adj_best_cl_hom"]], s=140, marker="*",
                    color=col, edgecolors="black", linewidths=0.9, zorder=7,
                )
            all_fm.extend(sub["cl_fm"].tolist())
            all_hom.extend(sub["cl_hom"].tolist())

        ax.set_xscale("log")
        ax.set_yscale("log")
        if all_fm and all_hom:
            xlo = min(all_fm) * 0.55
            xhi = max(max(all_fm), 0.3) * 1.8
            ylo = min(all_hom) * 0.55
            yhi = max(all_hom) * 1.8
            xs = np.logspace(math.log10(xlo), math.log10(xhi), 100)
            for homer_iso in (1, 10, 50, 100, 500):
                ys = homer_iso * xs
                mask = (ys >= ylo) & (ys <= yhi)
                if np.any(mask):
                    ax.plot(xs[mask], ys[mask], ls=":", lw=0.9, color="#6c757d", alpha=0.7)
                    idx_lbl = int(np.where(mask)[0][-1])
                    ax.text(xs[idx_lbl], ys[idx_lbl], f"HOMER={homer_iso}", fontsize=7.0, color="#495057", ha="right", va="bottom")
            ax.set_xlim(xlo, xhi)
            ax.set_ylim(ylo, yhi)
        ax.axvline(0.2, color="#2a9d8f", ls="--", lw=1.3, label="Target CL_FM = 0.2")
        ax.set_xlabel("Fundamental Mode Loss CL_FM [dB/km] (log)")
        ax.set_ylabel("Higher-Order Mode Loss CL_HOM (LP_11) [dB/km] (log)")
        ax.set_title("Adjoint Multi-Mode Trade-Off Landscape (Arrows: Initial -> Best)", fontsize=11, fontweight="bold")
        ax.legend(fontsize=7.6, loc="lower right", framealpha=0.92)
    else:
        ax.text(0.5, 0.5, "No Adjoint evaluations yet", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Adjoint Multi-Mode Trade-Off Landscape", fontsize=11, fontweight="bold")


def plot_metric_variability_and_distributions(
    campaign_data: dict,
    stats_bundle: dict,
    plots_dir: Path,
):
    """Figure 2: Statistical dispersion, distributional spread, and multi-mode Adjoint trade-off."""
    by_df: pd.DataFrame = stats_bundle["by_design_df"]
    active_b = by_df[by_df["bayes_ok_evals"] > 0].copy()
    per_design_dfs: dict[str, pd.DataFrame] = campaign_data["per_design_dfs"]
    cmap = _design_color_map(campaign_data["design_names"])

    fig, axes = plt.subplots(2, 2, figsize=(18.0, 11.4), dpi=200)
    _draw_var_distributions(axes[0, 0], active_b, per_design_dfs)
    _draw_var_dispersion_metrics(axes[0, 1], active_b)
    _draw_var_q1_vs_q4(axes[1, 0], active_b)
    _draw_var_adjoint_tradeoff(axes[1, 1], by_df, per_design_dfs, cmap)

    fig.suptitle("AR-HCF Optimization Data Variability & Statistical Dispersion Across Designs", fontsize=14, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0.01, 1, 0.955])
    fig.savefig(plots_dir / "02_metric_variability_and_distributions.png", bbox_inches="tight")
    plt.close(fig)

    pdir = plots_dir / "panels" / "02_metric_variability_and_distributions"
    _save_standalone_panel(
        lambda ax: _draw_var_distributions(ax, active_b, per_design_dfs),
        pdir, "01_loss_distribution_and_dynamic_range", figsize=(8.6, 5.4),
    )
    _save_standalone_panel(
        lambda ax: _draw_var_dispersion_metrics(ax, active_b),
        pdir, "02_statistical_spread_metrics", figsize=(8.6, 5.4),
    )
    _save_standalone_panel(
        lambda ax: _draw_var_q1_vs_q4(ax, active_b),
        pdir, "03_bayesian_q1_vs_q4_shift", figsize=(8.6, 5.4),
    )
    _save_standalone_panel(
        lambda ax: _draw_var_adjoint_tradeoff(ax, by_df, per_design_dfs, cmap),
        pdir, "04_adjoint_multimode_tradeoff", figsize=(8.6, 5.4),
    )


# =============================================================================
# Figure 3 Panels: Solver Reliability, Runtime Variability & Compute Budget
# =============================================================================

def _draw_reliability_outcomes(ax, active_df: pd.DataFrame):
    _style_axis(ax, grid_axis="x")
    bar_labels, bars_data = [], []
    for _, r in active_df.iterrows():
        if r["bayes_total_evals"] > 0:
            bt = r["bayes_total_evals"]
            bar_labels.append(f"{r['short_name']} [Bayes, n={int(bt)}]")
            bars_data.append({
                "ok": 100.0 * r["bayes_ok_evals"] / bt,
                "unresolved_modes": 100.0 * r["bayes_unresolved_modes"] / bt,
                "resource_limit": 100.0 * r["bayes_resource_limit"] / bt,
                "accepted": 0.0, "initial": 0.0, "rejected_line_search": 0.0,
            })
        if r["adj_total_evals"] > 0:
            at = r["adj_total_evals"]
            bar_labels.append(f"{r['short_name']} [Adj, n={int(at)}]")
            bars_data.append({
                "ok": 0.0, "unresolved_modes": 0.0, "resource_limit": 0.0,
                "accepted": 100.0 * r["adj_accepted_evals"] / at,
                "initial": 100.0 * r["adj_initial_evals"] / at,
                "rejected_line_search": 100.0 * r["adj_rejected_evals"] / at,
            })

    if bar_labels:
        y = np.arange(len(bar_labels))
        left = np.zeros(len(bar_labels))
        cats = [
            ("ok", "Bayes: ok"),
            ("unresolved_modes", "Bayes: unresolved_modes"),
            ("resource_limit", "Bayes: resource_limit"),
            ("accepted", "Adjoint: accepted"),
            ("initial", "Adjoint: initial/restart"),
            ("rejected_line_search", "Adjoint: rejected"),
        ]
        for key, lbl in cats:
            vals = np.array([b[key] for b in bars_data], dtype=float)
            if np.any(vals > 0):
                ax.barh(y, vals, left=left, height=0.62, color=STATUS_COLORS[key], edgecolor="white", linewidth=0.6, label=lbl)
                for yi, (lv, v) in enumerate(zip(left, vals)):
                    if v >= 8.0:
                        ax.text(lv + v / 2.0, yi, f"{v:.1f}%", va="center", ha="center", fontsize=7.6, color="white", fontweight="bold")
                left += vals
        ax.set_yticks(y)
        ax.set_yticklabels(bar_labels, fontsize=8.3)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Percentage of Evaluations [%]")
        ax.set_title("Solver Outcome Composition by Design & Stage", fontsize=11, fontweight="bold")
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True)
    else:
        ax.text(0.5, 0.5, "No logged evaluations yet", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Solver Outcome Composition by Design & Stage", fontsize=11, fontweight="bold")
    return len(bar_labels)


def _draw_reliability_rolling(ax, active_df: pd.DataFrame, per_design_dfs: dict[str, pd.DataFrame], cmap: dict[str, str]):
    _style_axis(ax)
    plotted_roll = False
    for _, r in active_df.iterrows():
        dname = r["design_name"]
        b_df = per_design_dfs[dname]
        b_df = b_df[b_df["stage"] == "bayesian"]
        if len(b_df) < 5:
            continue
        win = max(10, min(60, len(b_df) // 10))
        ok_series = b_df["is_valid_bayes"].astype(float) * 100.0
        roll_ok = ok_series.rolling(window=win, min_periods=1).mean().to_numpy()
        ax.plot(
            b_df["evaluation_id"].to_numpy(dtype=float), roll_ok,
            lw=1.9, color=cmap[dname],
            label=f"{r['short_name']} (overall {r['bayes_ok_rate_pct']:.1f}%)",
        )
        plotted_roll = True
    if plotted_roll:
        ax.set_ylim(-3, 105)
        ax.set_xlabel("Bayesian Evaluation Index")
        ax.set_ylabel("Rolling Valid 'ok' Rate [%]")
        ax.set_title("Bayesian Solver Feasibility Rate Trajectory (Rolling Window)", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8.0, loc="lower left", framealpha=0.92)
    else:
        ax.text(0.5, 0.5, "Insufficient Bayesian evaluations", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Bayesian Solver Feasibility Rate Trajectory", fontsize=11, fontweight="bold")


def _draw_reliability_runtime(ax, active_df: pd.DataFrame, per_design_dfs: dict[str, pd.DataFrame]):
    _style_axis(ax, grid_axis="y")
    rt_groups, rt_lbls, rt_cols = [], [], []
    for _, r in active_df.iterrows():
        df = per_design_dfs[r["design_name"]]
        for stg, col, tag in (("bayesian", "#457b9d", "Bayes"), ("adjoint", "#e63946", "Adj")):
            sub = df[df["stage"] == stg]["elapsed_seconds"].dropna().to_numpy(dtype=float)
            if sub.size > 0:
                rt_groups.append(sub)
                rt_lbls.append(f"{r['short_name'][:14]}\n{tag}")
                rt_cols.append(col)
    if rt_groups:
        pos = list(range(1, len(rt_groups) + 1))
        _safe_violin_and_box(ax, rt_groups, pos, rt_cols, widths=0.55)
        ax.set_xticks(pos)
        ax.set_xticklabels(rt_lbls, fontsize=8.0, rotation=15, ha="right")
        for p_i, arr in zip(pos, rt_groups):
            mu = float(np.mean(arr))
            sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            ax.text(
                p_i, float(np.percentile(arr, 95)) + 20.0,
                f"{mu:.0f}±{sd:.0f}s", ha="center", va="bottom", fontsize=7.3,
            )
        _, yhi = ax.get_ylim()
        ax.set_ylim(0.0, yhi * 1.13)
        ax.set_ylabel("Solver Evaluation Time [seconds]")
        ax.set_title("Per-Evaluation Solver Runtime Variability (Mean ± SD)", fontsize=11, fontweight="bold")
    else:
        ax.text(0.5, 0.5, "No runtime records", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Per-Evaluation Solver Runtime Variability", fontsize=11, fontweight="bold")


def _draw_reliability_compute_budget(ax, active_df: pd.DataFrame):
    _style_axis(ax, grid_axis="y")
    if len(active_df) > 0:
        x = np.arange(len(active_df))
        bh = active_df["bayes_compute_hours"].to_numpy(dtype=float)
        ah = active_df["adj_compute_hours"].to_numpy(dtype=float)
        ax.bar(x, bh, 0.55, color="#457b9d", edgecolor="black", label="Bayesian Compute Hours")
        ax.bar(x, ah, 0.55, bottom=bh, color="#e63946", edgecolor="black", label="Adjoint Compute Hours")
        for xi, (_, r) in zip(x, active_df.iterrows()):
            tot_h = r["total_compute_hours"]
            rate = r["total_evaluations"] / max(tot_h, 1e-6)
            ax.text(
                xi, tot_h + 0.6,
                f"{tot_h:.1f}h\n({int(r['total_evaluations'])} evals\n{rate:.1f}/hr)",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(active_df["short_name"].tolist(), fontsize=8.3, rotation=12, ha="right")
        ax.set_ylabel("Cumulative Solver Compute Hours [h]")
        ax.set_title("Total Solver Compute Budget & Evaluation Throughput", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8.2, loc="upper right", framealpha=0.92)
        _, yhi = ax.get_ylim()
        ax.set_ylim(0.0, yhi * 1.22)
    else:
        ax.text(0.5, 0.5, "No compute logs yet", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Total Solver Compute Budget & Evaluation Throughput", fontsize=11, fontweight="bold")


def plot_solver_reliability_and_runtime(
    campaign_data: dict,
    stats_bundle: dict,
    plots_dir: Path,
):
    """Figure 3: Solver outcome breakdown, rolling success rate, runtime distributions & compute budget."""
    by_df: pd.DataFrame = stats_bundle["by_design_df"]
    active_df = by_df[by_df["total_evaluations"] > 0].copy()
    per_design_dfs: dict[str, pd.DataFrame] = campaign_data["per_design_dfs"]
    cmap = _design_color_map(campaign_data["design_names"])

    fig_h = max(10.8, 7.6 + 0.38 * len(active_df) * 2)
    fig, axes = plt.subplots(2, 2, figsize=(17.5, fig_h), dpi=200)
    n_outcome_bars = _draw_reliability_outcomes(axes[0, 0], active_df)
    _draw_reliability_rolling(axes[0, 1], active_df, per_design_dfs, cmap)
    _draw_reliability_runtime(axes[1, 0], active_df, per_design_dfs)
    _draw_reliability_compute_budget(axes[1, 1], active_df)

    fig.suptitle("AR-HCF Campaign Solver Reliability, Runtime Spread & Compute Budget", fontsize=14, fontweight="bold", y=0.985)
    fig.subplots_adjust(hspace=0.38, wspace=0.24, top=0.92, bottom=0.10)
    fig.savefig(plots_dir / "03_solver_reliability_and_runtime_stats.png", bbox_inches="tight")
    plt.close(fig)

    pdir = plots_dir / "panels" / "03_solver_reliability_and_runtime_stats"
    _save_standalone_panel(
        lambda ax: _draw_reliability_outcomes(ax, active_df),
        pdir, "01_solver_outcome_composition", figsize=(8.8, max(4.8, 2.2 + 0.48 * n_outcome_bars)),
    )
    _save_standalone_panel(
        lambda ax: _draw_reliability_rolling(ax, active_df, per_design_dfs, cmap),
        pdir, "02_bayesian_feasibility_trajectory", figsize=(8.4, 5.2),
    )
    _save_standalone_panel(
        lambda ax: _draw_reliability_runtime(ax, active_df, per_design_dfs),
        pdir, "03_solver_runtime_variability", figsize=(8.4, 5.2),
    )
    _save_standalone_panel(
        lambda ax: _draw_reliability_compute_budget(ax, active_df),
        pdir, "04_compute_budget_and_throughput", figsize=(8.4, 5.2),
    )


# =============================================================================
# Figure 4 Panels: Parameter Space Variability & Loss Sensitivity
# =============================================================================

def _draw_param_sensitivity_scatter(ax, param_df: pd.DataFrame, cmap: dict[str, str]):
    _style_axis(ax)
    valid_sp = param_df[param_df["spearman_r_vs_log10_cl"].notna() & param_df["norm_std"].notna()].copy()
    if len(valid_sp) > 0:
        for dname, grp in valid_sp.groupby("design_name", sort=False):
            ax.scatter(
                grp["norm_std"], grp["spearman_r_vs_log10_cl"].abs(),
                s=52, alpha=0.82, color=cmap[dname], edgecolors="black", linewidths=0.6,
                label=str(grp["short_name"].iloc[0]),
            )
        valid_sp["score"] = valid_sp["spearman_r_vs_log10_cl"].abs()
        top_hits = valid_sp.sort_values("score", ascending=False).head(8)
        placed_pts: list[tuple[float, float]] = []
        cand_offsets = [(5, 4), (-52, -10), (5, -10), (-55, 5), (7, 10), (-58, -16)]
        for _, hr in top_hits.iterrows():
            px = float(hr["norm_std"])
            py = float(abs(hr["spearman_r_vs_log10_cl"]))
            chosen_off = cand_offsets[0]
            for off_x, off_y in cand_offsets:
                est_x = px + off_x * 0.0018
                est_y = py + off_y * 0.0045
                if all(abs(est_x - ox) > 0.045 or abs(est_y - oy) > 0.042 for ox, oy in placed_pts):
                    chosen_off = (off_x, off_y)
                    break
            placed_pts.append((px + chosen_off[0] * 0.0018, py + chosen_off[1] * 0.0045))
            ax.annotate(
                f"{hr['short_name'][:3]}:{hr['parameter']}",
                (px, py),
                textcoords="offset points", xytext=chosen_off, fontsize=7.4, color="#212529",
            )
        ax.set_xlim(max(0.05, valid_sp["norm_std"].min() - 0.03), valid_sp["norm_std"].max() + 0.04)
        ax.axvline(1.0 / math.sqrt(12.0), color="#6c757d", ls="--", lw=1.1, label="Uniform[0,1] σ ≈ 0.289")
        ax.set_xlabel("Normalized Parameter Std Dev (σ / Bound Span)")
        ax.set_ylabel("|Spearman r| vs log10(CL_FM)")
        ax.set_title("Parameter Exploration Spread vs Confinement Loss Sensitivity", fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=7.6, loc="upper left", framealpha=0.92)
    else:
        ax.text(0.5, 0.5, "Insufficient parameter samples for correlation", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Parameter Exploration Spread vs Confinement Loss Sensitivity", fontsize=10.5, fontweight="bold")


def plot_parameter_variability_across_designs(
    campaign_data: dict,
    stats_bundle: dict,
    plots_dir: Path,
):
    """Figure 4: Adaptive multi-design normalized parameter exploration, shifts, and sensitivity."""
    param_df: pd.DataFrame = stats_bundle["param_df"]
    if len(param_df) == 0:
        return

    active_groups = [
        (dname, grp.copy())
        for dname, grp in param_df.groupby("design_name", sort=False)
        if grp["n_valid_bayes"].max() > 0
    ]
    if not active_groups:
        return

    cmap = _design_color_map(campaign_data["design_names"])
    n_panels = len(active_groups) + 1
    ncols = 2 if n_panels <= 6 else 3
    nrows = math.ceil(n_panels / ncols)
    max_params = max(len(g) for _, g in active_groups)
    row_h = max(4.2, 0.36 * max_params + 1.4)

    fig, axes = plt.subplots(nrows, ncols, figsize=(8.8 * ncols, row_h * nrows), dpi=200)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, (dname, sub) in enumerate(active_groups):
        short_name = str(sub["short_name"].iloc[0])
        n_p = len(sub)
        n_val = int(sub["n_valid_bayes"].max())
        panel_title = f"{short_name} ({n_p} Parameters, n={n_val} valid)"
        _draw_design_param_spread(axes_flat[idx], sub, title=panel_title, show_legend=False)

    _draw_param_sensitivity_scatter(axes_flat[len(active_groups)], param_df, cmap)

    for extra_i in range(n_panels, len(axes_flat)):
        axes_flat[extra_i].axis("off")

    legend_handles = [
        plt.Line2D([0], [0], color="#adb5bd", lw=3.0, label="5–95% Bayesian Span"),
        plt.Line2D([0], [0], color="#457b9d", lw=6.5, label="Bayesian IQR (25–75%)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="w", markeredgecolor="#1d3557", markersize=6, label="Median"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#f4a261", markeredgecolor="k", markersize=8, label="Bayesian Best"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#e63946", markeredgecolor="k", markersize=10, label="Adjoint Best"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.962), ncol=5, fontsize=9.0, frameon=True)
    fig.suptitle("Geometric Parameter Space Variability, Sensitivity & Bayesian-to-Adjoint Shifts", fontsize=14, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0.01, 1, 0.938])
    fig.savefig(plots_dir / "04_parameter_variability_across_designs.png", bbox_inches="tight")
    plt.close(fig)

    # Individual standalone SVG + PDF panels
    pdir = plots_dir / "panels" / "04_parameter_variability_across_designs"
    for dname, sub in active_groups:
        short_name = str(sub["short_name"].iloc[0])
        n_p = len(sub)
        n_val = int(sub["n_valid_bayes"].max())
        panel_title = f"{short_name} — Parameter Spread & Optima ({n_p} Params, n={n_val} valid)"
        _save_standalone_panel(
            lambda ax, s=sub, pt=panel_title: _draw_design_param_spread(ax, s, title=pt, show_legend=True),
            pdir, f"{dname}_parameter_variability", figsize=(8.4, max(4.6, 0.34 * n_p + 1.8)),
        )
    _save_standalone_panel(
        lambda ax: _draw_param_sensitivity_scatter(ax, param_df, cmap),
        pdir, "cross_design_parameter_sensitivity_vs_variance", figsize=(8.4, 5.4),
    )


def generate_all_plots(
    campaign_data: dict,
    stats_bundle: dict,
    plots_dir: Path,
    verbose: bool = True,
):
    """Generate combined PNG dashboards and individual SVG/PDF panel exports in subfolders."""
    plots_dir = Path(plots_dir)
    per_design_plots_dir = plots_dir / "per_design"
    per_design_panels_dir = plots_dir / "panels" / "per_design"
    plots_dir.mkdir(parents=True, exist_ok=True)
    per_design_plots_dir.mkdir(parents=True, exist_ok=True)
    per_design_panels_dir.mkdir(parents=True, exist_ok=True)

    active_designs: list[str] = campaign_data["active_designs"]
    definitions: dict[str, dict] = campaign_data["definitions"]
    per_design_dfs: dict[str, pd.DataFrame] = campaign_data["per_design_dfs"]
    by_df: pd.DataFrame = stats_bundle["by_design_df"]
    param_df: pd.DataFrame = stats_bundle["param_df"]

    if verbose:
        print(f"[Plotting] Rendering per-design convergence dashboards + SVG/PDF panels ({len(active_designs)} active designs)...")

    for dname in active_designs:
        srow = by_df[by_df["design_name"] == dname].iloc[0]
        p_sub = param_df[param_df["design_name"] == dname] if len(param_df) else pd.DataFrame()
        _plot_single_design_dashboard(
            dname=dname,
            defn=definitions[dname],
            df=per_design_dfs[dname],
            stat_row=srow,
            design_param_df=p_sub,
            out_path=per_design_plots_dir / f"{dname}_convergence.png",
            panels_dir=per_design_panels_dir / dname,
        )

    if verbose:
        print("[Plotting] Rendering cross-design overview & statistical variability figures + SVG/PDF panels...")

    plot_all_designs_overview(campaign_data, stats_bundle, plots_dir)
    plot_metric_variability_and_distributions(campaign_data, stats_bundle, plots_dir)
    plot_solver_reliability_and_runtime(campaign_data, stats_bundle, plots_dir)
    plot_parameter_variability_across_designs(campaign_data, stats_bundle, plots_dir)

    if verbose:
        svg_count = len(list((plots_dir / "panels").rglob("*.svg")))
        pdf_count = len(list((plots_dir / "panels").rglob("*.pdf")))
        print(
            f"[Plotting] Saved combined PNGs in `{plots_dir}` and "
            f"{svg_count} `.svg` + {pdf_count} `.pdf` individual panels under `{plots_dir / 'panels'}`."
        )
