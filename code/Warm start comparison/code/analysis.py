"""Statistical analysis and publication-quality plotting for the 4-way warm-starter comparison."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from warm_starters import METHOD_LABELS, METHOD_ORDER, METHOD_SHORT_LABELS

# Palette harmonized with `report/main.tex` and `Time reduction/code/analysis.py`
NAVY = "#14243E"
TEAL = "#0B7285"
CORAL = "#E76F51"
AMBER = "#D97706"
SLATE = "#64748B"
LIGHT_BLUE = "#3B82F6"
LIGHT_GRAY = "#CBD5E1"
PURPLE = "#6D597A"

METHOD_COLORS = {
    "marcatili": CORAL,
    "raycast": AMBER,
    "ridge": LIGHT_BLUE,
    "gnn": TEAL,
}
METHOD_MARKERS = {
    "marcatili": "o",
    "raycast": "s",
    "ridge": "^",
    "gnn": "D",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "font.size": 11.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10.2,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 9.8,
            "figure.titlesize": 13.5,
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


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return pdf_path


def _bootstrap_ci_mean(x: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    vals = x[np.isfinite(x)]
    if len(vals) < 3:
        m = float(np.mean(vals)) if len(vals) else float("nan")
        return m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    lo, hi = np.percentile(np.mean(vals[idx], axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def _bootstrap_ratio_ci(num: np.ndarray, den: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    mask = np.isfinite(num) & np.isfinite(den) & (den > 0)
    a, b = num[mask], den[mask]
    if len(a) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    ratios = np.mean(a[idx], axis=1) / np.maximum(np.mean(b[idx], axis=1), 1e-12)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(lo), float(hi)


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def _wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    if len(diff) < 5 or np.all(np.abs(diff) < 1e-15):
        return float("nan")
    try:
        return float(stats.wilcoxon(a[mask], b[mask], zero_method="wilcox").pvalue)
    except Exception:
        return float("nan")


def _mcnemar_exact_p(a_ok: np.ndarray, b_ok: np.ndarray) -> float:
    """Two-sided exact McNemar test on discordant binary verification outcomes."""
    n01 = int(np.sum((~a_ok) & b_ok))
    n10 = int(np.sum(a_ok & (~b_ok)))
    if n01 + n10 == 0:
        return 1.0
    return float(stats.binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided").pvalue)


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = [(i, p) for i, p in enumerate(pvals) if math.isfinite(p)]
    indexed.sort(key=lambda t: t[1])
    adj = [float("nan")] * m
    running_max = 0.0
    k_valid = len(indexed)
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, p * (k_valid - rank))
        running_max = max(running_max, val)
        adj[orig_i] = running_max
    return adj


def _fmt_p(p: float) -> str:
    if not math.isfinite(p):
        return "n/a"
    if p < 1e-3:
        return f"{p:.1e}"
    return f"{p:.4f}"


def compute_fem_summaries(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return `(by_method_df, pairwise_df, friedman_df)` from raw 4-way FEM benchmark rows."""
    ok = df[df["status"] == "ok"].copy()
    n = len(ok)
    if n == 0:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    marc_err = pd.to_numeric(ok["marcatili_neff_err"], errors="coerce").to_numpy()
    marc_mae = float(np.nanmean(marc_err)) if np.isfinite(marc_err).any() else float("nan")
    marc_k2_eig = ok["marcatili_k2_eig_s"].to_numpy(dtype=float)
    has_prod = "prod_adaptive_solve_s" in ok.columns and ok["prod_adaptive_solve_s"].notna().any()

    method_rows = []
    for m in METHOD_ORDER:
        err = pd.to_numeric(ok[f"{m}_neff_err"], errors="coerce").to_numpy()
        serr = pd.to_numeric(ok[f"{m}_neff_signed_err"], errors="coerce").to_numpy()
        fin_e = np.isfinite(err)
        mae = float(np.mean(err[fin_e])) if fin_e.any() else float("nan")
        mae_lo, mae_hi = _bootstrap_ci_mean(err[fin_e])

        pred_ms = 1000.0 * ok[f"{m}_pred_s"].to_numpy(dtype=float)
        fac_s = ok[f"{m}_factor_s"].to_numpy(dtype=float)
        nc = ok[f"{m}_k2_ncalls"].to_numpy(dtype=float)
        eig = ok[f"{m}_k2_eig_s"].to_numpy(dtype=float)
        sol = ok[f"{m}_k2_solve_s"].to_numpy(dtype=float)
        ad_nc = ok[f"{m}_adaptive_ncalls"].to_numpy(dtype=float)
        ad_eig = ok[f"{m}_adaptive_eig_s"].to_numpy(dtype=float)
        ad_sol = ok[f"{m}_adaptive_solve_s"].to_numpy(dtype=float)
        ad_tot = ok[f"{m}_adaptive_total_s"].to_numpy(dtype=float)

        k2_ver = ok[f"{m}_k2_verified"].astype(bool).to_numpy()
        fb3_ran = ok[f"{m}_fb3_ran"].astype(bool).to_numpy()
        fb10_ran = ok[f"{m}_fb10_ran"].astype(bool).to_numpy()
        ad_ver = ok[f"{m}_adaptive_verified"].astype(bool).to_numpy()
        n_k2_ver = int(np.sum(k2_ver))
        n_ad_ver = int(np.sum(ad_ver))
        k2_lo, k2_hi = _wilson_ci(n_k2_ver, n)

        neff_ag = pd.to_numeric(ok[f"{m}_neff_agree_vs_ref"], errors="coerce").dropna().to_numpy()
        cl_ag = pd.to_numeric(ok[f"{m}_cl_rel_agree_vs_ref"], errors="coerce").dropna().to_numpy()

        sp_eig_ci = _bootstrap_ratio_ci(marc_k2_eig, eig) if m != "marcatili" else (1.0, 1.0)
        row = dict(
            method=m,
            method_label=METHOD_LABELS[m],
            n_geometries=n,
            n_with_ref=int(np.sum(fin_e)),
            mean_ndof=float(ok["ndof"].mean()),
            pred_overhead_ms_mean=float(np.mean(pred_ms)),
            pred_overhead_ms_median=float(np.median(pred_ms)),
            factor_s_mean=float(np.mean(fac_s)),
            shift_mae=mae,
            shift_mae_ci95_lo=mae_lo,
            shift_mae_ci95_hi=mae_hi,
            shift_median_ae=float(np.median(err[fin_e])) if fin_e.any() else float("nan"),
            shift_p95_ae=float(np.percentile(err[fin_e], 95)) if fin_e.any() else float("nan"),
            shift_bias_mean=float(np.mean(serr[fin_e])) if fin_e.any() else float("nan"),
            shift_bias_median=float(np.median(serr[fin_e])) if fin_e.any() else float("nan"),
            shift_gain_vs_marcatili=marc_mae / max(mae, 1e-12) if (math.isfinite(marc_mae) and math.isfinite(mae)) else float("nan"),
            k2_verified_count=n_k2_ver,
            k2_verified_pct=100.0 * n_k2_ver / n,
            k2_verified_ci95_lo=k2_lo,
            k2_verified_ci95_hi=k2_hi,
            fb3_count=int(np.sum(fb3_ran)),
            fb10_count=int(np.sum(fb10_ran)),
            adaptive_verified_count=n_ad_ver,
            adaptive_verified_pct=100.0 * n_ad_ver / n,
            k2_ncalls_mean=float(np.mean(nc)),
            k2_ncalls_median=float(np.median(nc)),
            k2_ncalls_iqr=float(np.percentile(nc, 75) - np.percentile(nc, 25)),
            k2_ncalls_p95=float(np.percentile(nc, 95)),
            k2_ncalls_max=float(np.max(nc)),
            k2_eig_s_mean=float(np.mean(eig)),
            k2_eig_s_median=float(np.median(eig)),
            k2_eig_s_iqr=float(np.percentile(eig, 75) - np.percentile(eig, 25)),
            k2_eig_s_p95=float(np.percentile(eig, 95)),
            k2_eig_speedup_vs_marcatili=float(np.mean(marc_k2_eig) / max(np.mean(eig), 1e-9)),
            k2_eig_speedup_vs_marc_ci95_lo=sp_eig_ci[0],
            k2_eig_speedup_vs_marc_ci95_hi=sp_eig_ci[1],
            k2_solve_s_mean=float(np.mean(sol)),
            adaptive_ncalls_mean=float(np.mean(ad_nc)),
            adaptive_eig_s_mean=float(np.mean(ad_eig)),
            adaptive_solve_s_mean=float(np.mean(ad_sol)),
            adaptive_total_s_mean=float(np.mean(ad_tot)),
            adaptive_total_s_median=float(np.median(ad_tot)),
            neff_agree_max=float(np.max(neff_ag)) if len(neff_ag) else float("nan"),
            cl_rel_agree_median=float(np.median(cl_ag)) if len(cl_ag) else float("nan"),
        )
        if has_prod:
            p_ad_tot = ok["prod_adaptive_total_s"].to_numpy(dtype=float)
            p_k3_eig = ok["prod_k3_eig_s"].to_numpy(dtype=float)
            sp_prod = _bootstrap_ratio_ci(p_ad_tot, ad_tot)
            row.update(
                prod_k3_eig_s_mean=float(np.mean(p_k3_eig)),
                prod_k3_verified_pct=100.0 * float(ok["prod_k3_verified"].astype(bool).mean()),
                prod_adaptive_total_s_mean=float(np.mean(p_ad_tot)),
                speedup_vs_prod_k3_eig=float(np.mean(p_k3_eig) / max(np.mean(eig), 1e-9)),
                speedup_vs_prod_adaptive_total=float(np.mean(p_ad_tot) / max(np.mean(ad_tot), 1e-9)),
                speedup_vs_prod_tot_ci95_lo=sp_prod[0],
                speedup_vs_prod_tot_ci95_hi=sp_prod[1],
                reduction_vs_prod_adaptive_total_pct=100.0 * (1.0 - np.mean(ad_tot) / max(np.mean(p_ad_tot), 1e-9)),
            )
        method_rows.append(row)

    # All 6 unordered pairs (ordered baseline vs challenger so ratio > 1 means challenger is better)
    pairs = [
        ("marcatili", "gnn"),
        ("raycast", "gnn"),
        ("ridge", "gnn"),
        ("marcatili", "ridge"),
        ("raycast", "ridge"),
        ("marcatili", "raycast"),
    ]
    metric_specs = [
        ("shift_abs_err", "neff_err"),
        ("k2_ncalls", "k2_ncalls"),
        ("k2_eig_s", "k2_eig_s"),
        ("k2_solve_s", "k2_solve_s"),
        ("adaptive_solve_s", "adaptive_solve_s"),
        ("adaptive_total_s", "adaptive_total_s"),
    ]

    pw_rows = []
    for metric_name, col_suffix in metric_specs:
        raw_pvals = []
        block = []
        for base, chal in pairs:
            a = pd.to_numeric(ok[f"{base}_{col_suffix}"], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(ok[f"{chal}_{col_suffix}"], errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(a) & np.isfinite(b)
            a, b = a[mask], b[mask]
            diff = a - b  # positive = challenger is smaller (better)
            d_lo, d_hi = _bootstrap_ci_mean(diff)
            r_lo, r_hi = _bootstrap_ratio_ci(a, b)
            p_raw = _wilcoxon_p(a, b)
            raw_pvals.append(p_raw)

            wins = int(np.sum(b < a - 1e-15))
            ties = int(np.sum(np.abs(a - b) <= 1e-15))
            losses = int(np.sum(b > a + 1e-15))
            n_nz = wins + losses
            rank_biserial = float((wins - losses) / n_nz) if n_nz > 0 else 0.0

            block.append(
                dict(
                    metric=metric_name,
                    baseline=base,
                    challenger=chal,
                    n_pairs=int(len(a)),
                    baseline_mean=float(np.mean(a)) if len(a) else float("nan"),
                    challenger_mean=float(np.mean(b)) if len(b) else float("nan"),
                    mean_diff_base_minus_chal=float(np.mean(diff)) if len(diff) else float("nan"),
                    mean_diff_ci95_lo=d_lo,
                    mean_diff_ci95_hi=d_hi,
                    median_diff_base_minus_chal=float(np.median(diff)) if len(diff) else float("nan"),
                    ratio_base_over_chal=float(np.mean(a) / max(np.mean(b), 1e-12)) if len(a) else float("nan"),
                    ratio_ci95_lo=r_lo,
                    ratio_ci95_hi=r_hi,
                    reduction_pct=100.0 * (1.0 - np.mean(b) / max(np.mean(a), 1e-12)) if len(a) else float("nan"),
                    chal_wins=wins,
                    ties=ties,
                    chal_losses=losses,
                    chal_win_pct=100.0 * wins / max(len(a), 1),
                    sign_effect_r=rank_biserial,
                    wilcoxon_p_raw=p_raw,
                )
            )
        p_adj = _holm_adjust(raw_pvals)
        for rec, pa in zip(block, p_adj):
            rec["wilcoxon_p_holm"] = pa
            pw_rows.append(rec)

    # Verification rate pairwise McNemar tests
    ver_pvals = []
    ver_block = []
    for base, chal in pairs:
        va = ok[f"{base}_k2_verified"].astype(bool).to_numpy()
        vb = ok[f"{chal}_k2_verified"].astype(bool).to_numpy()
        p_mc = _mcnemar_exact_p(va, vb)
        ver_pvals.append(p_mc)
        rescued = int(np.sum((~va) & vb))
        lost = int(np.sum(va & (~vb)))
        both_same = int(len(va) - rescued - lost)
        ver_block.append(
            dict(
                metric="k2_verified",
                baseline=base,
                challenger=chal,
                n_pairs=int(len(va)),
                baseline_mean=100.0 * float(np.mean(va)),
                challenger_mean=100.0 * float(np.mean(vb)),
                mean_diff_base_minus_chal=100.0 * float(np.mean(va) - np.mean(vb)),
                mean_diff_ci95_lo=float("nan"),
                mean_diff_ci95_hi=float("nan"),
                median_diff_base_minus_chal=float("nan"),
                ratio_base_over_chal=float("nan"),
                ratio_ci95_lo=float("nan"),
                ratio_ci95_hi=float("nan"),
                reduction_pct=float("nan"),
                chal_wins=rescued,
                ties=both_same,
                chal_losses=lost,
                chal_win_pct=100.0 * rescued / max(len(va), 1),
                sign_effect_r=float((rescued - lost) / max(rescued + lost, 1)),
                wilcoxon_p_raw=p_mc,
            )
        )
    for rec, pa in zip(ver_block, _holm_adjust(ver_pvals)):
        rec["wilcoxon_p_holm"] = pa
        pw_rows.append(rec)

    # Omnibus Friedman tests across all 4 warm starters
    fr_rows = []
    for metric_name, col_suffix in metric_specs:
        cols = [pd.to_numeric(ok[f"{m}_{col_suffix}"], errors="coerce").to_numpy(dtype=float) for m in METHOD_ORDER]
        mat = np.column_stack(cols)
        mat = mat[np.all(np.isfinite(mat), axis=1)]
        if len(mat) >= 5:
            stat, pval = stats.friedmanchisquare(*[mat[:, j] for j in range(mat.shape[1])])
            ranks = np.apply_along_axis(stats.rankdata, 1, mat)
            mean_ranks = {f"mean_rank_{m}": float(ranks[:, j].mean()) for j, m in enumerate(METHOD_ORDER)}
            fr_rows.append(
                dict(
                    metric=metric_name,
                    n_blocks=int(len(mat)),
                    friedman_stat=float(stat),
                    friedman_p=float(pval),
                    **mean_ranks,
                )
            )

    return pd.DataFrame(method_rows), pd.DataFrame(pw_rows), pd.DataFrame(fr_rows)


def _as_design_list(design_name: str | list[str] | tuple[str, ...]) -> list[str]:
    if isinstance(design_name, str):
        return [design_name] if design_name else []
    return [str(d) for d in design_name if d]


def _format_designs_short(design_name: str | list[str] | tuple[str, ...]) -> str:
    items = _as_design_list(design_name)
    return " + ".join(d[:9].replace("_", " ") for d in items)


def compute_per_design_fem_summaries(
    df: pd.DataFrame,
    left_out_designs: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute closed-loop FEM summary, pairwise, and Friedman tables separately per unseen design."""
    if df is None or len(df) == 0 or "design_name" not in df.columns:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    dnames = (
        [str(d) for d in left_out_designs]
        if left_out_designs
        else sorted(df["design_name"].dropna().unique().tolist())
    )
    m_frames, p_frames, f_frames = [], [], []
    for dn in dnames:
        sub = df[df["design_name"] == dn]
        if len(sub) == 0:
            continue
        ms, pw, fr = compute_fem_summaries(sub)
        if len(ms) > 0:
            ms.insert(0, "design_name", dn)
            m_frames.append(ms)
        if len(pw) > 0:
            pw.insert(0, "design_name", dn)
            p_frames.append(pw)
        if len(fr) > 0:
            fr.insert(0, "design_name", dn)
            f_frames.append(fr)
    return (
        pd.concat(m_frames, ignore_index=True) if m_frames else pd.DataFrame(),
        pd.concat(p_frames, ignore_index=True) if p_frames else pd.DataFrame(),
        pd.concat(f_frames, ignore_index=True) if f_frames else pd.DataFrame(),
    )


def generate_all_plots(
    design_name: str | list[str],
    offline_seen: pd.DataFrame,
    offline_unseen: pd.DataFrame,
    offline_summary: pd.DataFrame,
    cv_lp01: pd.DataFrame,
    cv_lp11: pd.DataFrame | None,
    coef_df: pd.DataFrame,
    fem_df: pd.DataFrame,
    fem_summary: pd.DataFrame,
    fem_pairwise: pd.DataFrame,
    plots_dir: Path,
    per_design_summary: pd.DataFrame | None = None,
) -> list[Path]:
    """Generate 6 pooled vector PDF + SVG + PNG figures (plus Fig 7 per-design breakdown when >1 unseen design)."""
    _configure_matplotlib()
    plots_dir = Path(plots_dir)
    saved: list[Path] = []
    held_list = _as_design_list(design_name)
    short_design = _format_designs_short(held_list)
    rng = np.random.default_rng(17)

    # ------------------------------------------------------------------
    # Fig 1: Offline Re(n_eff) Accuracy (Seen Test vs Zero-Shot Unseen)
    # ------------------------------------------------------------------
    panels = [
        ("seen_test", "lp01", "all", offline_seen, "true_lp01_neff_re", "pred_{m}_lp01", "Seen Designs Test: LP_01"),
        ("unseen_all", "lp01", "all", offline_unseen, "true_lp01_neff_re", "pred_{m}_lp01", f"Unseen {short_design} (All): LP_01"),
        ("seen_test", "lp11", "all", offline_seen, "true_lp11_neff_re", "pred_{m}_lp11", "Seen Designs Test: LP_11"),
        ("unseen_all", "lp11", "all", offline_unseen, "true_lp11_neff_re", "pred_{m}_lp11", f"Unseen {short_design} (All): LP_11"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6))
    for ax, (sp_key, mode, subset, df_sp, tcol, ptmpl, title) in zip(axes.ravel(), panels):
        sub_m = offline_summary[
            (offline_summary["split"] == sp_key)
            & (offline_summary["mode"] == mode)
            & (offline_summary["subset"] == subset)
        ]
        sub_df = df_sp[df_sp[tcol].notna()] if (df_sp is not None and tcol in df_sp.columns) else pd.DataFrame()
        if len(sub_m) == 0 or len(sub_df) == 0:
            ax.text(0.5, 0.5, "No labeled samples in this split", ha="center", va="center", transform=ax.transAxes, color=SLATE)
            ax.set_title(title)
            ax.set_axis_off()
            continue

        data_ae = []
        colors = []
        xlabels = []
        y_t = sub_df[tcol].to_numpy(dtype=float)
        for m in METHOD_ORDER:
            pcol = "pred_gnn_lp11_target" if (mode == "lp11" and m == "gnn") else ptmpl.format(m=m)
            ae = np.maximum(np.abs(sub_df[pcol].to_numpy(dtype=float) - y_t), 1e-10)
            data_ae.append(ae)
            colors.append(METHOD_COLORS[m])
            xlabels.append(METHOD_SHORT_LABELS[m])

        bp = ax.boxplot(
            data_ae,
            positions=np.arange(len(METHOD_ORDER)),
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="white", linewidth=1.8),
        )
        y_tops = []
        for i_m, (patch, vals, col, m) in enumerate(zip(bp["boxes"], data_ae, colors, METHOD_ORDER)):
            patch.set_facecolor(col)
            patch.set_alpha(0.84)
            # Subsample jitter points for huge sets to keep vector PDF crisp
            if len(vals) > 250:
                pick = rng.choice(len(vals), size=250, replace=False)
                v_plot = vals[pick]
            else:
                v_plot = vals
            jx = i_m + rng.uniform(-0.14, 0.14, size=len(v_plot))
            ax.scatter(jx, v_plot, s=9, color=col, alpha=0.25, edgecolors="none", zorder=2)
            srow = sub_m[sub_m["method"] == m].iloc[0]
            mae_v = float(srow["mae"])
            gain_v = float(srow["gain_vs_marcatili"])
            ax.scatter([i_m], [mae_v], s=50, color="white", edgecolor=NAVY, linewidth=1.3, zorder=5)
            lbl = f"{mae_v*1e6:.1f} ppm\n({gain_v:.1f}x)" if m != "marcatili" else f"{mae_v*1e6:.1f} ppm\n(ref)"
            q75_v, q25_v = np.percentile(vals, [75, 25])
            whisk_hi = float(np.max(vals[vals <= q75_v + 1.5 * (q75_v - q25_v)])) if len(vals) else mae_v
            y_top = max(whisk_hi, float(np.percentile(vals, 96)), mae_v) * 1.38
            y_tops.append(y_top)
            ax.text(
                i_m,
                y_top,
                lbl,
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color=col,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85),
            )

        all_v = np.concatenate(data_ae)
        ax.set_yscale("log")
        ax.set_ylim(max(1e-8, float(np.percentile(all_v, 1)) * 0.45), max(float(np.percentile(all_v, 98)) * 5.2, max(y_tops) * 3.2))
        ax.set_xticks(np.arange(len(METHOD_ORDER)))
        ax.set_xticklabels(xlabels)
        ax.set_ylabel(r"$|n_{\mathrm{eff,pred}} - n_{\mathrm{eff,true}}|$ (log)")
        n_disp = len(sub_df)
        extra_note = ""
        if mode == "lp11" and "lp11_mode_count" in sub_df.columns:
            nq = int((sub_df["lp11_mode_count"] == 4).sum())
            nm = int((sub_df["lp11_mode_count"] == 1).sum())
            extra_note = f", q={nq}/m3={nm}"
        ax.set_title(f"{title} (N = {n_disp}{extra_note})")

    fig.suptitle("Offline Real Effective Index Shift Error (White Circle = Mean MAE)", y=1.01)
    fig.tight_layout()
    saved.append(_save_fig(fig, plots_dir, "01_offline_neff_accuracy_comparison"))

    # ------------------------------------------------------------------
    # Fig 2: Ridge Regularization Selection & Standardized Coefficients
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.05, 1.15]})
    ax_cv, ax_cf = axes
    ax_cv.plot(cv_lp01["alpha"], cv_lp01["val_rmse"] * 1e6, color=TEAL, lw=2.2, label="LP_01 Val RMSE")
    ax_cv.plot(cv_lp01["alpha"], cv_lp01["train_rmse"] * 1e6, color=TEAL, lw=1.4, ls="--", alpha=0.75, label="LP_01 Train RMSE")
    ax_cv.plot(cv_lp01["alpha"], cv_lp01["val_mae"] * 1e6, color=NAVY, lw=1.6, ls=":", label="LP_01 Val MAE")
    sel01 = cv_lp01[cv_lp01["selected"]].iloc[0]
    ax_cv.axvline(sel01["alpha"], color=CORAL, ls="-.", lw=1.6, label=f"Selected LP_01 alpha = {sel01['alpha']:.2g}")
    if cv_lp11 is not None and len(cv_lp11) > 0:
        ax_cv.plot(cv_lp11["alpha"], cv_lp11["val_rmse"] * 1e6, color=AMBER, lw=1.9, label="LP_11 Val RMSE")
        sel11 = cv_lp11[cv_lp11["selected"]].iloc[0]
        ax_cv.axvline(sel11["alpha"], color=AMBER, ls=":", lw=1.4, label=f"Selected LP_11 alpha = {sel11['alpha']:.2g}")
    ax_cv.set_xscale("log")
    ax_cv.set_yscale("log")
    ax_cv.set_xlabel(r"Ridge Regularization Strength $\alpha$")
    ax_cv.set_ylabel(r"Residual Error vs. Ray-Cast ($\times 10^{-6}$ / ppm)")
    ax_cv.set_title("(a) Validation Curve on Exact GNN Split")
    ax_cv.legend(loc="best", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)

    c01 = coef_df[(coef_df["mode"] == "lp01") & (~coef_df["is_constant"])].copy()
    c01 = c01.sort_values("abs_coef_ppm_per_sd", ascending=True)
    y_pos = np.arange(len(c01))
    bar_cols = [TEAL if v >= 0 else CORAL for v in c01["coef_ppm_per_sd"]]
    ax_cf.barh(y_pos, c01["coef_ppm_per_sd"], color=bar_cols, alpha=0.86, edgecolor="white")
    ax_cf.axvline(0.0, color=NAVY, lw=1.0)
    ax_cf.set_yticks(y_pos)
    ax_cf.set_yticklabels(c01["feature"], fontsize=9.0)
    ax_cf.set_xlabel(r"Standardized Coefficient (ppm per 1 SD)")
    ax_cf.set_title(f"(b) LP_01 Ridge Coefficients (alpha = {sel01['alpha']:.2g})")

    fig.suptitle("Ridge Residual Correction Model (Fit on Train Seen, Tuned on Val Seen)", y=1.02)
    fig.tight_layout()
    saved.append(_save_fig(fig, plots_dir, "02_ridge_regularization_and_coefficients"))

    # ------------------------------------------------------------------
    # Closed-loop FEM figures (160 newly sampled unseen-design geometries)
    # ------------------------------------------------------------------
    ok = fem_df[fem_df["status"] == "ok"].copy() if fem_df is not None else pd.DataFrame()
    if len(ok) == 0:
        return saved
    n_ok = len(ok)
    has_prod = "prod_k3_eig_s" in ok.columns and ok["prod_k3_eig_s"].notna().any()

    # ------------------------------------------------------------------
    # Fig 3: Shift Error, ARPACK Matvecs & Eigensolve Time (k=2, ncv=8)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.9))
    specs3 = [
        ("neff_err", r"Initial Shift Error $|n_{\mathrm{eff,true}} - n_{\mathrm{guess}}|$", "(a) Initial Shift Error (labels in ppm)", True, "ppm"),
        ("k2_ncalls", "ARPACK Iterations (matvecs)", "(b) ARPACK Matvecs (k=2, ncv=8)", False, "nc"),
        ("k2_eig_s", "ARPACK Eigensolve Time (s)", "(c) Eigensolve Time (k=2, ncv=8)", False, "sec"),
    ]
    for ax, (suffix, ylabel, title, is_log, unit_kind) in zip(axes, specs3):
        vals_list = []
        for m in METHOD_ORDER:
            arr = pd.to_numeric(ok[f"{m}_{suffix}"], errors="coerce").dropna().to_numpy(dtype=float)
            if is_log:
                arr = np.maximum(arr, 1e-10)
            vals_list.append(arr)
        bp = ax.boxplot(
            vals_list,
            positions=np.arange(len(METHOD_ORDER)),
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="white", linewidth=1.8),
        )
        for i_m, (patch, vals, m) in enumerate(zip(bp["boxes"], vals_list, METHOD_ORDER)):
            col = METHOD_COLORS[m]
            patch.set_facecolor(col)
            patch.set_alpha(0.84)
            jx = i_m + rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(jx, vals, s=11, color=col, alpha=0.30, edgecolors="none", zorder=2)
            mv = float(np.mean(vals))
            medv = float(np.median(vals))
            ax.scatter([i_m], [mv], s=48, color="white", edgecolor=NAVY, linewidth=1.3, zorder=5)
            if unit_kind == "ppm":
                lbl = f"mean {mv*1e6:.1f}\nmed {medv*1e6:.1f}"
                y_lbl = max(float(np.percentile(vals, 96)), mv) * 1.45
            elif unit_kind == "nc":
                lbl = f"mean {mv:.1f}\nmed {medv:.0f}"
                y_lbl = max(float(np.percentile(vals, 96)), mv) + max(2.0, 0.05 * float(np.max(np.concatenate(vals_list))))
            else:
                lbl = f"mean {mv:.1f}s\nmed {medv:.1f}s"
                y_lbl = max(float(np.percentile(vals, 96)), mv) + max(1.0, 0.05 * float(np.max(np.concatenate(vals_list))))
            ax.text(
                i_m,
                y_lbl,
                lbl,
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color=col,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.84),
            )
        all_v = np.concatenate(vals_list)
        if is_log:
            ax.set_yscale("log")
            ax.set_ylim(max(1e-8, float(np.percentile(all_v, 1)) * 0.45), float(np.percentile(all_v, 98)) * 5.0)
        else:
            ax.set_ylim(0, max(5.0, float(np.percentile(all_v, 99)) * 1.32))
        ax.set_xticks(np.arange(len(METHOD_ORDER)))
        ax.set_xticklabels([METHOD_SHORT_LABELS[m] for m in METHOD_ORDER])
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    fig.suptitle(f"Closed-Loop FEM Warm-Starter Comparison on Unseen {short_design} (N = {n_ok})", y=1.02)
    fig.tight_layout()
    saved.append(_save_fig(fig, plots_dir, "03_fem_shift_error_and_arpack_iterations"))

    # ------------------------------------------------------------------
    # Fig 4: End-to-End Runtime Breakdown & Paired Differences vs. GNN
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax_stk, ax_pw = axes

    mesh_m = float(ok["mesh_s"].mean())
    asm_m = float(ok["assembly_s"].mean())
    bar_labels = [f"{METHOD_SHORT_LABELS[m]}\nAdapt." for m in METHOD_ORDER]
    c_mesh, c_asm, c_fac, c_eig, c_post, c_fb = [], [], [], [], [], []
    for m in METHOD_ORDER:
        c_mesh.append(mesh_m)
        c_asm.append(asm_m + float(ok[f"{m}_pred_s"].mean()))
        c_fac.append(float(ok[f"{m}_factor_s"].mean()))
        c_eig.append(float(ok[f"{m}_k2_eig_s"].mean()))
        c_post.append(float((ok[f"{m}_k2_refine_s"] + ok[f"{m}_k2_post_s"]).mean()))
        c_fb.append(float(ok[f"{m}_fb_extra_s"].mean()))
    if has_prod:
        bar_labels.insert(0, "Marcatili\nProd. k=3")
        c_mesh.insert(0, mesh_m)
        c_asm.insert(0, asm_m + float(ok["marcatili_pred_s"].mean()))
        c_fac.insert(0, float(ok["marcatili_factor_s"].mean()))
        c_eig.insert(0, float(ok["prod_k3_eig_s"].mean()))
        c_post.insert(0, float((ok["prod_k3_refine_s"] + ok["prod_k3_post_s"]).mean()))
        c_fb.insert(0, float(ok["prod_fb10_extra_s"].mean()))

    comps = [
        ("Mesh (Gmsh/Netgen)", c_mesh, LIGHT_GRAY),
        ("Assembly + Predictor", c_asm, "#94A3B8"),
        ("Sparse Cholesky Factor", c_fac, NAVY),
        ("ARPACK Eigensolve", c_eig, TEAL),
        ("Postprocess & LP ID", c_post, LIGHT_BLUE),
        ("Fallback Escalation", c_fb, CORAL),
    ]
    xp = np.arange(len(bar_labels))
    bottom = np.zeros(len(bar_labels))
    for cname, vals, col in comps:
        arr = np.asarray(vals, dtype=float)
        ax_stk.bar(xp, arr, bottom=bottom, width=0.56, label=cname, color=col, edgecolor="white", lw=0.6)
        bottom += arr
    for i_b, tv in enumerate(bottom):
        ax_stk.text(i_b, tv + 0.8, f"{tv:.1f}s", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=NAVY)
    ax_stk.set_xticks(xp)
    ax_stk.set_xticklabels(bar_labels, fontsize=9.2)
    ax_stk.set_ylabel("Mean Wall-Clock Time per Geometry (s)")
    ax_stk.set_title("(a) Mean End-to-End Adaptive Pipeline Breakdown")
    ax_stk.set_ylim(0, float(np.max(bottom)) * 1.24)
    ax_stk.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=8.0)

    # Panel (b): Paired eigensolve speedup of GNN over each baseline (with 95% CI, win%, Holm p)
    baselines = ["marcatili", "raycast", "ridge"]
    pw_eig = fem_pairwise[(fem_pairwise["metric"] == "k2_eig_s") & (fem_pairwise["challenger"] == "gnn")]
    pw_nc = fem_pairwise[(fem_pairwise["metric"] == "k2_ncalls") & (fem_pairwise["challenger"] == "gnn")]
    pw_ad = fem_pairwise[(fem_pairwise["metric"] == "adaptive_solve_s") & (fem_pairwise["challenger"] == "gnn")]

    yp = np.arange(len(baselines))
    for i_b, base in enumerate(baselines):
        r_e = pw_eig[pw_eig["baseline"] == base].iloc[0]
        r_n = pw_nc[pw_nc["baseline"] == base].iloc[0]
        r_a = pw_ad[pw_ad["baseline"] == base].iloc[0]
        col = METHOD_COLORS[base]
        e_val = float(r_e["ratio_base_over_chal"])
        e_lo = float(r_e["ratio_ci95_lo"]) if math.isfinite(r_e["ratio_ci95_lo"]) else e_val
        e_hi = float(r_e["ratio_ci95_hi"]) if math.isfinite(r_e["ratio_ci95_hi"]) else e_val
        a_val = float(r_a["ratio_base_over_chal"])
        a_lo = float(r_a["ratio_ci95_lo"]) if math.isfinite(r_a["ratio_ci95_lo"]) else a_val
        a_hi = float(r_a["ratio_ci95_hi"]) if math.isfinite(r_a["ratio_ci95_hi"]) else a_val
        ax_pw.errorbar(
            e_val,
            i_b + 0.14,
            xerr=[[max(0.0, e_val - e_lo)], [max(0.0, e_hi - e_val)]],
            fmt="o",
            color=col,
            ecolor=col,
            capsize=4,
            ms=8,
            lw=2.0,
            label="k=2 Eigensolve" if i_b == 0 else None,
        )
        ax_pw.errorbar(
            a_val,
            i_b - 0.14,
            xerr=[[max(0.0, a_val - a_lo)], [max(0.0, a_hi - a_val)]],
            fmt="s",
            color=NAVY,
            ecolor=NAVY,
            capsize=4,
            ms=7,
            lw=1.8,
            label="Adaptive Solve" if i_b == 0 else None,
        )
        note = (
            f"eig {e_val:.2f}x (p={_fmt_p(r_e['wilcoxon_p_holm'])})\n"
            f"matvec W/T/L: {int(r_n['chal_wins'])}/{int(r_n['ties'])}/{int(r_n['chal_losses'])}"
        )
        x_txt = max(e_hi, a_hi) + 0.05
        ax_pw.text(x_txt, i_b, note, va="center", ha="left", fontsize=8.5, color=NAVY)

    ax_pw.axvline(1.0, color=SLATE, ls="--", lw=1.4)
    ax_pw.set_yticks(yp)
    ax_pw.set_yticklabels([f"vs. {METHOD_SHORT_LABELS[b]}" for b in baselines], fontsize=10.5)
    ax_pw.set_ylim(-0.55, len(baselines) - 0.45)
    hi_vals = np.concatenate([
        pw_eig["ratio_ci95_hi"].to_numpy(dtype=float),
        pw_eig["ratio_base_over_chal"].to_numpy(dtype=float),
        pw_ad["ratio_ci95_hi"].to_numpy(dtype=float),
        pw_ad["ratio_base_over_chal"].to_numpy(dtype=float),
    ])
    lo_vals = np.concatenate([
        pw_eig["ratio_ci95_lo"].to_numpy(dtype=float),
        pw_eig["ratio_base_over_chal"].to_numpy(dtype=float),
        pw_ad["ratio_ci95_lo"].to_numpy(dtype=float),
        pw_ad["ratio_base_over_chal"].to_numpy(dtype=float),
    ])
    x_hi = max(float(np.nanmax(hi_vals)), 1.15)
    x_lo = min(0.65, float(np.nanmin(lo_vals)) * 0.9)
    ax_pw.set_xlim(x_lo, x_hi + 1.10)
    ax_pw.set_xlabel("Paired Mean Ratio: Baseline / GNN (> 1 = GNN Faster)")
    ax_pw.set_title("(b) GNN Speedup & 95% Bootstrap CI (Holm p)")
    ax_pw.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)

    fig.suptitle(f"Runtime Breakdown and Paired Statistical Comparison (Unseen {short_design}, N = {n_ok})", y=1.02)
    fig.tight_layout()
    saved.append(_save_fig(fig, plots_dir, "04_fem_runtime_breakdown_and_paired_differences"))

    # ------------------------------------------------------------------
    # Fig 5: Shift Error vs. Iterations & ECDF of Iterations / Eig Time
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4))
    ax_sc, ax_ec_nc, ax_ec_t = axes

    for m in METHOD_ORDER:
        ev = pd.to_numeric(ok[f"{m}_neff_err"], errors="coerce").to_numpy(dtype=float)
        nc = ok[f"{m}_k2_ncalls"].to_numpy(dtype=float)
        et = ok[f"{m}_k2_eig_s"].to_numpy(dtype=float)
        mask = np.isfinite(ev) & (ev > 0)
        lbl = f"{METHOD_SHORT_LABELS[m]} (MAE {np.mean(ev[mask])*1e6:.1f} ppm)" if mask.any() else METHOD_SHORT_LABELS[m]
        ax_sc.scatter(
            ev[mask],
            nc[mask],
            s=24,
            color=METHOD_COLORS[m],
            marker=METHOD_MARKERS[m],
            alpha=0.62,
            edgecolor="white",
            lw=0.3,
            label=lbl,
        )
        s_nc = np.sort(nc)
        s_et = np.sort(et)
        y_ec = np.arange(1, len(s_nc) + 1) / len(s_nc)
        ax_ec_nc.step(s_nc, y_ec, where="post", color=METHOD_COLORS[m], lw=2.2, label=METHOD_SHORT_LABELS[m])
        ax_ec_t.step(s_et, y_ec, where="post", color=METHOD_COLORS[m], lw=2.2, label=METHOD_SHORT_LABELS[m])

    ax_sc.set_xscale("log")
    ax_sc.set_xlabel(r"Initial Shift Error $|n_{\mathrm{eff,true}} - n_{\mathrm{guess}}|$")
    ax_sc.set_ylabel("ARPACK Matvecs (k=2, ncv=8)")
    ax_sc.set_title("(a) Shift Error vs. ARPACK Iterations")
    ax_sc.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)

    ax_ec_nc.set_xlabel("ARPACK Matvecs (k=2, ncv=8)")
    ax_ec_nc.set_ylabel("Empirical CDF (Fraction of Geometries)")
    ax_ec_nc.set_title("(b) ECDF of ARPACK Matvecs")
    ax_ec_nc.set_ylim(0, 1.03)
    ax_ec_nc.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.0)

    ax_ec_t.set_xlabel("ARPACK Eigensolve Time (s)")
    ax_ec_t.set_ylabel("Empirical CDF (Fraction of Geometries)")
    ax_ec_t.set_title("(c) ECDF of Eigensolve Time")
    ax_ec_t.set_ylim(0, 1.03)
    ax_ec_t.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.0)

    fig.suptitle(f"Convergence Mechanism and Tail Distributions (Unseen {short_design}, N = {n_ok})", y=1.02)
    fig.tight_layout()
    saved.append(_save_fig(fig, plots_dir, "05_fem_shift_vs_iterations_and_ecdf"))

    # ------------------------------------------------------------------
    # Fig 6: Verification Reliability, Signed Shift Bias & Fidelity
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5))
    ax_rel, ax_bias, ax_fid = axes

    xm = np.arange(len(METHOD_ORDER))
    k2_rates = [float(fem_summary[fem_summary["method"] == m].iloc[0]["k2_verified_pct"]) for m in METHOD_ORDER]
    ad_rates = [float(fem_summary[fem_summary["method"] == m].iloc[0]["adaptive_verified_pct"]) for m in METHOD_ORDER]
    k2_err_lo = [
        max(0.0, k2_rates[i] - float(fem_summary[fem_summary["method"] == m].iloc[0]["k2_verified_ci95_lo"]))
        for i, m in enumerate(METHOD_ORDER)
    ]
    k2_err_hi = [
        max(0.0, float(fem_summary[fem_summary["method"] == m].iloc[0]["k2_verified_ci95_hi"]) - k2_rates[i])
        for i, m in enumerate(METHOD_ORDER)
    ]
    w = 0.36
    b1 = ax_rel.bar(
        xm - w / 2,
        k2_rates,
        w,
        yerr=[k2_err_lo, k2_err_hi],
        capsize=3,
        color=[METHOD_COLORS[m] for m in METHOD_ORDER],
        alpha=0.90,
        edgecolor="white",
        label="First-attempt (k=2, ncv=8)",
    )
    b2 = ax_rel.bar(
        xm + w / 2,
        ad_rates,
        w,
        color=NAVY,
        alpha=0.72,
        edgecolor="white",
        label="Adaptive (with fallback)",
    )
    for i_bar, (bar, r) in enumerate(zip(b1, k2_rates)):
        ax_rel.text(
            bar.get_x() + bar.get_width() / 2,
            min(r + k2_err_hi[i_bar] + 1.8, 108.5),
            f"{r:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    for bar, r in zip(b2, ad_rates):
        ax_rel.text(bar.get_x() + bar.get_width() / 2, min(r + 1.5, 108.5), f"{r:.0f}%", ha="center", va="bottom", fontsize=8.0, color=NAVY)
    ax_rel.set_xticks(xm)
    ax_rel.set_xticklabels([METHOD_SHORT_LABELS[m] for m in METHOD_ORDER])
    ax_rel.set_ylim(0, 118)
    ax_rel.set_ylabel("Verified LP_01 Rate (%)")
    ax_rel.set_title("(a) Verification Reliability (95% Wilson CI)")
    ax_rel.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.2)

    # Panel (b): Signed shift error (n_guess - n_true) in ppm
    bias_data = [
        pd.to_numeric(ok[f"{m}_neff_signed_err"], errors="coerce").dropna().to_numpy(dtype=float) * 1e6
        for m in METHOD_ORDER
    ]
    bpb = ax_bias.boxplot(
        bias_data,
        positions=xm,
        widths=0.46,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="white", linewidth=1.8),
    )
    for i_m, (patch, vals, m) in enumerate(zip(bpb["boxes"], bias_data, METHOD_ORDER)):
        patch.set_facecolor(METHOD_COLORS[m])
        patch.set_alpha(0.84)
        jx = i_m + rng.uniform(-0.14, 0.14, size=len(vals))
        ax_bias.scatter(jx, vals, s=10, color=METHOD_COLORS[m], alpha=0.28, edgecolors="none", zorder=2)
    ax_bias.axhline(0.0, color=NAVY, ls="--", lw=1.3)
    ax_bias.set_xticks(xm)
    ax_bias.set_xticklabels([METHOD_SHORT_LABELS[m] for m in METHOD_ORDER])
    ax_bias.set_ylabel(r"Signed Shift Error $n_{\mathrm{guess}} - n_{\mathrm{true}}$ (ppm)")
    ax_bias.set_title("(b) Signed Shift Bias (< 0 Underestimates)")

    # Panel (c): Solution fidelity vs reference
    fid_data = []
    fid_labels = []
    fid_cols = []
    max_dn_all = 0.0
    for m in METHOD_ORDER:
        cl_d = pd.to_numeric(ok[f"{m}_cl_rel_agree_vs_ref"], errors="coerce").dropna().to_numpy(dtype=float)
        dn_d = pd.to_numeric(ok[f"{m}_neff_agree_vs_ref"], errors="coerce").dropna().to_numpy(dtype=float)
        if len(dn_d):
            max_dn_all = max(max_dn_all, float(np.max(dn_d)))
        if len(cl_d):
            fid_data.append(np.log10(np.maximum(cl_d, 1e-16)))
            fid_labels.append(METHOD_SHORT_LABELS[m])
            fid_cols.append(METHOD_COLORS[m])
    if fid_data:
        bpf = ax_fid.boxplot(
            fid_data,
            positions=np.arange(len(fid_data)),
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="white", linewidth=1.8),
        )
        for i_f, (patch, vals, col) in enumerate(zip(bpf["boxes"], fid_data, fid_cols)):
            patch.set_facecolor(col)
            patch.set_alpha(0.84)
            jx = i_f + rng.uniform(-0.14, 0.14, size=len(vals))
            ax_fid.scatter(jx, vals, s=11, color=col, alpha=0.35, edgecolors="none", zorder=2)
        ax_fid.axhline(-7.0, color=CORAL, ls="--", lw=1.3, label="Residual tol ($10^{-7}$)")
        ax_fid.set_xticks(np.arange(len(fid_labels)))
        ax_fid.set_xticklabels(fid_labels)
        ax_fid.set_ylabel(r"$\log_{10}(|\mathrm{CL} - \mathrm{CL}_{\mathrm{ref}}| / \mathrm{CL}_{\mathrm{ref}})$")
        ax_fid.set_ylim(-16.5, -5.0)
        ax_fid.set_title("(c) Converged LP_01 Solution Fidelity")
        ax_fid.text(
            0.03,
            0.90,
            f"$\\max |\\Delta n_{{\\mathrm{{eff}}}}| = {max_dn_all:.2e}$",
            transform=ax_fid.transAxes,
            fontsize=9.2,
            va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#EEF5FB", edgecolor=NAVY, alpha=0.94),
        )
        ax_fid.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)

    fig.suptitle(f"Reliability, Bias, and Eigenmode Fidelity (Unseen {short_design}, N = {n_ok})", y=1.02)
    fig.tight_layout()
    saved.append(_save_fig(fig, plots_dir, "06_fem_reliability_fallback_and_fidelity"))

    # ------------------------------------------------------------------
    # Fig 7: Per-Design Breakdown Across Multiple Held-Out Unseen Designs
    # ------------------------------------------------------------------
    if per_design_summary is None and len(held_list) > 1:
        per_design_summary, _, _ = compute_per_design_fem_summaries(ok, held_list)
    if (
        len(held_list) > 1
        and per_design_summary is not None
        and len(per_design_summary) > 0
        and per_design_summary["design_name"].nunique() > 1
    ):
        fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
        d_order = [d for d in held_list if d in set(per_design_summary["design_name"])]
        xd = np.arange(len(d_order))
        bar_w = 0.19
        offsets = np.linspace(-1.5 * bar_w, 1.5 * bar_w, len(METHOD_ORDER))
        panel_specs = [
            (axes[0, 0], "shift_mae", 1e6, "Shift MAE (ppm, log)", "(a) Initial Shift MAE by Design", True, "{:.1f}"),
            (axes[0, 1], "k2_ncalls_mean", 1.0, "Mean ARPACK Matvecs", "(b) Mean Matvecs (k=2, ncv=8)", False, "{:.1f}"),
            (axes[1, 0], "k2_eig_s_mean", 1.0, "Mean Eigensolve Time (s)", "(c) Mean Eigensolve Time (k=2, ncv=8)", False, "{:.1f}"),
            (axes[1, 1], "k2_verified_pct", 1.0, "First-Attempt Verified (%)", "(d) k=2 Verification Rate (%)", False, "{:.0f}%"),
        ]
        for ax, col, scale, ylabel, title, use_log, fmt in panel_specs:
            all_vals = []
            for m_i, m in enumerate(METHOD_ORDER):
                ys = []
                for dn in d_order:
                    sub = per_design_summary[
                        (per_design_summary["design_name"] == dn) & (per_design_summary["method"] == m)
                    ]
                    ys.append(float(sub.iloc[0][col]) * scale if len(sub) > 0 else float("nan"))
                all_vals.extend([v for v in ys if math.isfinite(v)])
                bars = ax.bar(
                    xd + offsets[m_i],
                    ys,
                    width=bar_w,
                    color=METHOD_COLORS[m],
                    alpha=0.88,
                    edgecolor="white",
                    label=METHOD_SHORT_LABELS[m],
                )
                for b, v in zip(bars, ys):
                    if not math.isfinite(v):
                        continue
                    y_txt = v * 1.12 if use_log else v + max(all_vals or [1.0]) * 0.02
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        y_txt,
                        fmt.format(v),
                        ha="center",
                        va="bottom",
                        fontsize=8.2,
                        fontweight="bold",
                        color=NAVY,
                    )
            if use_log and all_vals:
                ax.set_yscale("log")
                ax.set_ylim(min(all_vals) * 0.45, max(all_vals) * 2.4)
            elif col == "k2_verified_pct":
                ax.set_ylim(0, 118)
            elif all_vals:
                ax.set_ylim(0, max(all_vals) * 1.25)
            d_labels = []
            for dn in d_order:
                sub0 = per_design_summary[per_design_summary["design_name"] == dn]
                ng = int(sub0.iloc[0]["n_geometries"]) if len(sub0) > 0 else 0
                d_labels.append(f"{dn[:9].replace('_', ' ')}\n(N = {ng})")
            ax.set_xticks(xd)
            ax.set_xticklabels(d_labels, fontweight="bold")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)
        fig.suptitle(f"Per-Design Closed-Loop FEM Warm-Starter Breakdown ({short_design})", y=1.01)
        fig.tight_layout()
        saved.append(_save_fig(fig, plots_dir, "07_fem_per_design_breakdown"))

    return saved


def write_markdown_summary(
    out_path: Path,
    left_out_designs: list[str] | str,
    split_info: dict,
    ridge_01: dict,
    ridge_11: dict | None,
    offline_summary: pd.DataFrame,
    fem_summary: pd.DataFrame,
    fem_pairwise: pd.DataFrame,
    friedman_df: pd.DataFrame,
    per_design_summary: pd.DataFrame | None = None,
    per_design_pairwise: pd.DataFrame | None = None,
    fem_df: pd.DataFrame | None = None,
) -> Path:
    """Write a complete Markdown report covering pooled and per-design warm-starter results."""
    held_list = _as_design_list(left_out_designs)
    proto = "Leave-Two-Designs-Out" if len(held_list) == 2 else (
        "Leave-One-Design-Out" if len(held_list) == 1 else f"Leave-{len(held_list)}-Designs-Out"
    )
    lines: list[str] = [
        "# 4-Way Warm-Starter Comparison",
        "",
        f"Held-out unseen topologies ({proto} in `GNN/main.py`): "
        + ", ".join(f"**`{d}`**" for d in held_list),
        f"Exact `General_GNN` split reused for Ridge (`seed={split_info['split_seed']}`, "
        f"persisted in `GNN/data/general_gnn_split.csv`): "
        f"`train_seen = {split_info['n_train']:,}`, `val_seen = {split_info['n_val']:,}`, "
        f"`test_seen = {split_info['n_test_seen']:,}`, `unseen_all = {split_info['n_unseen_total']:,}` "
        f"(`unseen_test = {split_info['n_unseen_test']:,}`).",
        "",
    ]

    def _append_fem_table(title: str, sm_df: pd.DataFrame) -> None:
        n_g = int(sm_df.iloc[0]["n_geometries"]) if len(sm_df) > 0 else 0
        lines.extend([
            f"## {title} ($N = {n_g}$)",
            "",
            "| Warm Starter | Shift MAE (ppm) | Gain vs. Marc. | Pred (ms) | $k=2$ Ver. (%) | Matvecs (mean / med / max) | $k=2$ Eig (s) | FB 3 / 10 | Adapt. Total (s) | Adapt. Ver. (%) |",
            "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |",
        ])
        for _, r in sm_df.iterrows():
            mv_str = f"{r['k2_ncalls_mean']:.2f} / {r['k2_ncalls_median']:.0f} / {r['k2_ncalls_max']:.0f}"
            fb_str = f"{int(r['fb3_count'])} / {int(r['fb10_count'])}"
            ver_str = f"{r['k2_verified_pct']:.2f}% ({int(r['k2_verified_count'])}/{n_g})"
            lines.append(
                f"| {r['method_label']} | {r['shift_mae']*1e6:.2f} | {r['shift_gain_vs_marcatili']:.1f}x | "
                f"{r['pred_overhead_ms_mean']:.2f} | {ver_str} | {mv_str} | {r['k2_eig_s_mean']:.2f} | "
                f"{fb_str} | {r['adaptive_total_s_mean']:.2f} | {r['adaptive_verified_pct']:.1f}% |"
            )
        if "prod_adaptive_total_s_mean" in sm_df.columns and len(sm_df) > 0:
            r0 = sm_df.iloc[0]
            lines.extend([
                "",
                f"Production Marcatili reference ($k=3, \\text{{ncv}}=20$ + fallback): "
                f"`eig = {r0['prod_k3_eig_s_mean']:.2f} s`, `k3_ver = {r0['prod_k3_verified_pct']:.1f}%`, "
                f"`adaptive_total = {r0['prod_adaptive_total_s_mean']:.2f} s`.",
            ])
        lines.append("")

    if len(fem_summary) > 0:
        _append_fem_table("1. Pooled Closed-Loop FEM Benchmark", fem_summary)
        if fem_df is not None and len(fem_df) > 0:
            ok = fem_df[fem_df["status"] == "ok"]
            if len(ok) > 0:
                lines.append(
                    f"Mean DOFs: `{ok['ndof'].mean():,.0f}`, mean meshing: `{ok['mesh_s'].mean():.2f} s`, "
                    f"shared assembly: `{ok['assembly_s'].mean():.2f} s`, "
                    f"min normalized distance to history: `{ok['min_norm_dist_to_history'].min():.4f}`."
                )
                lines.append("")

    if len(fem_pairwise) > 0:
        lines.extend([
            "## 2. Pooled Paired Statistical Tests (GNN vs. Each Baseline)",
            "",
        ])
        if len(friedman_df) > 0:
            fr_parts = [
                f"{fr['metric']}: $\\chi^2={fr['friedman_stat']:.2f}$ ($p={_fmt_p(fr['friedman_p'])}$)"
                for _, fr in friedman_df.iterrows()
            ]
            lines.append("Omnibus Friedman tests: " + "; ".join(fr_parts) + ".")
            lines.append("")
        lines.extend([
            "| Metric | Baseline | Ratio Base / GNN [95% CI] | Change | W / T / L (GNN) | $p_{\\text{Holm}}$ |",
            "| :--- | :--- | :---: | ---: | :---: | ---: |",
        ])
        for _, r in fem_pairwise[fem_pairwise["challenger"] == "gnn"].iterrows():
            if math.isfinite(r["ratio_base_over_chal"]):
                rstr = f"{r['ratio_base_over_chal']:.3f} [{r['ratio_ci95_lo']:.3f}, {r['ratio_ci95_hi']:.3f}]"
                dstr = f"{-r['reduction_pct']:+.1f}%"
            else:
                rstr = f"{r['baseline_mean']:.1f}% -> {r['challenger_mean']:.1f}%"
                dstr = f"{r['challenger_mean'] - r['baseline_mean']:+.1f}pp"
            wtl = f"{int(r['chal_wins'])} / {int(r['ties'])} / {int(r['chal_losses'])}"
            lines.append(
                f"| `{r['metric']}` | {r['baseline']} | {rstr} | {dstr} | {wtl} | {_fmt_p(r['wilcoxon_p_holm'])} |"
            )
        lines.append("")

    if per_design_summary is not None and len(per_design_summary) > 0 and per_design_summary["design_name"].nunique() > 1:
        lines.append("## 3. Per-Design Closed-Loop FEM Breakdown")
        lines.append("")
        for dn in held_list:
            sub_m = per_design_summary[per_design_summary["design_name"] == dn]
            if len(sub_m) == 0:
                continue
            _append_fem_table(f"Design: `{dn}`", sub_m)
            if per_design_pairwise is not None and len(per_design_pairwise) > 0:
                sub_p = per_design_pairwise[
                    (per_design_pairwise["design_name"] == dn) & (per_design_pairwise["challenger"] == "gnn")
                ]
                sub_p = sub_p[sub_p["metric"].isin(["shift_abs_err", "k2_eig_s", "adaptive_total_s"])]
                if len(sub_p) > 0:
                    lines.extend([
                        "| Metric | Baseline | Ratio Base / GNN [95% CI] | W / T / L | $p_{\\text{Holm}}$ |",
                        "| :--- | :--- | :---: | :---: | ---: |",
                    ])
                    for _, r in sub_p.iterrows():
                        rstr = f"{r['ratio_base_over_chal']:.3f} [{r['ratio_ci95_lo']:.3f}, {r['ratio_ci95_hi']:.3f}]"
                        wtl = f"{int(r['chal_wins'])} / {int(r['ties'])} / {int(r['chal_losses'])}"
                        lines.append(
                            f"| `{r['metric']}` | {r['baseline']} | {rstr} | {wtl} | {_fmt_p(r['wilcoxon_p_holm'])} |"
                        )
                    lines.append("")

    lines.extend([
        "## 4. Offline Real Effective Index Accuracy (ppm)",
        "",
        f"Ridge LP_01: `alpha={ridge_01['alpha']:.4g}`, `n_train={ridge_01['n_train']}`, `n_val={ridge_01['n_val']}`"
        + (
            f"; Ridge LP_11: `alpha={ridge_11['alpha']:.4g}`, `n_train={ridge_11['n_train']}`, `n_val={ridge_11['n_val']}`."
            if ridge_11 is not None
            else "."
        ),
        "",
        "| Split | Mode | Subset | $N$ | Method | MAE (ppm) | Median (ppm) | Bias (ppm) | Gain | $p$ vs. GNN |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for _, r in offline_summary.iterrows():
        lines.append(
            f"| `{r['split']}` | {r['mode']} | {r['subset']} | {int(r['n'])} | {r['method_label']} | "
            f"{r['mae']*1e6:.2f} | {r['median_ae']*1e6:.2f} | {r['bias_mean']*1e6:+.2f} | "
            f"{r['gain_vs_marcatili']:.1f}x | {_fmt_p(r['wilcoxon_p_vs_gnn'])} |"
        )
    lines.append("")

    out_path = Path(out_path)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def print_full_summary(
    design_name: str | list[str],
    split_info: dict,
    ridge_01: dict,
    ridge_11: dict | None,
    offline_summary: pd.DataFrame,
    fem_summary: pd.DataFrame,
    fem_pairwise: pd.DataFrame,
    friedman_df: pd.DataFrame,
    per_design_summary: pd.DataFrame | None = None,
) -> None:
    held_list = _as_design_list(design_name)
    banner_names = ", ".join(held_list)
    print("\n" + "=" * 118)
    print(f"4-WAY WARM-STARTER COMPARISON SUMMARY (UNSEEN DESIGN(S): {banner_names})")
    print("=" * 118)
    print(
        f"  General GNN split (seed={split_info['split_seed']}, persisted={split_info['used_persisted_split']}): "
        f"train_seen={split_info['n_train']}, val_seen={split_info['n_val']}, "
        f"test_seen={split_info['n_test_seen']}, unseen_all={split_info['n_unseen_total']} "
        f"(unseen_test={split_info['n_unseen_test']})"
    )
    print(
        f"  Ridge LP_01: fit on n_train={ridge_01['n_train']}, tuned on n_val={ridge_01['n_val']} -> "
        f"alpha={ridge_01['alpha']:.4g} (val RMSE={ridge_01['best_val_rmse']*1e6:.2f} ppm, "
        f"val MAE={ridge_01['best_val_mae']*1e6:.2f} ppm)"
    )
    if ridge_11 is not None:
        print(
            f"  Ridge LP_11: fit on n_train={ridge_11['n_train']}, tuned on n_val={ridge_11['n_val']} -> "
            f"alpha={ridge_11['alpha']:.4g} (val RMSE={ridge_11['best_val_rmse']*1e6:.2f} ppm, "
            f"val MAE={ridge_11['best_val_mae']*1e6:.2f} ppm)"
        )

    print("\n1. OFFLINE REAL EFFECTIVE INDEX ACCURACY (ppm = 1e-6)")
    print("-" * 118)
    print(
        f"{'Split':<12} | {'Mode':<4} | {'Sub':<5} | {'N':>5} | {'Method':<26} | "
        f"{'MAE [ppm]':>10} | {'Med [ppm]':>10} | {'Bias [ppm]':>11} | {'Gain':>7} | {'p vs GNN':>9}"
    )
    print("-" * 118)
    for _, r in offline_summary.iterrows():
        print(
            f"{r['split']:<12} | {r['mode']:<4} | {r['subset']:<5} | {int(r['n']):>5d} | {r['method_label']:<26} | "
            f"{r['mae']*1e6:>10.2f} | {r['median_ae']*1e6:>10.2f} | {r['bias_mean']*1e6:>+11.2f} | "
            f"{r['gain_vs_marcatili']:>6.1f}x | {_fmt_p(r['wilcoxon_p_vs_gnn']):>9}"
        )

    if len(fem_summary) > 0:
        print("\n2. CLOSED-LOOP NGSOLVE FEM BENCHMARK (NEWLY SAMPLED UNSEEN-DESIGN GEOMETRIES)")
        print("-" * 118)
        print(
            f"{'Method':<26} | {'MAE ppm':>8} | {'Pred ms':>7} | {'k2 Ver%':>7} | "
            f"{'Matvec':>7} | {'k2 Eig s':>8} | {'k2 Spd':>6} | {'FB3/10':>6} | "
            f"{'Ad Sol s':>8} | {'Ad Tot s':>8} | {'Ad Ver%':>7}"
        )
        print("-" * 118)
        for _, r in fem_summary.iterrows():
            print(
                f"{r['method_label']:<26} | {r['shift_mae']*1e6:>8.2f} | {r['pred_overhead_ms_mean']:>7.2f} | "
                f"{r['k2_verified_pct']:>6.1f}% | {r['k2_ncalls_mean']:>7.2f} | {r['k2_eig_s_mean']:>8.2f} | "
                f"{r['k2_eig_speedup_vs_marcatili']:>5.2f}x | {int(r['fb3_count']):>2d}/{int(r['fb10_count']):<3d} | "
                f"{r['adaptive_solve_s_mean']:>8.2f} | {r['adaptive_total_s_mean']:>8.2f} | {r['adaptive_verified_pct']:>6.1f}%"
            )
        if "prod_adaptive_total_s_mean" in fem_summary.columns:
            r0 = fem_summary.iloc[0]
            print(
                f"  Production Marcatili (k=3, ncv=20) ref: eig={r0['prod_k3_eig_s_mean']:.2f}s, "
                f"k3_ver={r0['prod_k3_verified_pct']:.1f}%, adaptive_total={r0['prod_adaptive_total_s_mean']:.2f}s"
            )

        if len(friedman_df) > 0:
            print("\n3. OMNIBUS FRIEDMAN TESTS & PAIRWISE COMPARISONS (GNN vs. EACH BASELINE)")
            print("-" * 118)
            for _, fr in friedman_df.iterrows():
                print(
                    f"  Friedman [{fr['metric']:<16}]: chi2={fr['friedman_stat']:7.2f}, p={_fmt_p(fr['friedman_p'])} | "
                    f"mean ranks M={fr['mean_rank_marcatili']:.2f}, R={fr['mean_rank_raycast']:.2f}, "
                    f"L={fr['mean_rank_ridge']:.2f}, G={fr['mean_rank_gnn']:.2f}"
                )
            print("-" * 118)
            print(
                f"{'Metric':<17} | {'Comparison':<20} | {'Ratio B/C [95% CI]':<24} | "
                f"{'Delta%':>8} | {'W/T/L':<11} | {'p (Holm)':>9}"
            )
            print("-" * 118)
            sub_pw = fem_pairwise[fem_pairwise["challenger"] == "gnn"]
            for _, r in sub_pw.iterrows():
                if math.isfinite(r["ratio_base_over_chal"]):
                    rstr = f"{r['ratio_base_over_chal']:.3f} [{r['ratio_ci95_lo']:.3f}, {r['ratio_ci95_hi']:.3f}]"
                    dstr = f"{-r['reduction_pct']:+7.1f}%"
                else:
                    rstr = f"{r['baseline_mean']:.1f}% -> {r['challenger_mean']:.1f}%"
                    dstr = f"{r['challenger_mean']-r['baseline_mean']:+7.1f}pp"
                wtl = f"{int(r['chal_wins'])}/{int(r['ties'])}/{int(r['chal_losses'])}"
                print(
                    f"{r['metric']:<17} | {r['baseline']:>9} -> gnn     | {rstr:<24} | "
                    f"{dstr:>8} | {wtl:<11} | {_fmt_p(r['wilcoxon_p_holm']):>9}"
                )

        if (
            per_design_summary is not None
            and len(per_design_summary) > 0
            and per_design_summary["design_name"].nunique() > 1
        ):
            print("\n4. PER-DESIGN CLOSED-LOOP FEM SUMMARY")
            print("-" * 118)
            for dn in held_list:
                sub = per_design_summary[per_design_summary["design_name"] == dn]
                if len(sub) == 0:
                    continue
                print(f"  >> {dn} (N = {int(sub.iloc[0]['n_geometries'])})")
                for _, r in sub.iterrows():
                    print(
                        f"     {r['method_label']:<24} | MAE={r['shift_mae']*1e6:6.2f} ppm | "
                        f"k2 Ver={r['k2_verified_pct']:5.1f}% | Matvec={r['k2_ncalls_mean']:5.2f} | "
                        f"Eig={r['k2_eig_s_mean']:5.2f}s ({r['k2_eig_speedup_vs_marcatili']:4.2f}x) | "
                        f"AdTot={r['adaptive_total_s_mean']:5.2f}s"
                    )
    print("=" * 118 + "\n")
