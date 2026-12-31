"""Visualization suite for AR-HCF Graph representations, Leave-One-Design-Out (Unseen Geometry)
evaluation, and comprehensive Linear & Log Scale Train/Val/Test epoch loss trajectories.

Outputs:
  1. 9 composite overview PNG figures directly inside `plots/`:
       - `01_graph_representation_explained.png`
       - `02_all_10_designs_graph_gallery.png`
       - `03_cl_lp01_predictions_and_residuals.png`
       - `04_neff_lp01_lp11_first_iteration_shifts.png`
       - `05_left_out_unseen_design_cl_results.png`
       - `06_left_out_unseen_design_neff_shifts.png`
       - `07_general_gnn_epoch_losses_linear_and_log.png`
       - `08_separate_models_loss_over_epochs_linear.png`
       - `09_separate_models_loss_log_and_test_mae_linear.png`
  2. Every individual subplot/panel contained in each of those 9 figures exported as a
     standalone publication-ready vector figure in BOTH `.svg` and `.pdf` formats,
     organized cleanly by figure and format inside `plots/separate_figures/<figure_name>/{svg,pdf}/`.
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

from graph_builder import build_ar_hcf_graph


NODE_COLORS = {
    "core": "#00b4d8",
    "jacket": "#6c757d",
    "main_tube": "#e63946",
    "nested_tube": "#f4a261",
    "rod": "#2a9d8f",
}

EDGE_STYLES = {
    0: ("#00b4d8", "--", 0.9, 0.55, "Core-to-Element (Radial Clearance)"),
    1: ("#495057", "-", 1.3, 0.70, "Jacket Fused Contact"),
    2: ("#e76f51", "-", 1.6, 0.90, "Parent-Child Nesting Contact"),
    3: ("#8ecae6", ":", 1.0, 0.65, "Inter-Element Gap Coupling"),
}

DESIGN_PALETTE = {
    "Design_01_Pentagonal_Tripod_Nested": "#e63946",
    "Design_02_Hexagonal_Twin_Ear_Nested": "#1d3557",
    "Design_03_Hexagonal_Alternating_Single_Twin": "#2a9d8f",
    "Design_04_Quad_Crown_With_Interstitial_Tubes": "#e76f51",
    "Design_05_Pentagonal_Twin_Ear_With_Jacket_Rods": "#6d597a",
    "Design_06_Octagonal_Alternating_Double_Single": "#0077b6",
    "Design_07_Hexagonal_Nested_With_Internal_Wall_Rods": "#f4a261",
    "Design_08_Birefringent_Orthogonal_Hybrid_Quad": "#386641",
    "Design_09_Heptagonal_Nested_With_Rear_Rods": "#b56576",
    "Design_10_Hexagonal_Trifoliate_With_Interstitial_Rods": "#3a86ff",
    "Design_11_Chiral_Pinwheel_Pentagonal_Turbine": "#8338ec",
    "Design_12_Bimodal_Hexagonal_Archipelago": "#fb5607",
    "Design_13_External_Cantilever_Quad_Fortress": "#06d6a0",
    "Design_14_Triple_Tier_Heptagonal_Cathedral": "#118ab2",
    "Design_15_Nested_Twin_In_Nest_Pentagonal_Fractal": "#ef476f",
    "Design_16_Birefringent_Elliptical_Core_D2h_Superhybrid": "#073b4c",
    "Design_17_Octagonal_Tri_Species_Kagome_Hybrid": "#7209b7",
    "Design_18_Quad_Clover_Multi_Chamber_Ring": "#588157",
    "Design_19_Nonagonal_Alternating_Trident_Rod_Crown": "#bc6c25",
    "Design_20_Hexagonal_External_Rod_Finned_Double_Crown": "#4361ee",
}

UNSEEN_MARKERS = ["*", "D", "P", "X", "^"]
UNSEEN_COLORS = ["#ffb703", "#ff006e", "#8338ec", "#06d6a0", "#fb5607"]


def _as_design_list(left_out: list[str] | tuple[str, ...] | str) -> list[str]:
    if isinstance(left_out, str):
        return [left_out] if left_out else []
    return [str(d) for d in left_out if d]


def _format_holdout_codes(left_out_designs: list[str] | str, sep: str = ", ") -> str:
    items = _as_design_list(left_out_designs)
    return sep.join(d[:9] for d in items)


def _format_holdout_protocol(n_holdout: int) -> str:
    if n_holdout == 2:
        return "Leave-Two-Designs-Out"
    if n_holdout == 1:
        return "Leave-One-Design-Out"
    return f"Leave-{n_holdout}-Designs-Out"


def _save_standalone_vector(fig: plt.Figure, separate_root: Path, figure_folder: str, stem: str):
    """Save a standalone Matplotlib figure to both `<separate_root>/<figure_folder>/svg/<stem>.svg`
    and `<separate_root>/<figure_folder>/pdf/<stem>.pdf`, then close it.
    """
    svg_dir = separate_root / figure_folder / "svg"
    pdf_dir = separate_root / figure_folder / "pdf"
    svg_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_dir / f"{stem}.svg", format="svg", bbox_inches="tight")
    fig.savefig(pdf_dir / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def _draw_design_and_graph(ax, definition: dict, params: dict | None = None):
    """Render physical silica walls, air core, and GNN nodes/edges on `ax`."""
    g = build_ar_hcf_graph(definition, params, wl_um=1.55)
    layout = g["layout"]
    r_in = layout["inner_radius"]
    r_sil = layout["r_silica"]
    rc = layout["core_radius"]
    comps = layout["components"]

    ax.set_aspect("equal")
    lim = r_sil * 1.06
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_facecolor("#f8f9fa")

    jacket_air = mpatches.Circle((0, 0), r_in, facecolor="#ffffff", edgecolor="none", zorder=1.0)
    jacket_wall = mpatches.Annulus(
        (0, 0), r=r_sil, width=max(r_sil - r_in, 1e-6), facecolor="#dee2e6", edgecolor="none", zorder=1.1
    )
    jacket_outer_edge = mpatches.Circle((0, 0), r_sil, facecolor="none", edgecolor="#adb5bd", lw=0.8, zorder=2.0)
    jacket_inner_edge = mpatches.Circle((0, 0), r_in, facecolor="none", edgecolor="#495057", lw=1.1, zorder=2.0)
    ax.add_patch(jacket_air)
    ax.add_patch(jacket_wall)
    ax.add_patch(jacket_outer_edge)
    ax.add_patch(jacket_inner_edge)

    core_circle = mpatches.Circle(
        (0, 0), rc, facecolor="#e0fbfc", alpha=0.35, edgecolor="#0077b6", ls="--", lw=1.0, zorder=2.2
    )
    ax.add_patch(core_circle)

    # Pass 1: draw every silica wall as a true hollow annulus (and solid rods as filled disks)
    # so nested tubes at any depth are never occluded by their parent tube's air cavity.
    for c in comps:
        cx, cy = c["center"]
        ro, rin = c["r_outer"], c["r_inner"]
        if c["kind"] == "tube":
            wall_w = max(ro - rin, 1e-6)
            if rin > 0.0:
                wall_ring = mpatches.Annulus(
                    (cx, cy), r=ro, width=wall_w, facecolor="#bfc7cf", edgecolor="none", zorder=3.0
                )
            else:
                wall_ring = mpatches.Circle(
                    (cx, cy), ro, facecolor="#bfc7cf", edgecolor="none", zorder=3.0
                )
            ax.add_patch(wall_ring)
        else:
            rod_fill = mpatches.Circle((cx, cy), ro, facecolor="#a8dadc", edgecolor="none", zorder=3.2)
            ax.add_patch(rod_fill)

    # Pass 2: draw crisp outer and inner silica boundaries on top of all glass fills.
    for c in comps:
        cx, cy = c["center"]
        ro, rin = c["r_outer"], c["r_inner"]
        if c["kind"] == "tube":
            outer_edge = mpatches.Circle((cx, cy), ro, facecolor="none", edgecolor="#343a40", lw=0.85, zorder=3.6)
            ax.add_patch(outer_edge)
            if rin > 0.0:
                inner_edge = mpatches.Circle((cx, cy), rin, facecolor="none", edgecolor="#495057", lw=0.7, zorder=3.6)
                ax.add_patch(inner_edge)
        else:
            rod_edge = mpatches.Circle((cx, cy), ro, facecolor="none", edgecolor="#1d3557", lw=0.9, zorder=3.8)
            ax.add_patch(rod_edge)

    nf = g["node_features"]
    ei = g["edge_index"]
    ea = g["edge_attr"]

    coords = np.zeros((nf.shape[0], 2), dtype=float)
    coords[0] = [0.0, 0.0]
    coords[1] = [0.0, r_in]
    for i, c in enumerate(comps):
        coords[i + 2] = [c["center"][0], c["center"][1]]

    for e_i in range(ei.shape[1]):
        u, v = int(ei[0, e_i]), int(ei[1, e_i])
        if u > v:
            continue
        oh = ea[e_i, -4:]
        etype = int(np.argmax(oh))
        color, ls, lw, alpha, _ = EDGE_STYLES.get(etype, EDGE_STYLES[3])
        if u == 1 or v == 1:
            comp_idx = v if u == 1 else u
            cx, cy = coords[comp_idx]
            ang = math.atan2(cy, cx)
            jx, jy = r_in * math.cos(ang), r_in * math.sin(ang)
            ax.plot([cx, jx], [cy, jy], color=color, ls=ls, lw=lw, alpha=alpha, zorder=5)
        else:
            ax.plot(
                [coords[u, 0], coords[v, 0]],
                [coords[u, 1], coords[v, 1]],
                color=color,
                ls=ls,
                lw=lw,
                alpha=alpha,
                zorder=5,
            )

    ax.scatter([0.0], [0.0], s=85, c=NODE_COLORS["core"], edgecolors="black", linewidths=1.0, zorder=7)
    ax.scatter([0.0], [r_in], s=65, c=NODE_COLORS["jacket"], marker="s", edgecolors="black", linewidths=0.9, zorder=7)

    for i, c in enumerate(comps):
        cx, cy = coords[i + 2]
        if c["kind"] == "rod":
            col, marker, sz = NODE_COLORS["rod"], "D", 42
        elif c["parent"] is None:
            col, marker, sz = NODE_COLORS["main_tube"], "o", 48
        else:
            col, marker, sz = NODE_COLORS["nested_tube"], "^", 40
        ax.scatter([cx], [cy], s=sz, c=col, marker=marker, edgecolors="black", linewidths=0.7, zorder=6)

    ax.set_xticks([])
    ax.set_yticks([])
    return g


# ---------------------------------------------------------------------------
# Figure 1: Graph Representation Explained
# ---------------------------------------------------------------------------

def _render_fig1_design_panel(ax, defn: dict):
    g = _draw_design_and_graph(ax, defn, defn.get("best_parameters"))
    short_title = defn["name"].replace(" AR-HCF", "")
    if len(short_title) > 40:
        short_title = short_title[:38] + ".."
    n_nodes = g["node_features"].shape[0]
    n_edges = g["edge_index"].shape[1]
    ax.set_title(f"{short_title}\n(|V| = {n_nodes} nodes, |E| = {n_edges} directed edges)", fontsize=9.5, fontweight="bold")


def _render_fig1_info_panel(ax):
    ax.axis("off")
    info_text = (
        "HOW AR-HCF DESIGNS ARE DESCRIBED AS GRAPHS\n"
        "==========================================\n\n"
        "1. GRAPH NODES (V) — 21 Scale-Invariant Features:\n"
        "   • Node 0 (Air Core): Inscribed core disk (r_core) at (0, 0)\n"
        "     where LP_01 (2 modes) and LP_11 (4 modes) are guided.\n"
        "   • Node 1 (Silica Jacket): Outer confining tube (R_jacket).\n"
        "   • Nodes 2..N-1 (Cladding Elements):\n"
        "     - Primary Tubes (depth=1): Ring capillaries facing the core.\n"
        "     - Nested Tubes (depth=2,3): Coaxial rear, V-ear, or wing\n"
        "       tubes fused inside parent capillaries.\n"
        "     - Solid Silica Rods: Interstitial jacket or inner-wall rods.\n"
        "   • Node Features (x_i in R^21):\n"
        "     [cx/R, cy/R, rho/R, cos(theta), sin(theta), cos(2*theta),\n"
        "      sin(2*theta), r_out/r_c, r_in/r_c, wall_t, ARROW phase m,\n"
        "      sin(pi*m), r_c/r_out, glass_area, air_area, depth,\n"
        "      one-hot(core, jacket, main, nested, rod)]\n\n"
        "2. DIRECTED EDGES (E) — 10 Relational Features:\n"
        "   • Type 0 (Core <-> Element): Radial gap & angular exposure.\n"
        "   • Type 1 (Jacket <-> Element): Fused bond chord on jacket.\n"
        "   • Type 2 (Parent <-> Child): Internal nesting fused contact.\n"
        "   • Type 3 (Element <-> Element): Azimuthal/radial air gap\n"
        "     (<20 um) governing inter-tube flux leakage & HOM stripping.\n"
        "   • Edge Features (e_ij in R^10):\n"
        "     [dx/R, dy/R, dist/R, gap/r_c, exp(-gap/5um), chord/r_c,\n"
        "      one-hot edge type (4)]\n\n"
        "3. AZIMUTHAL RAY-CAST & BESSEL DISPERSION INVARIANTS:\n"
        "   • 360-deg ray-casting computes the L^-3 harmonic boundary\n"
        "     radius r_hm3 and wall-layer shielding fractions, enabling\n"
        "     zero-shot transfer to completely unseen fiber geometries."
    )
    ax.text(
        0.02, 0.98, info_text,
        va="top", ha="left", fontsize=9.1, family="monospace",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#ffffff", edgecolor="#adb5bd", lw=1.2),
    )

    legend_handles = [
        mpatches.Patch(color=NODE_COLORS["core"], label="Node: Central Air Core (LP01/LP11)"),
        mpatches.Patch(color=NODE_COLORS["jacket"], label="Node: Fused Silica Jacket"),
        mpatches.Patch(color=NODE_COLORS["main_tube"], label="Node: Primary Anti-Resonant Tube (depth=1)"),
        mpatches.Patch(color=NODE_COLORS["nested_tube"], label="Node: Nested Capillary Tube (depth=2,3)"),
        mpatches.Patch(color=NODE_COLORS["rod"], label="Node: Solid Silica Dispersal/Anchor Rod"),
        plt.Line2D([0], [0], color=EDGE_STYLES[0][0], ls=EDGE_STYLES[0][1], lw=1.8, label=EDGE_STYLES[0][4]),
        plt.Line2D([0], [0], color=EDGE_STYLES[2][0], ls=EDGE_STYLES[2][1], lw=1.8, label=EDGE_STYLES[2][4]),
        plt.Line2D([0], [0], color=EDGE_STYLES[3][0], ls=EDGE_STYLES[3][1], lw=1.8, label=EDGE_STYLES[3][4]),
    ]
    ax.legend(handles=legend_handles, loc="lower left", frameon=True, fontsize=8.5, bbox_to_anchor=(0.02, -0.02))


def plot_graph_representation_explained(definitions: dict[str, dict], plots_dir: Path, separate_root: Path):
    """Figure 1: Detailed explanation of how AR-HCF designs are represented as graphs."""
    folder = "01_graph_representation_explained"
    fig = plt.figure(figsize=(16, 10), dpi=200)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.18], hspace=0.25, wspace=0.18)

    showcase_keys = [
        "Design_01_Pentagonal_Tripod_Nested",
        "Design_03_Hexagonal_Alternating_Single_Twin",
        "Design_06_Octagonal_Alternating_Double_Single",
        "Design_08_Birefringent_Orthogonal_Hybrid_Quad",
    ]
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]

    for p_idx, (key, (r_idx, c_idx)) in enumerate(zip(showcase_keys, positions), start=1):
        if key not in definitions:
            continue
        defn = definitions[key]
        ax = fig.add_subplot(gs[r_idx, c_idx])
        _render_fig1_design_panel(ax, defn)

        sfig, sax = plt.subplots(figsize=(5.8, 5.8))
        _render_fig1_design_panel(sax, defn)
        sfig.tight_layout()
        _save_standalone_vector(sfig, separate_root, folder, f"{p_idx:02d}_{key}")

    ax_info = fig.add_subplot(gs[:, 2])
    _render_fig1_info_panel(ax_info)

    sfig, sax = plt.subplots(figsize=(6.8, 9.6))
    _render_fig1_info_panel(sax)
    _save_standalone_vector(sfig, separate_root, folder, "05_graph_schema_and_legend")

    fig.suptitle("AR-HCF Universal Graph Representation Across Diverse Fiber Topologies", fontsize=14, fontweight="bold", y=0.98)
    fig.savefig(plots_dir / f"{folder}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: All 10 Designs Graph Gallery
# ---------------------------------------------------------------------------

def _render_fig2_design_panel(ax, dname: str, defn: dict, shift_map: dict, left_out_designs: list[str] | str):
    left_out_set = set(_as_design_list(left_out_designs))
    g = _draw_design_and_graph(ax, defn, defn.get("best_parameters"))
    srow = shift_map.get(dname, {})
    cl_pred = srow.get("design_gnn_pred_cl_fm_db_km", float("nan"))
    n01 = srow.get("design_gnn_neff_lp01", float("nan"))
    n11 = srow.get("design_gnn_neff_lp11", float("nan"))
    n_nodes = g["node_features"].shape[0]
    n_edges = g["edge_index"].shape[1]

    short_label = dname.replace("_", " ")
    if len(short_label) > 32:
        short_label = short_label[:30] + ".."
    is_held = dname in left_out_set
    tag = " [HELD-OUT UNSEEN]" if is_held else ""
    title_color = "#c1121f" if is_held else "black"
    if is_held:
        for spine in ax.spines.values():
            spine.set_edgecolor("#c1121f")
            spine.set_linewidth(2.5)

    ax.set_title(
        f"{short_label}{tag}\n"
        f"|V|={n_nodes}, |E|={n_edges} | Pred CL={cl_pred:.4f} dB/km\n"
        f"n_eff(LP01)={n01:.6f} | n_eff(LP11)={n11:.6f}",
        fontsize=8.0,
        fontweight="bold",
        color=title_color,
    )


def plot_all_10_designs_gallery(definitions: dict[str, dict], shifts_df: pd.DataFrame, left_out_designs: list[str] | str, plots_dir: Path, separate_root: Path):
    """Figure 2: Gallery of all AR-HCF designs with overlaid graphs and GNN predictions."""
    folder = "02_all_10_designs_graph_gallery"
    held_list = _as_design_list(left_out_designs)
    sorted_items = sorted(definitions.items())
    n_designs = len(sorted_items)
    ncols = 5
    nrows = max(1, math.ceil(n_designs / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 4.5 * nrows), dpi=200)
    axes_flat = np.atleast_1d(axes).ravel()
    shift_map = {row["design_name"]: row for _, row in shifts_df.iterrows()}

    for idx, (dname, defn) in enumerate(sorted_items):
        ax = axes_flat[idx]
        _render_fig2_design_panel(ax, dname, defn, shift_map, held_list)

        sfig, sax = plt.subplots(figsize=(5.4, 5.4))
        _render_fig2_design_panel(sax, dname, defn, shift_map, held_list)
        sfig.tight_layout()
        _save_standalone_vector(sfig, separate_root, folder, f"{idx + 1:02d}_{dname}")

    for extra_idx in range(n_designs, len(axes_flat)):
        axes_flat[extra_idx].axis("off")

    fig.suptitle(
        f"All {n_designs} AR-HCF Designs: Cross-Sections, GNN Graphs & First-Iteration Shifts "
        f"(Held-Out Unseen: {_format_holdout_codes(held_list)})",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(plots_dir / f"{folder}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: CL LP_01 Predictions & Residuals
# ---------------------------------------------------------------------------

def _render_fig3_general_parity(ax, gen_seen: pd.DataFrame, gen_unseen: pd.DataFrame, metrics_df: pd.DataFrame, left_out_designs: list[str] | str):
    for dname, grp in gen_seen.groupby("design_name"):
        col = DESIGN_PALETTE.get(dname, "#457b9d")
        ax.scatter(grp["true_log10_cl_fm"], grp["pred_log10_cl_fm"], alpha=0.72, s=24, c=col, label=f"{dname[:18]} (Seen)")
    if len(gen_unseen) > 0:
        for u_i, (dname, grp) in enumerate(sorted(gen_unseen.groupby("design_name"))):
            mk = UNSEEN_MARKERS[u_i % len(UNSEEN_MARKERS)]
            uc = UNSEEN_COLORS[u_i % len(UNSEEN_COLORS)]
            ax.scatter(
                grp["true_log10_cl_fm"],
                grp["pred_log10_cl_fm"],
                alpha=0.88,
                s=44 if mk == "*" else 34,
                c=uc,
                edgecolors="black",
                linewidths=0.6,
                marker=mk,
                label=f"{dname[:15]} (UNSEEN)",
                zorder=5 + u_i,
            )
    all_gen = pd.concat([gen_seen, gen_unseen], ignore_index=True)
    if len(all_gen) > 0:
        lo = min(all_gen["true_log10_cl_fm"].min(), all_gen["pred_log10_cl_fm"].min()) - 0.2
        hi = max(all_gen["true_log10_cl_fm"].max(), all_gen["pred_log10_cl_fm"].max()) + 0.2
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="Ideal y = x")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    seen_row = metrics_df[metrics_df["model_name"] == "General_GNN (Seen Designs Test)"].iloc[0]
    ax.set_title(
        f"General GNN (Seen Test + Zero-Shot Unseen)\nSeen MAE = {seen_row['cl_log10_mae']:.3f} | Seen R² = {seen_row['cl_log10_r2']:.3f}",
        fontsize=10.2,
        fontweight="bold",
    )
    ax.set_xlabel("True FEM log10(CL_LP01 [dB/km])")
    ax.set_ylabel("General GNN Predicted log10(CL_LP01 [dB/km])")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left")


def _render_fig3_design_parity(ax, ind_df: pd.DataFrame):
    for dname, grp in ind_df.groupby("design_name"):
        col = DESIGN_PALETTE.get(dname, "#457b9d")
        ax.scatter(grp["true_log10_cl_fm"], grp["pred_log10_cl_fm"], alpha=0.72, s=24, c=col, label=dname[:22])
    if len(ind_df) > 0:
        lo = min(ind_df["true_log10_cl_fm"].min(), ind_df["pred_log10_cl_fm"].min()) - 0.2
        hi = max(ind_df["true_log10_cl_fm"].max(), ind_df["pred_log10_cl_fm"].max()) + 0.2
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="Ideal y = x")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ind_mae = np.mean(np.abs(ind_df["true_log10_cl_fm"] - ind_df["pred_log10_cl_fm"]))
        ind_r2 = 1.0 - np.sum((ind_df["true_log10_cl_fm"] - ind_df["pred_log10_cl_fm"]) ** 2) / np.sum(
            (ind_df["true_log10_cl_fm"] - ind_df["true_log10_cl_fm"].mean()) ** 2
        )
    else:
        ind_mae = ind_r2 = float("nan")
    ax.set_title(
        f"Design-Specific GNNs (Held-Out Test)\nTest MAE = {ind_mae:.3f} log10(dB/km) | R² = {ind_r2:.3f}",
        fontsize=10.2,
        fontweight="bold",
    )
    ax.set_xlabel("True FEM log10(CL_LP01 [dB/km])")
    ax.set_ylabel("Design GNN Predicted log10(CL_LP01 [dB/km])")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper left")


def _render_fig3_residuals(ax, gen_seen: pd.DataFrame, ind_df: pd.DataFrame):
    if len(gen_seen) > 0:
        res_gen = gen_seen["pred_log10_cl_fm"] - gen_seen["true_log10_cl_fm"]
        ax.hist(res_gen, bins=32, alpha=0.55, color="#457b9d", density=True, label=f"General Seen (std={res_gen.std():.3f})")
    if len(ind_df) > 0:
        res_ind = ind_df["pred_log10_cl_fm"] - ind_df["true_log10_cl_fm"]
        ax.hist(res_ind, bins=32, alpha=0.55, color="#e63946", density=True, label=f"Design GNNs (std={res_ind.std():.3f})")
    ax.axvline(0.0, color="black", ls="--", lw=1.2)
    ax.set_title("Test Residual Distribution (Predicted - True)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Residual Error in log10(CL_LP01 [dB/km])")
    ax.set_ylabel("Density")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)


def plot_cl_parity_and_residuals(combined_preds: pd.DataFrame, metrics_df: pd.DataFrame, left_out_designs: list[str] | str, plots_dir: Path, separate_root: Path):
    """Figure 3: Held-out test parity plot and error distribution for LP_01 Confinement Loss."""
    folder = "03_cl_lp01_predictions_and_residuals"
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.3), dpi=200)

    gen_seen = combined_preds[combined_preds["model_type"] == "General_GNN"]
    gen_unseen = combined_preds[combined_preds["model_type"] == "General_GNN_ZeroShot_Unseen"]
    ind_df = combined_preds[combined_preds["model_type"] == "Design_Specific_GNN"]

    _render_fig3_general_parity(axes[0], gen_seen, gen_unseen, metrics_df, left_out_designs)
    _render_fig3_design_parity(axes[1], ind_df)
    _render_fig3_residuals(axes[2], gen_seen, ind_df)

    for stem, fn, args in [
        ("01_general_gnn_parity", _render_fig3_general_parity, (gen_seen, gen_unseen, metrics_df, left_out_designs)),
        ("02_design_specific_gnns_parity", _render_fig3_design_parity, (ind_df,)),
        ("03_test_residual_distribution", _render_fig3_residuals, (gen_seen, ind_df)),
    ]:
        sfig, sax = plt.subplots(figsize=(6.0, 5.2))
        fn(sax, *args)
        sfig.tight_layout()
        _save_standalone_vector(sfig, separate_root, folder, stem)

    fig.suptitle("LP_01 Fundamental Mode Confinement Loss (CL) Prediction Performance on Held-Out Test Set", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(plots_dir / f"{folder}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: First-Iteration n_eff Shifts (LP_01 & LP_11)
# ---------------------------------------------------------------------------

def _render_fig4_lp01_parity(ax, ind_df: pd.DataFrame):
    sub01 = ind_df[ind_df["true_lp01_neff_re"].notna()]
    if len(sub01) > 0:
        ax.scatter(
            sub01["true_lp01_neff_re"],
            sub01["nguess_lp01"],
            alpha=0.45,
            s=20,
            color="#adb5bd",
            label="Analytical Capillary Guess (nguess_01)",
        )
        ax.scatter(
            sub01["true_lp01_neff_re"],
            sub01["pred_lp01_neff_re"],
            alpha=0.75,
            s=22,
            color="#1d3557",
            label="GNN Predicted First-Iter Shift",
        )
        lo = min(sub01["nguess_lp01"].min(), sub01["true_lp01_neff_re"].min()) - 5e-5
        hi = max(sub01["true_lp01_neff_re"].max(), sub01["pred_lp01_neff_re"].max()) + 5e-5
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.2, label="Exact FEM Eigenvalue (y = x)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        mae_gnn = np.mean(np.abs(sub01["true_lp01_neff_re"] - sub01["pred_lp01_neff_re"]))
        mae_cap = np.mean(np.abs(sub01["true_lp01_neff_re"] - sub01["nguess_lp01"]))
        ax.set_title(
            f"LP_01 First-Iteration n_eff Prediction\nCapillary MAE={mae_cap:.2e} -> GNN MAE={mae_gnn:.2e} ({mae_cap/max(mae_gnn,1e-12):.1f}x better)",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_xlabel("True FEM Re(n_eff) [LP_01]")
    ax.set_ylabel("Predicted / Initial Shift Re(n_eff)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")


def _render_fig4_lp11_parity(ax, ind_df: pd.DataFrame):
    sub11 = ind_df[ind_df["true_lp11_neff_re"].notna()]
    if len(sub11) > 0:
        pred_col = "pred_lp11_target_neff_re" if "pred_lp11_target_neff_re" in sub11.columns else "pred_lp11_neff_re"
        ax.scatter(
            sub11["true_lp11_neff_re"],
            sub11["nguess_lp11"],
            alpha=0.45,
            s=24,
            color="#adb5bd",
            label="Analytical Capillary Guess (nguess_11)",
        )
        if "lp11_mode_count" in sub11.columns and (sub11["lp11_mode_count"] == 1).any():
            sq = sub11[sub11["lp11_mode_count"] == 4]
            sm = sub11[sub11["lp11_mode_count"] == 1]
            if len(sm) > 0:
                ax.scatter(
                    sm["true_lp11_neff_re"],
                    sm[pred_col],
                    alpha=0.72,
                    s=24,
                    marker="s",
                    color="#0077b6",
                    label=f"GNN Shift (3rd-mode LP_11, N={len(sm)})",
                )
            if len(sq) > 0:
                ax.scatter(
                    sq["true_lp11_neff_re"],
                    sq[pred_col],
                    alpha=0.85,
                    s=30,
                    marker="o",
                    color="#2a9d8f",
                    label=f"GNN Shift (4-mode quad, N={len(sq)})",
                )
        else:
            ax.scatter(
                sub11["true_lp11_neff_re"],
                sub11[pred_col],
                alpha=0.80,
                s=30,
                color="#2a9d8f",
                label="GNN Predicted First-Iter Shift",
            )
        lo = min(sub11["nguess_lp11"].min(), sub11["true_lp11_neff_re"].min()) - 8e-5
        hi = max(sub11["true_lp11_neff_re"].max(), sub11[pred_col].max()) + 8e-5
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.2, label="Exact FEM Eigenvalue (y = x)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        mae_gnn11 = np.mean(np.abs(sub11["true_lp11_neff_re"] - sub11[pred_col]))
        mae_cap11 = np.mean(np.abs(sub11["true_lp11_neff_re"] - sub11["nguess_lp11"]))
        ax.set_title(
            f"LP_11 First-Iteration n_eff Prediction (N={len(sub11)})\nCapillary MAE={mae_cap11:.2e} -> GNN MAE={mae_gnn11:.2e} ({mae_cap11/max(mae_gnn11,1e-12):.1f}x better)",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_xlabel("True FEM Re(n_eff) [LP_11]")
    ax.set_ylabel("Predicted / Initial Shift Re(n_eff)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6, loc="upper left")


def _render_fig4_error_bars(ax, ind_df: pd.DataFrame, gen_df: pd.DataFrame, left_out_designs: list[str] | str):
    left_out_set = set(_as_design_list(left_out_designs))
    active_designs = sorted(ind_df["design_name"].unique())
    x = np.arange(len(active_designs))
    width = 0.26

    cap_01_errs, gen_01_errs, des_01_errs = [], [], []
    labels = []
    for d in active_designs:
        s_ind = ind_df[(ind_df["design_name"] == d) & ind_df["true_lp01_neff_re"].notna()]
        s_gen = gen_df[(gen_df["design_name"] == d) & gen_df["true_lp01_neff_re"].notna()]
        cap_01_errs.append(float(np.mean(np.abs(s_ind["true_lp01_neff_re"] - s_ind["nguess_lp01"]))))
        gen_01_errs.append(float(np.mean(np.abs(s_gen["true_lp01_neff_re"] - s_gen["pred_lp01_neff_re"]))))
        des_01_errs.append(float(np.mean(np.abs(s_ind["true_lp01_neff_re"] - s_ind["pred_lp01_neff_re"]))))
        labels.append(f"{d[:9]}\n(UNSEEN)" if d in left_out_set else d[:9])

    ax.bar(x - width, cap_01_errs, width, color="#adb5bd", edgecolor="black", label="Analytical Capillary Guess")
    ax.bar(x, gen_01_errs, width, color="#457b9d", edgecolor="black", label="General GNN Shift")
    ax.bar(x + width, des_01_errs, width, color="#e63946", edgecolor="black", label="Design-Specific GNN Shift")
    ax.set_yscale("log")
    ax.set_xticks(x)
    if len(active_designs) >= 10:
        ax.set_xticklabels(labels, fontsize=7.8, fontweight="bold", rotation=25, ha="right")
    else:
        ax.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Mean Absolute Shift Error |Δn_eff| (log scale)")
    ax.set_title("First-Iteration Shift Error Reduction by Design", fontsize=10, fontweight="bold")
    ax.grid(True, which="both", axis="y", alpha=0.3)
    ax.legend(fontsize=8)


def plot_neff_first_iteration_shifts(combined_preds: pd.DataFrame, left_out_designs: list[str] | str, plots_dir: Path, separate_root: Path):
    """Figure 4: Parity and shift error reduction for LP_01 and LP_11 Re(n_eff)."""
    folder = "04_neff_lp01_lp11_first_iteration_shifts"
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.3), dpi=200)

    ind_df = combined_preds[combined_preds["model_type"] == "Design_Specific_GNN"]
    gen_df = combined_preds[combined_preds["model_type"].isin(["General_GNN", "General_GNN_ZeroShot_Unseen"])]

    _render_fig4_lp01_parity(axes[0], ind_df)
    _render_fig4_lp11_parity(axes[1], ind_df)
    _render_fig4_error_bars(axes[2], ind_df, gen_df, left_out_designs)

    for stem, fn, args in [
        ("01_lp01_neff_parity", _render_fig4_lp01_parity, (ind_df,)),
        ("02_lp11_neff_parity", _render_fig4_lp11_parity, (ind_df,)),
        ("03_shift_error_reduction_by_design", _render_fig4_error_bars, (ind_df, gen_df, left_out_designs)),
    ]:
        sfig, sax = plt.subplots(figsize=(6.0, 5.2))
        fn(sax, *args)
        sfig.tight_layout()
        _save_standalone_vector(sfig, separate_root, folder, stem)

    fig.suptitle(
        "Warm-Start Effective Index (n_eff) Accuracy for First-Iteration FEM Convergence (LP_01 & LP_11)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(plots_dir / f"{folder}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Left-Out Unseen Design Confinement Loss Results
# ---------------------------------------------------------------------------

def _render_fig5_unseen_geom(ax, defn: dict, left_out: str, n_unseen: int, compact: bool = False):
    _draw_design_and_graph(ax, defn, defn.get("best_parameters"))
    if compact:
        ax.set_title(
            f"{left_out[:9]} (Unseen)\n(N={n_unseen} evals excluded)",
            fontsize=8.6,
            fontweight="bold",
            color="#c1121f",
        )
    else:
        ax.set_title(
            f"Left-Out Unseen Geometry: {left_out[:32]}\n"
            f"(0% of this design's {n_unseen} evaluations seen by General GNN)",
            fontsize=9.8,
            fontweight="bold",
            color="#c1121f",
        )


def _render_fig5_zeroshot_all(ax, fig: plt.Figure, unseen_all: pd.DataFrame):
    if len(unseen_all) > 0:
        vmin = float(unseen_all["core_radius_um"].min())
        vmax = float(unseen_all["core_radius_um"].max())
        groups = list(sorted(unseen_all.groupby("design_name")))
        if len(groups) > 1:
            markers = ["o", "^", "s", "D", "P"]
            sc = None
            per_lines = []
            for gi, (dn, grp) in enumerate(groups):
                sc = ax.scatter(
                    grp["true_log10_cl_fm"],
                    grp["pred_log10_cl_fm"],
                    c=grp["core_radius_um"],
                    cmap="viridis",
                    vmin=vmin,
                    vmax=vmax,
                    s=24,
                    alpha=0.78,
                    marker=markers[gi % len(markers)],
                    label=f"{dn[:9]} (N={len(grp)})",
                )
                g_mae = float(np.mean(np.abs(grp["true_log10_cl_fm"] - grp["pred_log10_cl_fm"])))
                g_r = float(np.corrcoef(grp["true_log10_cl_fm"], grp["pred_log10_cl_fm"])[0, 1]) if len(grp) > 1 else float("nan")
                per_lines.append(f"{dn[:9]}: MAE={g_mae:.3f}, r={g_r:.3f}")
            ax.text(
                0.98, 0.03, "\n".join(per_lines),
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#adb5bd", alpha=0.92),
            )
        else:
            sc = ax.scatter(
                unseen_all["true_log10_cl_fm"],
                unseen_all["pred_log10_cl_fm"],
                c=unseen_all["core_radius_um"],
                cmap="viridis",
                vmin=vmin,
                vmax=vmax,
                s=22,
                alpha=0.78,
            )
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("Core Radius r_core [µm]", fontsize=8.5)
        lo = min(unseen_all["true_log10_cl_fm"].min(), unseen_all["pred_log10_cl_fm"].min()) - 0.2
        hi = max(unseen_all["true_log10_cl_fm"].max(), unseen_all["pred_log10_cl_fm"].max()) + 0.2
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.4, label="Ideal y = x")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

        mae_all = float(np.mean(np.abs(unseen_all["true_log10_cl_fm"] - unseen_all["pred_log10_cl_fm"])))
        rmse_all = float(np.sqrt(np.mean((unseen_all["true_log10_cl_fm"] - unseen_all["pred_log10_cl_fm"]) ** 2)))
        corr_r = float(np.corrcoef(unseen_all["true_log10_cl_fm"], unseen_all["pred_log10_cl_fm"])[0, 1])
        ax.set_title(
            f"Zero-Shot General GNN on All {len(unseen_all)} Evals\n"
            f"MAE = {mae_all:.3f} | RMSE = {rmse_all:.3f} | Pearson r = {corr_r:.3f}",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_xlabel("True FEM log10(CL_LP01 [dB/km])")
    ax.set_ylabel("Zero-Shot General GNN log10(CL_LP01)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.0)


def _render_fig5_head_to_head(ax, unseen_test: pd.DataFrame, ind_test: pd.DataFrame):
    if len(unseen_test) > 0:
        mae_zs = float(np.mean(np.abs(unseen_test["true_log10_cl_fm"] - unseen_test["pred_log10_cl_fm"])))
        ax.scatter(
            unseen_test["true_log10_cl_fm"],
            unseen_test["pred_log10_cl_fm"],
            s=32,
            alpha=0.80,
            color="#457b9d",
            label=f"Zero-Shot General GNN (MAE={mae_zs:.3f})",
        )
    if len(ind_test) > 0:
        mae_sup = float(np.mean(np.abs(ind_test["true_log10_cl_fm"] - ind_test["pred_log10_cl_fm"])))
        ax.scatter(
            ind_test["true_log10_cl_fm"],
            ind_test["pred_log10_cl_fm"],
            s=32,
            alpha=0.80,
            color="#e63946",
            marker="^",
            label=f"Supervised Design GNN (MAE={mae_sup:.3f})",
        )
    if len(unseen_test) > 0:
        lo = min(unseen_test["true_log10_cl_fm"].min(), unseen_test["pred_log10_cl_fm"].min()) - 0.2
        hi = max(unseen_test["true_log10_cl_fm"].max(), unseen_test["pred_log10_cl_fm"].max()) + 0.2
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.3, label="Ideal y = x")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    ax.set_title(
        f"Unseen Design Held-Out Test Split (N={len(unseen_test)})\nZero-Shot General GNN vs. Supervised Design GNN",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xlabel("True FEM log10(CL_LP01 [dB/km])")
    ax.set_ylabel("Predicted log10(CL_LP01 [dB/km])")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.2)


def _render_fig5_residuals(ax, unseen_all: pd.DataFrame, ind_test: pd.DataFrame):
    if len(unseen_all) > 0:
        res_zs = unseen_all["pred_log10_cl_fm"] - unseen_all["true_log10_cl_fm"]
        ax.hist(
            res_zs,
            bins=30,
            alpha=0.60,
            color="#457b9d",
            density=True,
            label=f"Zero-Shot General (bias={res_zs.mean():+.2f}, std={res_zs.std():.2f})",
        )
    if len(ind_test) > 0:
        res_sup = ind_test["pred_log10_cl_fm"] - ind_test["true_log10_cl_fm"]
        ax.hist(
            res_sup,
            bins=25,
            alpha=0.60,
            color="#e63946",
            density=True,
            label=f"Supervised Design Test (bias={res_sup.mean():+.2f}, std={res_sup.std():.2f})",
        )
    ax.axvline(0.0, color="black", ls="--", lw=1.2)
    ax.set_title("Residual Error Distribution on Left-Out Design", fontsize=10, fontweight="bold")
    ax.set_xlabel("Prediction Error (Predicted - True) [log10(dB/km)]")
    ax.set_ylabel("Density")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0)


def _render_fig5_landscape(ax, unseen_all: pd.DataFrame, left_out: str):
    if len(unseen_all) > 0:
        sorted_df = unseen_all.sort_values("true_log10_cl_fm").reset_index(drop=True)
        idx_arr = np.arange(len(sorted_df))
        ax.scatter(
            idx_arr,
            sorted_df["pred_log10_cl_fm"],
            s=12,
            alpha=0.35,
            color="#457b9d",
            label="Zero-Shot General GNN (Individual Geometries)",
        )
        win = max(5, len(sorted_df) // 25)
        rolling_pred = pd.Series(sorted_df["pred_log10_cl_fm"]).rolling(win, min_periods=1, center=True).mean()
        ax.plot(
            idx_arr,
            rolling_pred,
            color="#1d3557",
            lw=2.2,
            label=f"Zero-Shot General GNN ({win}-Eval Moving Avg)",
        )
        ax.plot(
            idx_arr,
            sorted_df["true_log10_cl_fm"],
            color="#e63946",
            lw=2.2,
            label="True FEM log10(CL_LP01) (Sorted Low -> High Loss)",
        )
    ax.set_title(
        f"Zero-Shot Confinement Loss Landscape Tracking Across {len(unseen_all)} Unseen Geometries ({left_out})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xlabel("Unseen Design Evaluations Sorted by True FEM Confinement Loss (Best -> Worst)")
    ax.set_ylabel("log10(CL_LP01 [dB/km])")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.8)


def plot_left_out_unseen_design_cl(
    definitions: dict[str, dict],
    results: dict,
    plots_dir: Path,
    separate_root: Path,
):
    """Figure 5: Dedicated deep-dive into how well the General GNN predicts CL on the Left-Out Unseen Designs."""
    folder = "05_left_out_unseen_design_cl_results"
    held_list = _as_design_list(results.get("left_out_designs") or results["left_out_design"])
    held_set = set(held_list)
    codes_str = _format_holdout_codes(held_list)
    unseen_all = results["gen_pred_unseen_all"]
    unseen_test = results["gen_pred_unseen_test"]
    ind_test = results["combined_preds"][
        (results["combined_preds"]["model_type"] == "Design_Specific_GNN")
        & (results["combined_preds"]["design_name"].isin(held_set))
    ]

    fig = plt.figure(figsize=(18, 10.2), dpi=200)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.95], hspace=0.30, wspace=0.25)

    if len(held_list) == 1:
        d0 = held_list[0]
        n0 = int((unseen_all["design_name"] == d0).sum()) if len(unseen_all) > 0 else 0
        ax0 = fig.add_subplot(gs[0, 0])
        _render_fig5_unseen_geom(ax0, definitions[d0], d0, n0)

        sfig0, sax0 = plt.subplots(figsize=(5.6, 5.6))
        _render_fig5_unseen_geom(sax0, definitions[d0], d0, n0)
        sfig0.tight_layout()
        _save_standalone_vector(sfig0, separate_root, folder, "01_unseen_geometry_graph")
    else:
        sub_gs = gs[0, 0].subgridspec(1, len(held_list), wspace=0.10)
        sfig0, saxes0 = plt.subplots(1, len(held_list), figsize=(5.0 * len(held_list), 5.0))
        saxes0_flat = np.atleast_1d(saxes0).ravel()
        for hi, hd in enumerate(held_list):
            nh = int((unseen_all["design_name"] == hd).sum()) if len(unseen_all) > 0 else 0
            ax_h = fig.add_subplot(sub_gs[0, hi])
            _render_fig5_unseen_geom(ax_h, definitions[hd], hd, nh, compact=True)
            _render_fig5_unseen_geom(saxes0_flat[hi], definitions[hd], hd, nh, compact=False)
        sfig0.suptitle(f"Held-Out Unseen Geometries ({codes_str})", fontsize=12, fontweight="bold", y=1.01)
        sfig0.tight_layout()
        _save_standalone_vector(sfig0, separate_root, folder, "01_unseen_geometry_graph")

    ax1 = fig.add_subplot(gs[0, 1])
    _render_fig5_zeroshot_all(ax1, fig, unseen_all)

    ax2 = fig.add_subplot(gs[0, 2])
    _render_fig5_head_to_head(ax2, unseen_test, ind_test)

    ax3 = fig.add_subplot(gs[1, 0])
    _render_fig5_residuals(ax3, unseen_all, ind_test)

    ax4 = fig.add_subplot(gs[1, 1:])
    _render_fig5_landscape(ax4, unseen_all, codes_str)

    sfig1, sax1 = plt.subplots(figsize=(6.4, 5.2))
    _render_fig5_zeroshot_all(sax1, sfig1, unseen_all)
    sfig1.tight_layout()
    _save_standalone_vector(sfig1, separate_root, folder, "02_zero_shot_all_evals_parity")

    sfig2, sax2 = plt.subplots(figsize=(6.0, 5.2))
    _render_fig5_head_to_head(sax2, unseen_test, ind_test)
    sfig2.tight_layout()
    _save_standalone_vector(sfig2, separate_root, folder, "03_zero_shot_vs_supervised_test_parity")

    sfig3, sax3 = plt.subplots(figsize=(6.0, 5.0))
    _render_fig5_residuals(sax3, unseen_all, ind_test)
    sfig3.tight_layout()
    _save_standalone_vector(sfig3, separate_root, folder, "04_residual_error_distribution")

    sfig4, sax4 = plt.subplots(figsize=(10.5, 4.8))
    _render_fig5_landscape(sax4, unseen_all, codes_str)
    sfig4.tight_layout()
    _save_standalone_vector(sfig4, separate_root, folder, "05_sorted_loss_landscape_tracking")

    proto = _format_holdout_protocol(len(held_list))
    fig.suptitle(
        f"{proto} Generalization Test: Zero-Shot General GNN on Never-Seen {codes_str}",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(plots_dir / f"{folder}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: Left-Out Unseen Design First-Iteration n_eff Shifts
# ---------------------------------------------------------------------------

def _render_fig6_lp01_parity(ax, unseen_all: pd.DataFrame):
    sub01 = unseen_all[unseen_all["true_lp01_neff_re"].notna()]
    if len(sub01) > 0:
        mae_cap = float(np.mean(np.abs(sub01["true_lp01_neff_re"] - sub01["nguess_lp01"])))
        mae_zs = float(np.mean(np.abs(sub01["true_lp01_neff_re"] - sub01["pred_lp01_neff_re"])))
        gain = mae_cap / max(mae_zs, 1e-12)

        ax.scatter(
            sub01["true_lp01_neff_re"],
            sub01["nguess_lp01"],
            s=22,
            alpha=0.45,
            color="#adb5bd",
            label=f"Analytical Capillary Guess (MAE={mae_cap:.2e})",
        )
        ax.scatter(
            sub01["true_lp01_neff_re"],
            sub01["pred_lp01_neff_re"],
            s=24,
            alpha=0.80,
            color="#1d3557",
            label=f"Zero-Shot General GNN (MAE={mae_zs:.2e})",
        )
        lo = min(sub01["nguess_lp01"].min(), sub01["true_lp01_neff_re"].min()) - 4e-5
        hi = max(sub01["true_lp01_neff_re"].max(), sub01["pred_lp01_neff_re"].max()) + 4e-5
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.3, label="Exact FEM Eigenvalue (y = x)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(
            f"Unseen Design LP_01 Re(n_eff) Parity\nZero-Shot GNN is {gain:.1f}x More Accurate than Capillary",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_xlabel("True FEM Re(n_eff) [LP_01]")
    ax.set_ylabel("Predicted / Capillary Re(n_eff)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.0)


def _render_fig6_delta_vs_rcore(ax, unseen_all: pd.DataFrame):
    sub01 = unseen_all[unseen_all["true_lp01_neff_re"].notna()]
    if len(sub01) > 0:
        true_delta_01 = (sub01["true_lp01_neff_re"] - sub01["nguess_lp01"]) * 1e4
        pred_delta_01 = (sub01["pred_lp01_neff_re"] - sub01["nguess_lp01"]) * 1e4
        ax.scatter(
            sub01["core_radius_um"],
            true_delta_01,
            s=22,
            alpha=0.55,
            color="#e63946",
            label="True FEM Δn_eff(LP_01) [×10⁻⁴]",
        )
        ax.scatter(
            sub01["core_radius_um"],
            pred_delta_01,
            s=22,
            alpha=0.75,
            color="#1d3557",
            marker="x",
            label="Zero-Shot General GNN Δn_eff(LP_01)",
        )
    sub11 = unseen_all[unseen_all["true_lp11_neff_re"].notna()]
    if len(sub11) > 0:
        pred11_col = "pred_lp11_target_neff_re" if "pred_lp11_target_neff_re" in sub11.columns else "pred_lp11_neff_re"
        true_delta_11 = (sub11["true_lp11_neff_re"] - sub11["nguess_lp11"]) * 1e4
        pred_delta_11 = (sub11[pred11_col] - sub11["nguess_lp11"]) * 1e4
        ax.scatter(
            sub11["core_radius_um"],
            true_delta_11,
            s=36,
            alpha=0.85,
            color="#2a9d8f",
            marker="D",
            label="True FEM Δn_eff(LP_11) [×10⁻⁴]",
        )
        ax.scatter(
            sub11["core_radius_um"],
            pred_delta_11,
            s=36,
            alpha=0.90,
            color="#ffb703",
            edgecolors="black",
            marker="^",
            label="Zero-Shot General GNN Δn_eff(LP_11)",
        )
    ax.set_title("Shift Residual Δn_eff = Re(n_eff) - n_guess vs. r_core", fontsize=10, fontweight="bold")
    ax.set_xlabel("Inscribed Core Radius r_core [µm]")
    ax.set_ylabel("Shift Residual Δn_eff [×10⁻⁴]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0)


def _render_fig6_shift_error_bars(ax, unseen_test: pd.DataFrame, ind_test: pd.DataFrame):
    s_zs = unseen_test[unseen_test["true_lp01_neff_re"].notna()]
    s_sup = ind_test[ind_test["true_lp01_neff_re"].notna()]
    if len(s_zs) > 0 and len(s_sup) > 0:
        cap_err = float(np.mean(np.abs(s_zs["true_lp01_neff_re"] - s_zs["nguess_lp01"]))) * 1e6
        zs_err = float(np.mean(np.abs(s_zs["true_lp01_neff_re"] - s_zs["pred_lp01_neff_re"]))) * 1e6
        sup_err = float(np.mean(np.abs(s_sup["true_lp01_neff_re"] - s_sup["pred_lp01_neff_re"]))) * 1e6

        categories = ["Analytical\nCapillary", "Zero-Shot\nGeneral GNN", "Supervised\nDesign GNN"]
        vals = [cap_err, zs_err, sup_err]
        colors = ["#adb5bd", "#457b9d", "#e63946"]
        bars = ax.bar(categories, vals, color=colors, edgecolor="black", width=0.52)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(vals) * 0.02,
                f"{val:.2f} ppm",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_ylim(0, max(vals) * 1.18)
        if s_zs["design_name"].nunique() > 1:
            per_lines = []
            for dn, grp in sorted(s_zs.groupby("design_name")):
                d_err = float(np.mean(np.abs(grp["true_lp01_neff_re"] - grp["pred_lp01_neff_re"]))) * 1e6
                per_lines.append(f"{dn[:9]} ZS: {d_err:.2f} ppm")
            ax.text(
                0.98, 0.96, "\n".join(per_lines),
                transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#adb5bd", alpha=0.92),
            )
    ax.set_ylabel("Mean Shift Error |Δn_eff| [$\times 10^{-6}$ / ppm] (Linear Scale)")
    ax.set_title("Unseen Design First-Iteration Shift Error (Linear Scale)", fontsize=10, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)


def plot_left_out_unseen_design_neff(
    results: dict,
    plots_dir: Path,
    separate_root: Path,
):
    """Figure 6: Dedicated evaluation of First-Iteration n_eff Shifts on the Left-Out Unseen Designs."""
    folder = "06_left_out_unseen_design_neff_shifts"
    held_list = _as_design_list(results.get("left_out_designs") or results["left_out_design"])
    held_set = set(held_list)
    codes_str = _format_holdout_codes(held_list)
    unseen_all = results["gen_pred_unseen_all"]
    unseen_test = results["gen_pred_unseen_test"]
    ind_test = results["combined_preds"][
        (results["combined_preds"]["model_type"] == "Design_Specific_GNN")
        & (results["combined_preds"]["design_name"].isin(held_set))
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), dpi=200)

    _render_fig6_lp01_parity(axes[0], unseen_all)
    _render_fig6_delta_vs_rcore(axes[1], unseen_all)
    _render_fig6_shift_error_bars(axes[2], unseen_test, ind_test)

    for stem, fn, args in [
        ("01_unseen_lp01_neff_parity", _render_fig6_lp01_parity, (unseen_all,)),
        ("02_delta_neff_vs_r_core", _render_fig6_delta_vs_rcore, (unseen_all,)),
        ("03_unseen_shift_error_linear", _render_fig6_shift_error_bars, (unseen_test, ind_test)),
    ]:
        sfig, sax = plt.subplots(figsize=(6.0, 5.2))
        fn(sax, *args)
        sfig.tight_layout()
        _save_standalone_vector(sfig, separate_root, folder, stem)

    proto = _format_holdout_protocol(len(held_list))
    fig.suptitle(
        f"{proto} First-Iteration Shift Accuracy on Never-Seen {codes_str}",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(plots_dir / f"{folder}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 7: General GNN Epoch Losses (Linear & Log Scales)
# ---------------------------------------------------------------------------

def _render_fig7_curve_panel(
    ax,
    gen_h: pd.DataFrame,
    left_out_designs: list[str] | str,
    col_tr: str,
    col_va: str,
    col_te: str,
    col_un: str,
    scale_factor: float = 1.0,
    log_scale: bool = False,
    title: str = "",
    ylabel: str = "",
):
    epochs = gen_h["epoch"].to_numpy()
    best_ep = int(gen_h["best_epoch_so_far"].iloc[-1]) if len(gen_h) > 0 else 1
    held_tag = _format_holdout_codes(left_out_designs, sep="+")

    ax.plot(epochs, gen_h[col_tr] * scale_factor, lw=1.8, ls="--", color="#6c757d", label="Train (Seen Designs)")
    ax.plot(epochs, gen_h[col_va] * scale_factor, lw=2.2, color="#1d3557", label="Validation (Seen Designs)")
    ax.plot(epochs, gen_h[col_te] * scale_factor, lw=2.2, color="#2a9d8f", label="Test (Seen Designs)")
    if col_un in gen_h.columns and gen_h[col_un].notna().any():
        ax.plot(
            epochs,
            gen_h[col_un] * scale_factor,
            lw=2.2,
            color="#e63946",
            label=f"Zero-Shot Unseen ({held_tag})",
        )
    ax.axvline(best_ep, color="#ffb703", ls=":", lw=1.6, label=f"Selected Val Epoch ({best_ep})")
    if log_scale:
        ax.set_yscale("log")
    ax.set_title(title, fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.8)


def plot_general_gnn_losses_linear_and_log(hist_df: pd.DataFrame, left_out_design: str, plots_dir: Path, separate_root: Path):
    """Figure 7: 6-panel epoch history of the General GNN in both LINEAR and LOG scales."""
    folder = "07_general_gnn_epoch_losses_linear_and_log"
    gen_h = hist_df[hist_df["model_name"] == "General_GNN"].sort_values("epoch")
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 9.8), dpi=200)

    panel_specs = [
        (
            axes[0, 0], "01_total_loss_linear",
            dict(
                col_tr="train_loss", col_va="val_loss", col_te="test_loss", col_un="unseen_loss",
                scale_factor=1.0, log_scale=False,
                title="General GNN Total Multi-Task Loss (LINEAR Scale)",
                ylabel="Multi-Task Huber Loss (Linear)",
            ),
        ),
        (
            axes[0, 1], "02_total_loss_log",
            dict(
                col_tr="train_loss", col_va="val_loss", col_te="test_loss", col_un="unseen_loss",
                scale_factor=1.0, log_scale=True,
                title="General GNN Total Multi-Task Loss (LOG Scale)",
                ylabel="Multi-Task Huber Loss (Log)",
            ),
        ),
        (
            axes[0, 2], "03_cl_mae_linear",
            dict(
                col_tr="train_cl_mae", col_va="val_cl_mae", col_te="test_cl_mae", col_un="unseen_cl_mae",
                scale_factor=1.0, log_scale=False,
                title="General GNN log10(CL_LP01) MAE (LINEAR Scale)",
                ylabel="MAE in log10(CL_LP01 [dB/km]) (Linear)",
            ),
        ),
        (
            axes[1, 0], "04_cl_mae_log",
            dict(
                col_tr="train_cl_mae", col_va="val_cl_mae", col_te="test_cl_mae", col_un="unseen_cl_mae",
                scale_factor=1.0, log_scale=True,
                title="General GNN log10(CL_LP01) MAE (LOG Scale)",
                ylabel="MAE in log10(CL_LP01 [dB/km]) (Log)",
            ),
        ),
        (
            axes[1, 1], "05_neff_lp01_mae_linear",
            dict(
                col_tr="train_neff01_mae", col_va="val_neff01_mae", col_te="test_neff01_mae", col_un="unseen_neff01_mae",
                scale_factor=1e6, log_scale=False,
                title="General GNN LP_01 n_eff Shift MAE (LINEAR Scale)",
                ylabel="LP_01 |Δn_eff| MAE [$\times 10^{-6}$ / ppm] (Linear)",
            ),
        ),
        (
            axes[1, 2], "06_neff_lp01_mae_log",
            dict(
                col_tr="train_neff01_mae", col_va="val_neff01_mae", col_te="test_neff01_mae", col_un="unseen_neff01_mae",
                scale_factor=1e6, log_scale=True,
                title="General GNN LP_01 n_eff Shift MAE (LOG Scale)",
                ylabel="LP_01 |Δn_eff| MAE [$\times 10^{-6}$ / ppm] (Log)",
            ),
        ),
    ]

    for ax, stem, kwargs in panel_specs:
        _render_fig7_curve_panel(ax, gen_h, left_out_design, **kwargs)
        sfig, sax = plt.subplots(figsize=(6.2, 4.8))
        _render_fig7_curve_panel(sax, gen_h, left_out_design, **kwargs)
        sfig.tight_layout()
        _save_standalone_vector(sfig, separate_root, folder, stem)

    fig.suptitle(
        "General GNN Epoch-by-Epoch Train, Validation, Seen-Test & Unseen-Design Trajectories (Linear & Log Scales)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(plots_dir / f"{folder}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 8: Separate Models Loss Over Epochs (LINEAR Scale)
# ---------------------------------------------------------------------------

def _render_fig8_model_loss_linear(ax, grp: pd.DataFrame, mname: str, left_out_designs: list[str] | str):
    ep = grp["epoch"].to_numpy()
    best_ep = int(grp["best_epoch_so_far"].iloc[-1]) if len(grp) > 0 else 1
    held_list = _as_design_list(left_out_designs)
    held_tag = _format_holdout_codes(held_list, sep="+")

    ax.plot(ep, grp["train_loss"], lw=1.7, ls="--", color="#6c757d", label="Train Loss")
    ax.plot(ep, grp["val_loss"], lw=2.2, color="#1d3557", label="Val Loss")
    if grp["test_loss"].notna().any():
        ax.plot(ep, grp["test_loss"], lw=2.2, color="#e63946", label="Test Loss")
    if mname == "General_GNN" and grp["unseen_loss"].notna().any():
        ax.plot(ep, grp["unseen_loss"], lw=1.9, ls="-.", color="#ffb703", label=f"Unseen ({held_tag})")
    if best_ep > 0:
        ax.axvline(best_ep, color="#2a9d8f", ls=":", lw=1.5, label=f"Best Val Ep ({best_ep})")

    short_m = mname.replace("GNN_Design_", "Design_").replace("_", " ")
    tag = " [Trained from Scratch on Held-Out]" if any(d in mname for d in held_list) else ""
    ax.set_title(f"{short_m[:32]}{tag}\n(LINEAR Scale Loss Trajectory)", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Multi-Task Huber Loss (Linear Scale)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper right")


def plot_separate_models_loss_linear(hist_df: pd.DataFrame, left_out_design: str, plots_dir: Path, separate_root: Path):
    """Figure 8: Separate subplot for each individual model showing Train, Val, and Test Loss in LINEAR scale."""
    folder = "08_separate_models_loss_over_epochs_linear"
    model_names = list(hist_df["model_name"].unique())
    n_models = len(model_names)
    ncols = min(3, max(1, n_models))
    nrows = math.ceil(n_models / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 4.6 * nrows), dpi=200)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, mname in enumerate(model_names):
        ax = axes_flat[idx]
        grp = hist_df[hist_df["model_name"] == mname].sort_values("epoch")
        _render_fig8_model_loss_linear(ax, grp, mname, left_out_design)

        sfig, sax = plt.subplots(figsize=(6.4, 4.8))
        _render_fig8_model_loss_linear(sax, grp, mname, left_out_design)
        sfig.tight_layout()
        _save_standalone_vector(sfig, separate_root, folder, f"{idx + 1:02d}_{mname}")

    for k in range(n_models, len(axes_flat)):
        axes_flat[k].axis("off")

    fig.suptitle(
        "Separate Models: Train, Validation & Test Loss Over Epochs (LINEAR SCALE)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(plots_dir / f"{folder}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 9: Per-Model Convergence Breakdown (Log Loss + Linear Task MAEs)
# ---------------------------------------------------------------------------

def _render_fig9_loss_log(ax, grp: pd.DataFrame, mname: str, show_ylabel: bool = True):
    ep = grp["epoch"].to_numpy()
    short_m = mname.replace("GNN_Design_", "Design_").replace("_", " ")[:22]
    ax.plot(ep, grp["train_loss"], lw=1.6, ls="--", color="#6c757d", label="Train Loss")
    ax.plot(ep, grp["val_loss"], lw=2.0, color="#1d3557", label="Val Loss")
    if grp["test_loss"].notna().any():
        ax.plot(ep, grp["test_loss"], lw=2.0, color="#e63946", label="Test Loss")
    ax.set_yscale("log")
    ax.set_title(f"{short_m}\nTotal Loss (LOG Scale)", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Epoch")
    if show_ylabel:
        ax.set_ylabel("Multi-Task Huber Loss (Log Scale)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5)


def _render_fig9_task_mae_linear(
    ax,
    grp: pd.DataFrame,
    mname: str,
    show_left_ylabel: bool = True,
    show_right_ylabel: bool = True,
):
    ep = grp["epoch"].to_numpy()
    short_m = mname.replace("GNN_Design_", "Design_").replace("_", " ")[:22]

    ax.plot(ep, grp["val_cl_mae"], lw=1.8, ls="--", color="#1d3557", label="Val CL MAE")
    if grp["test_cl_mae"].notna().any():
        ax.plot(ep, grp["test_cl_mae"], lw=2.1, color="#e63946", label="Test CL MAE")
    ax.set_title(f"{short_m}\nTask Test/Val MAE (LINEAR Scale)", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Epoch")
    if show_left_ylabel:
        ax.set_ylabel("log10(CL_LP01) MAE (Linear Scale)", color="#e63946")
    ax.grid(True, alpha=0.3)

    ax_twin = ax.twinx()
    if grp["test_neff01_mae"].notna().any():
        ax_twin.plot(
            ep,
            grp["test_neff01_mae"] * 1e6,
            lw=1.7,
            ls=":",
            color="#2a9d8f",
            label="Test n_eff(LP01) MAE [ppm]",
        )
    if show_right_ylabel:
        ax_twin.set_ylabel("LP_01 |Δn_eff| MAE [ppm] (Linear)", color="#2a9d8f")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_twin.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.0, loc="upper right")


def plot_separate_models_log_and_task_maes(hist_df: pd.DataFrame, left_out_design: str, plots_dir: Path, separate_root: Path):
    """Figure 9: Separate subplots per model — Top Row: LOG scale loss; Bottom Row: LINEAR scale Test/Val Task MAEs."""
    folder = "09_separate_models_loss_log_and_test_mae_linear"
    model_names = list(hist_df["model_name"].unique())
    n_models = len(model_names)

    fig, axes = plt.subplots(2, n_models, figsize=(4.4 * n_models, 8.6), dpi=200)
    if n_models == 1:
        axes = np.expand_dims(axes, axis=1)

    for idx, mname in enumerate(model_names):
        grp = hist_df[hist_df["model_name"] == mname].sort_values("epoch")

        _render_fig9_loss_log(axes[0, idx], grp, mname, show_ylabel=(idx == 0))
        _render_fig9_task_mae_linear(
            axes[1, idx],
            grp,
            mname,
            show_left_ylabel=(idx == 0),
            show_right_ylabel=(idx == n_models - 1),
        )

        # Standalone vector exports for both top and bottom panels of each model
        sfig_top, sax_top = plt.subplots(figsize=(5.6, 4.6))
        _render_fig9_loss_log(sax_top, grp, mname, show_ylabel=True)
        sfig_top.tight_layout()
        _save_standalone_vector(sfig_top, separate_root, folder, f"{idx + 1:02d}_{mname}_total_loss_log")

        sfig_bot, sax_bot = plt.subplots(figsize=(5.8, 4.6))
        _render_fig9_task_mae_linear(sax_bot, grp, mname, show_left_ylabel=True, show_right_ylabel=True)
        sfig_bot.tight_layout()
        _save_standalone_vector(sfig_bot, separate_root, folder, f"{idx + 1:02d}_{mname}_task_mae_linear")

    fig.suptitle(
        "Per-Model Convergence Breakdown: Log-Scale Total Loss (Top) & Linear-Scale Val/Test Task MAEs (Bottom)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(plots_dir / f"{folder}.png", bbox_inches="tight")
    plt.close(fig)


def generate_all_plots(
    definitions: dict[str, dict],
    results: dict,
    plots_dir: Path,
    verbose: bool = True,
):
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    separate_root = plots_dir / "separate_figures"
    separate_root.mkdir(parents=True, exist_ok=True)
    left_out = _as_design_list(results.get("left_out_designs") or results["left_out_design"])

    if verbose:
        print(
            f"\n[Plotting] Generating 9 composite PNG figures in `plots/` and separate .svg/.pdf figures in "
            f"`plots/separate_figures/` (Left-out unseen designs: {_format_holdout_codes(left_out)})..."
        )

    plot_graph_representation_explained(definitions, plots_dir, separate_root)
    plot_all_10_designs_gallery(definitions, results["shifts_df"], left_out, plots_dir, separate_root)
    plot_cl_parity_and_residuals(results["combined_preds"], results["metrics_df"], left_out, plots_dir, separate_root)
    plot_neff_first_iteration_shifts(results["combined_preds"], left_out, plots_dir, separate_root)
    plot_left_out_unseen_design_cl(definitions, results, plots_dir, separate_root)
    plot_left_out_unseen_design_neff(results, plots_dir, separate_root)
    plot_general_gnn_losses_linear_and_log(results["hist_df"], left_out, plots_dir, separate_root)
    plot_separate_models_loss_linear(results["hist_df"], left_out, plots_dir, separate_root)
    plot_separate_models_log_and_task_maes(results["hist_df"], left_out, plots_dir, separate_root)

    if verbose:
        n_svg = len(list(separate_root.rglob("*.svg")))
        n_pdf = len(list(separate_root.rglob("*.pdf")))
        print(f"[Plotting] Saved 9 composite PNG figures in `plots/` and {n_svg} SVG + {n_pdf} PDF standalone figures inside `plots/separate_figures/`.")
