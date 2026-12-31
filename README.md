# Physics-Informed Graph Neural Networks for Modal Analysis and FEM Warm-Starting of Anti-Resonant Hollow-Core Fibers

Official repository of parametric geometries, CAD cross-sections, multi-relational graph representations, FEM optimization logs, and source code accompanying the paper:

> **Physics-Informed Graph Neural Networks for Modal Analysis of Anti-Resonant Hollow-Core Fibers**

## Overview

Full-vector Finite Element Method (FEM) modal analysis of Anti-Resonant Hollow-Core Fibers (AR-HCFs) is computationally expensive and sensitive to the initial effective index guess ($n_{\text{guess}}$) supplied to shift-and-invert Krylov/Arnoldi eigensolvers. Because AR-HCF topologies vary widely in rotational symmetry (4- to 9-fold), tube nesting depth, and solid silica rod placement, fixed-length tabular surrogates cannot transfer across fiber geometries.

This repository provides **ARHCFGraphNet**, a topology-agnostic, physics-informed multi-relational Graph Neural Network (GNN) that encodes arbitrary parametric AR-HCF cross-sections into physical graphs (21 scale-invariant node features, 10 directed edge features across four relation types, and 16 universal global features including $360^\circ$ azimuthal ray-casting invariants) to jointly predict:
- Fundamental-mode ($`\mathrm{LP}_{01}`$) confinement loss ($\log_{10}\text{CL}$) across both orthogonal polarizations.
- First-iteration effective indices $\text{Re}(n_{\text{eff}})$ and eigensolver shifts $\sigma = -(k_0 n_{\text{eff}})^2$ for both $`\mathrm{LP}_{01}`$ and $`\mathrm{LP}_{11}`$ modes, anchored to an azimuthal $L^{-3}$ harmonic-mean boundary prior ($r_{\text{hm3}}$) and Marcatili–Vincetti Bessel-root scaling.

### Key Paper Highlights

| Benchmark / Metric | Result |
| :--- | :--- |
| **Dataset Snapshot** | 20 parametric AR-HCF topologies (13 active, 7 pending); 18,452 logged FEM runs (830.6 compute hours); 13,004 unique valid evaluations |
| **General GNN (Seen Topologies Test)** | $\log_{10}(\text{CL})$ MAE = **0.243** ($R^2 = 0.940$, $r = 0.970$); $`\mathrm{LP}_{01}`$ $n_{\text{eff}}$ error reduced **82.2x** ($1.45 \times 10^{-6}$ MAE); $\text{LP}_{11}$ reduced **135.6x** |
| **General GNN (Zero-Shot Unseen: `Design_10`, `Design_13`)** | $`\mathrm{LP}_{01}`$ $n_{\text{eff}}$ error reduced **34.5x** ($3.25 \times 10^{-6}$ MAE, $R^2 = 0.9988$); $`\mathrm{LP}_{11}`$ reduced **42.3x**; $\log_{10}(\text{CL})$ rank correlation $r = 0.748$ |
| **Closed-Loop NGSolve FEM Speedup ($N=200$, $k=2$, $\text{ncv}=8$)** | **100%** first-attempt $\text{LP}_{01}$ verification; **2.35×–2.59×** paired eigensolve speedup (**4.41×–5.95×** vs. production $k=3$); **54.8%–56.6%** total end-to-end runtime reduction with machine-precision fidelity ($\max|\Delta n_{\text{eff}}| = 2.22 \times 10^{-16}$) |

---

## Repository Structure

```text
.
├── designs/                   # All 20 parametric AR-HCF topologies (Design_01 to Design_20)
│   └── <Design_Name>/
│       ├── geometry.json      # Parametric definition, bounds, derived formulas, and component hierarchy
│       ├── best_geometry.dxf  # CAD cross-section in DXF format
│       └── graph.pdf          # Publication-ready vector graph (full silica walls, nodes, typed edges)
├── optimization_logs/         # Full FEM optimization & complex eigenvalue CSV logs (Design_01 to Design_13)
│   └── <Design_Name>_gnn_eigenvalue_log.csv
└── code/                      # Core scientific pipeline
    ├── GNN/                   # Graph builder, ARHCFGraphNet, training/evaluation, and visualization
    ├── Time reduction/        # Closed-loop NGSolve/ARPACK FEM speedup benchmark + self-contained FEM solver
    ├── Warm start comparison/ # 4-way warm-starter comparison (Marcatili, Ray-Cast, Ridge, General GNN)
    └── Convergence/           # Bayesian Optimization & Adjoint refinement convergence analysis
```

---

## 1. AR-HCF Design Catalog (`designs/`)

Each folder under `designs/` contains the exact parametric specification (`geometry.json`), CAD cross-section (`best_geometry.dxf`), and vector multi-relational graph (`graph.pdf`) showing the complete silica walls of every primary, nested, and interstitial tube/rod along with the GNN nodes and directed edges.

| # | Design Topology | Paper Role / Stage | Nodes `\|V\|` | Directed Edges `\|E\|` | Logged Evals | Valid Unique Evals |
| :-: | :--- | :--- | ---: | ---: | ---: | ---: |
| 01 | `Design_01_Pentagonal_Tripod_Nested` | Seen (Complete) | 22 | 180 | 1,117 | 1,082 |
| 02 | `Design_02_Hexagonal_Twin_Ear_Nested` | Seen (Complete) | 20 | 156 | 1,609 | 1,157 |
| 03 | `Design_03_Hexagonal_Alternating_Single_Twin` | Seen (Complete) | 17 | 120 | 1,356 | 1,151 |
| 04 | `Design_04_Quad_Crown_With_Interstitial_Tubes` | Seen (Complete) | 22 | 192 | 1,993 | 402 |
| 05 | `Design_05_Pentagonal_Twin_Ear_With_Jacket_Rods` | Seen (Complete) | 22 | 190 | 1,720 | 856 |
| 06 | `Design_06_Octagonal_Alternating_Double_Single` | Seen (Complete) | 18 | 160 | 1,427 | 1,087 |
| 07 | `Design_07_Hexagonal_Nested_With_Internal_Wall_Rods` | Seen (Complete) | 26 | 192 | 1,260 | 1,215 |
| 08 | `Design_08_Birefringent_Orthogonal_Hybrid_Quad` | Seen (Complete) | 20 | 172 | 1,554 | 261 |
| 09 | `Design_09_Heptagonal_Nested_With_Rear_Rods` | Seen (Complete) | 23 | 168 | 1,629 | 1,576 |
| 10 | `Design_10_Hexagonal_Trifoliate_With_Interstitial_Rods` | **Held-Out Unseen** (Complete) | 32 | 360 | 1,441 | 1,335 |
| 11 | `Design_11_Chiral_Pinwheel_Pentagonal_Turbine` | Seen (Complete) | 32 | 340 | 1,407 | 1,089 |
| 12 | `Design_12_Bimodal_Hexagonal_Archipelago` | Seen (Complete) | 32 | 372 | 1,383 | 1,260 |
| 13 | `Design_13_External_Cantilever_Quad_Fortress` | **Held-Out Unseen** (Bayesian) | 30 | 320 | 556 | 533 |
| 14 | `Design_14_Triple_Tier_Heptagonal_Cathedral` | Pending at snapshot | 65 | 952 | 0 | 0 |
| 15 | `Design_15_Nested_Twin_In_Nest_Pentagonal_Fractal` | Pending at snapshot | 42 | 530 | 0 | 0 |
| 16 | `Design_16_Birefringent_Elliptical_Core_D2h_Superhybrid` | Pending at snapshot | 24 | 220 | 0 | 0 |
| 17 | `Design_17_Octagonal_Tri_Species_Kagome_Hybrid` | Pending at snapshot | 38 | 440 | 0 | 0 |
| 18 | `Design_18_Quad_Clover_Multi_Chamber_Ring` | Pending at snapshot | 42 | 512 | 0 | 0 |
| 19 | `Design_19_Nonagonal_Alternating_Trident_Rod_Crown` | Pending at snapshot | 32 | 324 | 0 | 0 |
| 20 | `Design_20_Hexagonal_External_Rod_Finned_Double_Crown` | Pending at snapshot | 50 | 708 | 0 | 0 |

---

## 2. FEM Optimization & Eigenvalue Logs (`optimization_logs/`)

Contains the 13 per-design CSV logs (`Design_01` through `Design_13`) corresponding to the paper's dataset snapshot. Each row logs a full-vector FEM evaluation at $\lambda = 1.55\ \mu\text{m}$ from either Stage 1 (Bayesian Optimization) or Stage 2 (Adjoint Refinement), including:
- **Run & solver metadata:** `design_name`, `stage`, `evaluation_id`, `timestamp_utc`, `status`, `elapsed_seconds`, `ndof`, `num_solved_modes`
- **Analytical baselines & shifts:** `core_radius_um`, `inner_radius_um`, `min_glued_contact_um`, `nguess_lp01`, `sigma_lp01_re`, `nguess_lp11`, `sigma_lp11_re`
- **Modal losses & qualification:** `objective`, `cl_fm`, `cl_fm_2`, `cl_hom`, `homer`, `p_core_fm`, `p_core_hom`, `lp01_verified`, `lp11_verified`
- **Complex FEM eigenvalues:** `lp01_{1,2}_neff_{re,im}`, `lp01_{1,2}_lam_{re,im}`, `lp11_{1..4}_neff_{re,im}`, `lp11_{1..4}_cl`, and third-mode `mode3_*` fields where recorded
- **Design parameters:** All continuous geometric parameters defined in the corresponding `designs/<Design>/geometry.json`

---

## 3. Code & Reproducibility (`code/`)

### Installation

Python 3.10+ is recommended. Install the core ML, graph, geometry, and plotting dependencies:

```bash
pip install -r "code/GNN/code/requirements.txt"
```

To run the live closed-loop FEM benchmarks (`Time reduction` and `Warm start comparison` without `--offline-only`), also install `ngsolve`, `netgen-mesher`, and `gmsh`.

### Running the Modules

All scripts automatically resolve `designs/` and `optimization_logs/` relative to the repository root (custom locations can be passed via `ARHCF_DESIGNS_DIR` and `ARHCF_LOGS_DIR`).

1. **Train & evaluate `ARHCFGraphNet` (Leave-Two-Designs-Out + Design-Specific GNNs):**
   ```bash
   cd code/GNN
   python main.py --holdout-designs Design_10 Design_13
   ```
2. **Bayesian & Adjoint optimization convergence analysis:**
   ```bash
   cd code/Convergence
   python main.py --no-drive
   ```
3. **4-way warm-starter comparison (Marcatili, Ray-Cast, Ridge, General GNN):**
   ```bash
   cd "code/Warm start comparison"
   python main.py --offline-only   # Offline evaluation (no NGSolve required)
   python main.py                  # Full closed-loop NGSolve FEM benchmark
   ```
4. **Closed-loop FEM time-reduction benchmark (requires NGSolve/Netgen):**
   ```bash
   cd "code/Time reduction"
   python main.py
   ```

---

## Citation

If you use these AR-HCF designs, FEM eigenvalue logs, or `ARHCFGraphNet` code in your research, please cite our work:

```bibtex
@misc{garcia2026arhcfgnn,
  title  = {Physics-Informed Graph Neural Networks for Modal Analysis of Anti-Resonant Hollow-Core Fibers},
  author = {Garcia, D.},
  year   = {2026},
  url    = {https://github.com/dgarcia2025/GNN-for-AR-HCF-FEM-warmstart}
}
```
