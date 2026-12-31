"""Paired 4-way closed-loop NGSolve FEM benchmark for AR-HCF LP_01 warm starters.

Evaluates `marcatili`, `raycast`, `ridge`, and `gnn` on the exact same newly sampled
feasible geometries of the General GNN's held-out unseen topology (strictly disjoint
from all train, validation, test, and historical simulation logs).

For every geometry:
  1. Meshes and builds the full-vector H(curl) x H1 FE space ONCE using the project's
     exact `DEFAULT_FEM_SETTINGS` (order=2, order_z=3, sparsecholesky, tol=1e-12).
  2. Assembles the global matrices A and B ONCE (since neither depends on the shift).
  3. Runs all four warm starters in a balanced permutation order (cycling through all
     24 permutations of the 4 methods via `sample_id % 24`) to cancel thermal/cache drift.
  4. For each warm starter:
       - Forms S = A - sigma * B and computes `S.Inverse(free, inverse="sparsecholesky")`.
       - Runs paired targeted LP_01 ARPACK (`k=2, ncv=8`) + dual-quadrature qualification.
       - On verification miss, escalates on the same LU factor to `k=3, ncv=20`, and if
         still unresolved, to `k=10, ncv=25` (adaptive pipeline).
  5. Optionally (`include_prod_k3=True`), also records the unmodified production
     Marcatili workflow (`k=3, ncv=20`, plus `k=10, ncv=25` fallback on miss) on the
     same Marcatili LU factor.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
PROJECT_ROOT = WS_ROOT.parent
TR_CODE_DIR = PROJECT_ROOT / "Time reduction" / "code"
FEM_DIR = TR_CODE_DIR / "fem"
GNN_CODE_DIR = PROJECT_ROOT / "GNN" / "code"


def _ensure_paths() -> None:
    for p in (str(FEM_DIR), str(TR_CODE_DIR), str(GNN_CODE_DIR), str(THIS_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


_ensure_paths()

from benchmark_runner import (  # noqa: E402
    DEFAULT_FEM_SETTINGS,
    _atomic_save_df,
    _qualify_modes_in_memory,
    _run_arpack_on_factor,
)
from geometry_sampler import (  # noqa: E402
    load_design_definition,
    sample_unseen_feasible_geometries,
    save_sampled_geometries_csv,
)
from warm_starters import METHOD_ORDER  # noqa: E402

ALL_PERMUTATIONS = list(itertools.permutations(METHOD_ORDER))

_WORKER_SUITE = None
_WORKER_CKPT_PATH = None


def _init_worker(checkpoint_path: str, ridge_artifact_json: str, ngs_threads: int) -> None:
    global _WORKER_SUITE, _WORKER_CKPT_PATH
    for env_key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_key] = str(ngs_threads)
    os.environ["MPLBACKEND"] = "Agg"

    _ensure_paths()
    import ngsolve as ngs
    from warm_starters import WarmStartPredictorSuite

    ngs.SetNumThreads(ngs_threads)
    _WORKER_CKPT_PATH = str(checkpoint_path)
    ridge_artifact = json.loads(ridge_artifact_json)
    _WORKER_SUITE = WarmStartPredictorSuite(
        Path(checkpoint_path),
        ridge_lp01_artifact=ridge_artifact,
        torch_threads=1,
    )


def _run_and_qualify(
    mesh,
    X,
    a,
    b,
    inv,
    fidx: np.ndarray,
    nfree: int,
    sigma: float,
    k0: float,
    nguess: float,
    rc_um: float,
    pml_rad: float,
    center: tuple[float, float],
    settings: dict,
    k_req: int,
    ncv_req: int,
) -> dict:
    ar = _run_arpack_on_factor(
        a=a,
        b=b,
        inv=inv,
        fidx=fidx,
        nfree=nfree,
        ndof=X.ndof,
        sigma=sigma,
        k0=k0,
        nguess=nguess,
        n_modes=k_req,
        ncv=ncv_req,
        tol=settings["tol"],
    )
    if not ar["arpack_converged"]:
        return dict(
            ran=True,
            arpack_converged=False,
            ncalls=int(ar["ncalls"]),
            eig_s=float(ar["eig_s"]),
            refine_s=0.0,
            post_s=0.0,
            max_residual=float("nan"),
            verified=False,
            lp01_count=0,
            neff_lp01_mean=float("nan"),
            cl_fm=float("nan"),
            p_core_fm=float("nan"),
            min_purity=float("nan"),
            families="arpack_no_convergence",
        )
    qual = _qualify_modes_in_memory(
        mesh=mesh,
        X=X,
        neff_phys=ar["neff_phys"],
        lam=ar["lam"],
        vecs_full=ar["vecs_full"],
        residuals=ar["residual"],
        k0=k0,
        rc_um=rc_um,
        pml_rad=pml_rad,
        center=center,
        pml_alpha=settings["pml_alpha"],
        order=settings["order"],
        p_core_threshold=settings["p_core_threshold"],
        residual_tol=settings["residual_tol"],
        n_modes_expected=k_req,
    )
    return dict(
        ran=True,
        arpack_converged=True,
        ncalls=int(ar["ncalls"]),
        eig_s=float(ar["eig_s"]),
        refine_s=float(ar["refine_s"]),
        max_residual=float(ar["max_residual"]),
        **qual,
    )


def _empty_stage(verified: bool = False, neff: float = float("nan"), cl: float = float("nan")) -> dict:
    return dict(
        ran=False,
        arpack_converged=True,
        ncalls=0,
        eig_s=0.0,
        refine_s=0.0,
        post_s=0.0,
        max_residual=float("nan"),
        verified=bool(verified),
        lp01_count=0,
        neff_lp01_mean=float(neff),
        cl_fm=float(cl),
        p_core_fm=float("nan"),
        min_purity=float("nan"),
        families="",
    )


def _solve_one_shift(
    mesh,
    X,
    a,
    b,
    free,
    fidx: np.ndarray,
    nfree: int,
    k0: float,
    rc_um: float,
    pml_rad: float,
    center: tuple[float, float],
    settings: dict,
    nguess: float,
    also_prod_k3: bool = False,
) -> dict:
    """Factor (A - sigma*B) ONCE for `nguess`, run k=2/ncv=8, and escalate on miss."""
    from ngsolve import TaskManager
    from fiber_solve import _release_native_memory

    sigma = -((k0 * float(nguess)) ** 2)
    S = a.mat.CreateMatrix()
    S.AsVector().data = a.mat.AsVector() - sigma * b.mat.AsVector()
    t_f0 = time.perf_counter()
    with TaskManager():
        inv = S.Inverse(free, inverse=settings["inverse"])
    factor_s = time.perf_counter() - t_f0

    common = dict(
        mesh=mesh,
        X=X,
        a=a,
        b=b,
        inv=inv,
        fidx=fidx,
        nfree=nfree,
        sigma=sigma,
        k0=k0,
        nguess=float(nguess),
        rc_um=rc_um,
        pml_rad=pml_rad,
        center=center,
        settings=settings,
    )

    try:
        k2 = _run_and_qualify(**common, k_req=2, ncv_req=8)
        if k2["verified"]:
            fb3 = _empty_stage(verified=True, neff=k2["neff_lp01_mean"], cl=k2["cl_fm"])
            fb10 = _empty_stage(verified=True, neff=k2["neff_lp01_mean"], cl=k2["cl_fm"])
        else:
            fb3 = _run_and_qualify(**common, k_req=3, ncv_req=20)
            if fb3["verified"]:
                fb10 = _empty_stage(verified=True, neff=fb3["neff_lp01_mean"], cl=fb3["cl_fm"])
            else:
                fb10 = _run_and_qualify(**common, k_req=10, ncv_req=25)

        prod_k3 = None
        prod_fb10 = None
        if also_prod_k3:
            if fb3["ran"]:
                prod_k3 = fb3
                prod_fb10 = fb10
            else:
                prod_k3 = _run_and_qualify(**common, k_req=3, ncv_req=20)
                if prod_k3["verified"]:
                    prod_fb10 = _empty_stage(
                        verified=True, neff=prod_k3["neff_lp01_mean"], cl=prod_k3["cl_fm"]
                    )
                else:
                    prod_fb10 = _run_and_qualify(**common, k_req=10, ncv_req=25)
    finally:
        del inv, S
        _release_native_memory()

    return dict(
        nguess=float(nguess),
        sigma=float(sigma),
        factor_s=float(factor_s),
        k2=k2,
        fb3=fb3,
        fb10=fb10,
        prod_k3=prod_k3,
        prod_fb10=prod_fb10,
    )


def evaluate_one_geometry_task(task: dict) -> dict:
    """Benchmark all 4 warm starters paired on one newly sampled unseen-design geometry."""
    _ensure_paths()
    import ngsolve as ngs
    from ngsolve import BilinearForm, TaskManager, curl, dx, grad
    import geometry_builder as geometry
    from fiber_mesh import make_mesh
    from fiber_solve import MAT_PML, _release_native_memory, build_space, epsilon_cf, load_meta

    global _WORKER_SUITE
    sample = task["sample"]
    definition = task["definition"]
    settings = task["settings"]
    include_prod_k3 = bool(task["include_prod_k3"])
    sample_id = int(sample["sample_id"])
    params = dict(sample["parameters"])
    wl_um = float(settings["wavelength_um"])
    k0 = 2.0 * math.pi / wl_um

    try:
        if _WORKER_SUITE is None:
            from warm_starters import WarmStartPredictorSuite

            _WORKER_SUITE = WarmStartPredictorSuite(
                Path(task["checkpoint_path"]),
                ridge_lp01_artifact=json.loads(task["ridge_artifact_json"]),
                torch_threads=1,
            )

        _WORKER_SUITE.warmup(definition, params, wl_um=wl_um)
        preds = _WORKER_SUITE.predict_all(definition, params, wl_um=wl_um)

        geometry.configure(definition)
        with tempfile.TemporaryDirectory(prefix=f"arhcf_ws_{sample_id:03d}_") as tmpdir:
            tmp_p = Path(tmpdir)
            t_mesh0 = time.perf_counter()
            dxf = geometry.build_geometry(output_dir=str(tmp_p), write_aux=False, **params)
            rc_um = float(geometry.core_radius(params))
            layout = geometry.resolved_layout(params)
            meta_p = make_mesh(
                str(dxf),
                str(tmp_p / "fem"),
                tri_hmax=settings["tri_hmax"],
                tri_hnarrow=settings["tri_hnarrow"],
                pml_hmax=settings["pml_hmax"],
                hmin=settings["hmin"],
                classify_mode="parity",
                pml_mapped=True,
                preview=False,
                probe_offset=min(1.0, (layout["r_silica"] - layout["inner_radius"]) / 2.0),
            )
            meta, _ = load_meta(meta_p)
            mesh = ngs.Mesh(meta["files"]["vol"])
            X = build_space(mesh, settings["order"], settings["order_z"])
            t_mesh = time.perf_counter() - t_mesh0

            ndof = int(X.ndof)
            n_elements = int(mesh.ne)
            if settings.get("maximum_dofs") and ndof > int(settings["maximum_dofs"]):
                del X, mesh
                _release_native_memory()
                return dict(
                    design_name=sample["design_name"],
                    sample_id=sample_id,
                    status="resource_limit",
                    ndof=ndof,
                    n_elements=n_elements,
                    core_radius_um=rc_um,
                    mesh_s=float(t_mesh),
                    error=f"ndof={ndof} exceeds maximum_dofs={settings['maximum_dofs']}",
                )

            cx, cy = float(meta["center"][0]), float(meta["center"][1])
            pml_rad = float(meta["r_silica"])
            mesh.SetPML(
                ngs.pml.Radial(origin=(cx, cy), rad=pml_rad, alpha=1j * settings["pml_alpha"]),
                MAT_PML,
            )
            Rb_um = (
                settings["cir_cm"] * 1e4 / (2.0 * math.pi)
                if settings["cir_cm"] and settings["cir_cm"] > 0
                else 0.0
            )
            eps = epsilon_cf(mesh, wl_um, Rb_um, settings["pml_material"])

            (E, ez), (F, fz) = X.TnT()
            a = BilinearForm(X)
            a += (curl(E) * curl(F) - k0 ** 2 * eps * E * F) * dx
            b = BilinearForm(X)
            b += ((E + grad(ez)) * (F + grad(fz)) - k0 ** 2 * eps * ez * fz) * dx
            t_asm0 = time.perf_counter()
            with TaskManager():
                a.Assemble()
                b.Assemble()
            assembly_s = time.perf_counter() - t_asm0

            free = X.FreeDofs()
            fidx = np.flatnonzero(np.array(list(free), dtype=bool))
            nfree = len(fidx)

            run_order = ALL_PERMUTATIONS[sample_id % len(ALL_PERMUTATIONS)]
            bundles: dict[str, dict] = {}
            for m in run_order:
                bundles[m] = _solve_one_shift(
                    mesh=mesh,
                    X=X,
                    a=a,
                    b=b,
                    free=free,
                    fidx=fidx,
                    nfree=nfree,
                    k0=k0,
                    rc_um=rc_um,
                    pml_rad=pml_rad,
                    center=(cx, cy),
                    settings=settings,
                    nguess=preds[m]["nguess"],
                    also_prod_k3=(include_prod_k3 and m == "marcatili"),
                )

            del a, b, X, mesh
            _release_native_memory()

        # Reference LP_01 ground truth (prefer verified production k=3, then verified k=2, then verified fallback)
        ref_neff = float("nan")
        ref_cl = float("nan")
        ref_source = ""
        ref_candidates: list[tuple[str, dict]] = []
        if include_prod_k3 and bundles["marcatili"]["prod_k3"] is not None:
            ref_candidates.append(("marcatili_prod_k3", bundles["marcatili"]["prod_k3"]))
        for m in ("gnn", "ridge", "raycast", "marcatili"):
            ref_candidates.append((f"{m}_k2", bundles[m]["k2"]))
        for m in ("gnn", "ridge", "raycast", "marcatili"):
            ref_candidates.append((f"{m}_fb3", bundles[m]["fb3"]))
            ref_candidates.append((f"{m}_fb10", bundles[m]["fb10"]))
        if include_prod_k3 and bundles["marcatili"]["prod_fb10"] is not None:
            ref_candidates.append(("marcatili_prod_fb10", bundles["marcatili"]["prod_fb10"]))

        for src_name, st in ref_candidates:
            if st["verified"] and math.isfinite(st["neff_lp01_mean"]) and math.isfinite(st["cl_fm"]):
                ref_neff = float(st["neff_lp01_mean"])
                ref_cl = float(st["cl_fm"])
                ref_source = src_name
                break

        row = dict(
            design_name=sample["design_name"],
            sample_id=sample_id,
            status="ok",
            run_order="->".join(run_order),
            ndof=ndof,
            n_elements=n_elements,
            core_radius_um=rc_um,
            r_hm3_um=float(preds["raycast"]["r_hm3_um"]),
            ridge_corr_lp01=float(preds["ridge"]["ridge_corr"]),
            min_norm_dist_to_history=float(sample["min_norm_dist_to_history"]),
            mesh_s=float(t_mesh),
            assembly_s=float(assembly_s),
            ref_true_neff_lp01=ref_neff,
            ref_true_cl_fm=ref_cl,
            ref_source=ref_source,
        )

        for m in METHOD_ORDER:
            bm = bundles[m]
            pm = preds[m]
            k2 = bm["k2"]
            fb3 = bm["fb3"]
            fb10 = bm["fb10"]
            ng = float(bm["nguess"])
            pred_s = float(pm["pred_s"])
            fac_s = float(bm["factor_s"])

            signed_err = (ng - ref_neff) if math.isfinite(ref_neff) else float("nan")
            abs_err = abs(signed_err) if math.isfinite(signed_err) else float("nan")

            k2_solve_s = pred_s + assembly_s + fac_s + k2["eig_s"] + k2["refine_s"] + k2["post_s"]
            fb3_extra_s = (fb3["eig_s"] + fb3["refine_s"] + fb3["post_s"]) if fb3["ran"] else 0.0
            fb10_extra_s = (fb10["eig_s"] + fb10["refine_s"] + fb10["post_s"]) if fb10["ran"] else 0.0
            ad_ncalls = k2["ncalls"] + (fb3["ncalls"] if fb3["ran"] else 0) + (fb10["ncalls"] if fb10["ran"] else 0)
            ad_eig_s = k2["eig_s"] + (fb3["eig_s"] if fb3["ran"] else 0.0) + (fb10["eig_s"] if fb10["ran"] else 0.0)
            ad_solve_s = k2_solve_s + fb3_extra_s + fb10_extra_s

            if k2["verified"]:
                ad_ver, ad_neff, ad_cl, ad_stage = True, k2["neff_lp01_mean"], k2["cl_fm"], "k2"
            elif fb3["verified"]:
                ad_ver, ad_neff, ad_cl, ad_stage = True, fb3["neff_lp01_mean"], fb3["cl_fm"], "fb3"
            elif fb10["verified"]:
                ad_ver, ad_neff, ad_cl, ad_stage = True, fb10["neff_lp01_mean"], fb10["cl_fm"], "fb10"
            else:
                ad_ver, ad_neff, ad_cl, ad_stage = False, float("nan"), float("nan"), "failed"

            neff_diff = (
                abs(ad_neff - ref_neff) if (ad_ver and math.isfinite(ref_neff)) else float("nan")
            )
            cl_rel_diff = (
                abs(ad_cl - ref_cl) / max(ref_cl, 1e-12)
                if (ad_ver and math.isfinite(ref_cl))
                else float("nan")
            )

            row.update(
                {
                    f"{m}_nguess": ng,
                    f"{m}_pred_s": pred_s,
                    f"{m}_factor_s": fac_s,
                    f"{m}_neff_err": abs_err,
                    f"{m}_neff_signed_err": signed_err,
                    f"{m}_k2_converged": bool(k2["arpack_converged"]),
                    f"{m}_k2_ncalls": int(k2["ncalls"]),
                    f"{m}_k2_eig_s": float(k2["eig_s"]),
                    f"{m}_k2_refine_s": float(k2["refine_s"]),
                    f"{m}_k2_post_s": float(k2["post_s"]),
                    f"{m}_k2_solve_s": float(k2_solve_s),
                    f"{m}_k2_total_s": float(t_mesh + k2_solve_s),
                    f"{m}_k2_verified": bool(k2["verified"]),
                    f"{m}_k2_lp01_count": int(k2["lp01_count"]),
                    f"{m}_k2_neff_lp01": float(k2["neff_lp01_mean"]),
                    f"{m}_k2_cl_fm": float(k2["cl_fm"]),
                    f"{m}_k2_max_res": float(k2["max_residual"]),
                    f"{m}_k2_families": str(k2["families"]),
                    f"{m}_fb3_ran": bool(fb3["ran"]),
                    f"{m}_fb3_ncalls": int(fb3["ncalls"]),
                    f"{m}_fb3_eig_s": float(fb3["eig_s"]),
                    f"{m}_fb3_verified": bool(fb3["verified"]),
                    f"{m}_fb10_ran": bool(fb10["ran"]),
                    f"{m}_fb10_ncalls": int(fb10["ncalls"]),
                    f"{m}_fb10_eig_s": float(fb10["eig_s"]),
                    f"{m}_fb10_verified": bool(fb10["verified"]),
                    f"{m}_fb_extra_s": float(fb3_extra_s + fb10_extra_s),
                    f"{m}_adaptive_ncalls": int(ad_ncalls),
                    f"{m}_adaptive_eig_s": float(ad_eig_s),
                    f"{m}_adaptive_solve_s": float(ad_solve_s),
                    f"{m}_adaptive_total_s": float(t_mesh + ad_solve_s),
                    f"{m}_adaptive_verified": bool(ad_ver),
                    f"{m}_adaptive_stage": ad_stage,
                    f"{m}_neff_agree_vs_ref": float(neff_diff),
                    f"{m}_cl_rel_agree_vs_ref": float(cl_rel_diff),
                }
            )

        if include_prod_k3 and bundles["marcatili"]["prod_k3"] is not None:
            mb = bundles["marcatili"]
            pk3 = mb["prod_k3"]
            pfb10 = mb["prod_fb10"]
            p_pred_s = float(preds["marcatili"]["pred_s"])
            p_fac_s = float(mb["factor_s"])
            pk3_solve_s = p_pred_s + assembly_s + p_fac_s + pk3["eig_s"] + pk3["refine_s"] + pk3["post_s"]
            pfb10_extra_s = (
                pfb10["eig_s"] + pfb10["refine_s"] + pfb10["post_s"]
                if (pfb10 is not None and pfb10["ran"])
                else 0.0
            )
            pad_solve_s = pk3_solve_s + pfb10_extra_s
            row.update(
                prod_k3_ncalls=int(pk3["ncalls"]),
                prod_k3_eig_s=float(pk3["eig_s"]),
                prod_k3_refine_s=float(pk3["refine_s"]),
                prod_k3_post_s=float(pk3["post_s"]),
                prod_k3_solve_s=float(pk3_solve_s),
                prod_k3_total_s=float(t_mesh + pk3_solve_s),
                prod_k3_verified=bool(pk3["verified"]),
                prod_fb10_ran=bool(pfb10 is not None and pfb10["ran"]),
                prod_fb10_extra_s=float(pfb10_extra_s),
                prod_adaptive_solve_s=float(pad_solve_s),
                prod_adaptive_total_s=float(t_mesh + pad_solve_s),
                prod_adaptive_verified=bool(pk3["verified"] or (pfb10 is not None and pfb10["verified"])),
            )

        row["parameters_json"] = json.dumps(params, sort_keys=True)
        row["error"] = ""
        return row
    except BaseException as exc:
        gc.collect()
        return dict(
            design_name=sample["design_name"],
            sample_id=sample_id,
            status="error",
            error=f"{type(exc).__name__}: {exc} | {traceback.format_exc().splitlines()[-1]}",
        )


def _log_progress(row: dict, ok_count: int, ok_start: int, target: int, elapsed_s: float) -> None:
    sid = int(row["sample_id"])
    st = row.get("status")
    if st == "ok":
        parts = []
        for m in METHOD_ORDER:
            # Labels: M=Marcatili, R=Ray-Cast, L=Ridge, G=GNN
            code = {"marcatili": "M", "raycast": "R", "ridge": "L", "gnn": "G"}[m]
            v = "T" if row[f"{m}_k2_verified"] else "F"
            parts.append(f"{code}:{int(row[f'{m}_k2_ncalls']):2d}({row[f'{m}_k2_eig_s']:4.1f}s,{v})")
        done_this_run = max(1, ok_count - ok_start)
        rate = done_this_run / max(elapsed_s, 1e-6)
        eta_min = (target - ok_count) / max(rate, 1e-9) / 60.0 if ok_count < target else 0.0
        print(
            f"  [WS | {ok_count:3d}/{target} | #{sid:03d} | {elapsed_s/60.0:5.1f}m | ETA {eta_min:4.1f}m] "
            f"ndof={int(row['ndof']):7d} | " + " ".join(parts),
            flush=True,
        )
    else:
        print(
            f"  [WS | {ok_count:3d}/{target} | #{sid:03d} | {elapsed_s/60.0:5.1f}m] "
            f"status={st} | {row.get('error', '')}",
            flush=True,
        )


def run_warm_start_fem_benchmark(
    design_name: str,
    checkpoint_path: Path,
    ridge_lp01_artifact: dict,
    samples_csv: Path,
    results_csv: Path,
    initial_samples: list[dict],
    target_ok_count: int = 160,
    workers: int = 6,
    ngs_threads: int = 6,
    seed: int = 20261217,
    include_prod_k3: bool = True,
    settings: dict | None = None,
    resume: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Execute the 4-way paired FEM benchmark until `target_ok_count` valid geometries finish."""
    cfg = {**DEFAULT_FEM_SETTINGS, **(settings or {})}
    definition, _ = load_design_definition(design_name)
    ridge_json = json.dumps(ridge_lp01_artifact)
    results_csv = Path(results_csv)

    completed_rows: list[dict] = []
    done_ids: set[int] = set()
    if resume and results_csv.is_file() and results_csv.stat().st_size > 0:
        prev_df = pd.read_csv(results_csv)
        completed_rows = prev_df.to_dict(orient="records")
        done_ids = {int(r["sample_id"]) for r in completed_rows}
        ok_so_far = sum(1 for r in completed_rows if r.get("status") == "ok")
        if verbose:
            print(
                f"  [Resume] Loaded {len(completed_rows)} cached rows "
                f"({ok_so_far}/{target_ok_count} completed 'ok').",
                flush=True,
            )
        if ok_so_far >= target_ok_count:
            return prev_df.sort_values("sample_id").reset_index(drop=True)
    elif not resume and results_csv.is_file():
        results_csv.unlink(missing_ok=True)

    samples = list(initial_samples)
    ok_count = sum(1 for r in completed_rows if r.get("status") == "ok")
    ok_start = ok_count
    t_start = time.perf_counter()
    batch_round = 0

    def _run_pool_on_pending(pending: list[dict]) -> None:
        nonlocal ok_count
        if not pending or ok_count >= target_ok_count:
            return
        needed = target_ok_count - ok_count
        if workers <= 1:
            _init_worker(str(checkpoint_path), ridge_json, ngs_threads)
            for s in pending:
                if ok_count >= target_ok_count:
                    break
                row = evaluate_one_geometry_task(
                    dict(
                        definition=definition,
                        sample=s,
                        checkpoint_path=str(checkpoint_path),
                        ridge_artifact_json=ridge_json,
                        settings=cfg,
                        include_prod_k3=include_prod_k3,
                    )
                )
                completed_rows.append(row)
                done_ids.add(int(row["sample_id"]))
                if row.get("status") == "ok":
                    ok_count += 1
                _atomic_save_df(
                    pd.DataFrame(completed_rows).sort_values("sample_id").reset_index(drop=True),
                    results_csv,
                )
                if verbose:
                    _log_progress(row, ok_count, ok_start, target_ok_count, time.perf_counter() - t_start)
        else:
            pending_iter = iter(pending)
            in_flight = {}
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(str(checkpoint_path), ridge_json, ngs_threads),
            ) as pool:
                for _ in range(min(workers, needed)):
                    s = next(pending_iter, None)
                    if s is None:
                        break
                    fut = pool.submit(
                        evaluate_one_geometry_task,
                        dict(
                            definition=definition,
                            sample=s,
                            checkpoint_path=str(checkpoint_path),
                            ridge_artifact_json=ridge_json,
                            settings=cfg,
                            include_prod_k3=include_prod_k3,
                        ),
                    )
                    in_flight[fut] = int(s["sample_id"])

                while in_flight:
                    done_fut = next(as_completed(list(in_flight.keys())))
                    in_flight.pop(done_fut)
                    row = done_fut.result()
                    completed_rows.append(row)
                    done_ids.add(int(row["sample_id"]))
                    if row.get("status") == "ok":
                        ok_count += 1
                    _atomic_save_df(
                        pd.DataFrame(completed_rows).sort_values("sample_id").reset_index(drop=True),
                        results_csv,
                    )
                    if verbose:
                        _log_progress(row, ok_count, ok_start, target_ok_count, time.perf_counter() - t_start)

                    if ok_count + len(in_flight) < target_ok_count:
                        s_next = next(pending_iter, None)
                        if s_next is not None:
                            fut = pool.submit(
                                evaluate_one_geometry_task,
                                dict(
                                    definition=definition,
                                    sample=s_next,
                                    checkpoint_path=str(checkpoint_path),
                                    ridge_artifact_json=ridge_json,
                                    settings=cfg,
                                    include_prod_k3=include_prod_k3,
                                ),
                            )
                            in_flight[fut] = int(s_next["sample_id"])

    while ok_count < target_ok_count:
        pending = [s for s in samples if int(s["sample_id"]) not in done_ids]
        if not pending:
            batch_round += 1
            if batch_round > 6:
                if verbose:
                    print(
                        f"  [WARN] Stopped after {batch_round - 1} sample-pool extensions "
                        f"with {ok_count}/{target_ok_count} 'ok' geometries.",
                        flush=True,
                    )
                break
            extra_target = max(len(samples) + 80, int(round(len(samples) * 1.45)))
            if verbose:
                print(
                    f"  [Sampler] Extending unseen feasible sample pool from {len(samples)} -> {extra_target} "
                    f"(have {ok_count}/{target_ok_count} 'ok')...",
                    flush=True,
                )
            _, new_samples, _ = sample_unseen_feasible_geometries(
                design_name=design_name,
                n_samples=extra_target,
                seed=seed,
                max_attempts=max(800000, extra_target * 2500),
            )
            samples = new_samples
            save_sampled_geometries_csv(samples, samples_csv)
            pending = [s for s in samples if int(s["sample_id"]) not in done_ids]
            if not pending:
                break
        _run_pool_on_pending(pending)

    df_final = pd.DataFrame(completed_rows).sort_values("sample_id").reset_index(drop=True)
    _atomic_save_df(df_final, results_csv)
    return df_final
