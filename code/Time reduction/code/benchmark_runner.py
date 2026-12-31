"""Paired Normal (Marcatili capillary) vs. GNN-warm-start FEM modal benchmark engine.

Runs identical full-vector H(curl) x H1 NGSolve + ARPACK shift-and-invert modal solves
on brand-new unseen AR-HCF geometries using exact production optimization settings:
  - Polynomial order: order=2, order_z=3
  - Mesh parameters: tri_hmax=1.0, tri_hnarrow=4.0, pml_hmax=0.6, hmin=0.05
  - Radial PML: pml_alpha=2.0, pml_material="silica", cir=100.0 cm
  - Eigensolver: sparsecholesky + ARPACK shift-and-invert (`tol=1e-12`, deterministic `v0`)
  - Qualification: full Poynting core power (`P_core >= 0.40`), residual <= 1e-7,
    and dual-quadrature complex-vector Bessel LP subspace identification (`annotate_modes`).

For EVERY geometry, evaluates BOTH:
  1. Production Drop-In (`k=3, ncv=20`, unmodified `evaluate_geometry.py` parameters):
       Normal (Marcatili) vs. GNN shift
  2. Targeted LP01 Krylov (`k=2, ncv=8`, unlocking GNN shift accuracy without the
     hardcoded `ncv=20` floor or the unwanted 3rd LP11/cladding guard mode):
       Normal (Marcatili) vs. GNN shift
  3. Adaptive Fallback (`k=10, ncv=25` on the same LU factor whenever `k=3` misses LP01):
       Measures extra time-to-solution when an initial guess lands on cladding modes.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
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
FEM_DIR = THIS_DIR / "fem"
PROJECT_ROOT = THIS_DIR.parents[1]

DEFAULT_FEM_SETTINGS = dict(
    wavelength_um=1.55,
    order=2,
    order_z=3,
    tri_hmax=1.0,
    tri_hnarrow=4.0,
    pml_hmax=0.6,
    hmin=0.05,
    pml_alpha=2.0,
    pml_material="silica",
    cir_cm=100.0,
    inverse="sparsecholesky",
    tol=1e-12,
    residual_tol=1e-7,
    p_core_threshold=0.40,
    maximum_dofs=1700000,
    U01_normal=2.405,  # Exact constant used in `fiber_solve.run`
)

# Worker-local cached GNN predictor (avoid reloading PyTorch checkpoint per geometry)
_WORKER_PREDICTOR = None
_WORKER_CKPT_PATH = None


def _ensure_paths():
    for p in (str(FEM_DIR), str(THIS_DIR), str(PROJECT_ROOT / "GNN" / "code")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _init_worker(checkpoint_path: str, ngs_threads: int):
    global _WORKER_PREDICTOR, _WORKER_CKPT_PATH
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
    from gnn_predictor import GNNWarmStartPredictor

    ngs.SetNumThreads(ngs_threads)
    _WORKER_CKPT_PATH = str(checkpoint_path)
    _WORKER_PREDICTOR = GNNWarmStartPredictor(Path(checkpoint_path), torch_threads=1)


def _qualify_modes_in_memory(
    mesh,
    X,
    neff_phys: np.ndarray,
    lam: np.ndarray,
    vecs_full: np.ndarray,
    residuals: np.ndarray,
    k0: float,
    rc_um: float,
    pml_rad: float,
    center: tuple[float, float],
    pml_alpha: float,
    order: int,
    p_core_threshold: float,
    residual_tol: float,
    n_modes_expected: int,
) -> dict:
    """Compute physical core power (P_core), confinement loss, and LP Bessel qualification."""
    import ngsolve as ngs
    from ngsolve import Conj, GridFunction, IfPos, Integrate, TaskManager, grad, sqrt, x, y
    from fiber_solve import MAT_PML
    from lp01_objective import physical, select_modes
    from mode_identification import IDENTIFICATION_VERSION, annotate_modes

    t_post0 = time.perf_counter()
    mesh.UnSetPML(MAT_PML)
    try:
        mask = IfPos(rc_um - sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2), 1.0, 0.0)
        gf = GridFunction(X)
        region = mesh.Materials("air|silica")
        int_order = 2 * order + 2

        rows = []
        for i, ne in enumerate(neff_phys):
            gf.vec.FV().NumPy()[:] = vecs_full[i]
            et, ez = gf.components
            field = et + grad(ez)
            power = (
                complex(np.conj(ne)) * (et[0] * Conj(field[0]) + et[1] * Conj(field[1]))
            ).real
            with TaskManager():
                total = float(Integrate(power, mesh, definedon=region, order=int_order))
                core = float(Integrate(power * mask, mesh, definedon=region, order=int_order))
            pcore = core / total if total > 0.0 and math.isfinite(total) else None
            loss_db_km = 20.0 / math.log(10.0) * k0 * float(ne.imag) * 1e9
            rows.append(
                dict(
                    mode=i + 1,
                    re=float(ne.real),
                    im=float(-ne.imag),
                    lam_re=float(lam[i].real),
                    lam_im=float(lam[i].imag),
                    CL=float(loss_db_km),
                    pcore=pcore,
                    residual=float(residuals[i]),
                )
            )

        annotate_modes(
            rows,
            mesh,
            X,
            vecs_full,
            rc_um,
            center=center,
            settings=None,
            p_core_threshold=p_core_threshold,
            residual_tol=residual_tol,
        )
    finally:
        mesh.SetPML(
            ngs.pml.Radial(origin=center, rad=pml_rad, alpha=1j * pml_alpha),
            MAT_PML,
        )

    post_s = time.perf_counter() - t_post0

    # Strict qualification matching `lp01_objective.select_modes`
    if n_modes_expected == 3:
        selected = select_modes(
            rows,
            p_core_threshold=p_core_threshold,
            residual_tol=residual_tol,
            allow_cladding_hom=False,
        )
        verified = selected is not None
    else:
        candidates = [r for r in rows if physical(r, p_core_threshold, residual_tol)]
        fm = [r for r in candidates if r.get("lp", {}).get("family") == "LP01"]
        qualified_pair = (
            len(fm) == 2
            and all(
                r["lp"].get("method") == IDENTIFICATION_VERSION
                and all(r["lp"].get(k) for k in ("qualified", "sampling_stable", "family_complete"))
                for r in fm
            )
            and not any(
                r not in fm and r.get("lp", {}).get("scores", {}).get("LP01", 0.0) >= 0.20
                for r in candidates
            )
        )
        if qualified_pair:
            fm.sort(key=lambda r: r["CL"])
            selected = dict(
                cl_fm=fm[0]["CL"],
                cl_fm_2=fm[1]["CL"],
                p_core_fm=fm[0]["pcore"],
                p_core_fm_2=fm[1]["pcore"],
                neff_fm=fm[0]["re"],
                neff_fm_2=fm[1]["re"],
                lp01_min_purity=min(r["lp"]["purity"] for r in fm),
            )
            verified = True
        else:
            selected = None
            verified = False

    fams = [str(r.get("lp", {}).get("family", "unresolved")) for r in rows]
    lp01_found_count = sum(
        1
        for r in rows
        if physical(r, p_core_threshold, residual_tol) and r.get("lp", {}).get("family") == "LP01"
    )
    if selected is not None:
        neff_mean = 0.5 * (float(selected["neff_fm"]) + float(selected["neff_fm_2"]))
        return dict(
            verified=True,
            lp01_count=lp01_found_count,
            neff_fm_1=float(selected["neff_fm"]),
            neff_fm_2=float(selected["neff_fm_2"]),
            neff_lp01_mean=neff_mean,
            cl_fm=float(selected["cl_fm"]),
            cl_fm_2=float(selected["cl_fm_2"]),
            p_core_fm=float(selected["p_core_fm"]),
            min_purity=float(selected["lp01_min_purity"]),
            families=",".join(fams),
            post_s=float(post_s),
        )

    return dict(
        verified=False,
        lp01_count=lp01_found_count,
        neff_fm_1=float("nan"),
        neff_fm_2=float("nan"),
        neff_lp01_mean=float("nan"),
        cl_fm=float("nan"),
        cl_fm_2=float("nan"),
        p_core_fm=float("nan"),
        min_purity=float("nan"),
        families=",".join(fams),
        post_s=float(post_s),
    )


def _run_arpack_on_factor(
    a,
    b,
    inv,
    fidx: np.ndarray,
    nfree: int,
    ndof: int,
    sigma: float,
    k0: float,
    nguess: float,
    n_modes: int,
    ncv: int,
    tol: float,
    rayleigh_refine: bool = True,
) -> dict:
    """Exact shift-and-invert ARPACK solve & compensated Rayleigh refinement from `fiber_solve.py`."""
    from ngsolve import TaskManager
    import scipy.sparse.linalg as sla

    u = a.mat.CreateColVector()
    w = a.mat.CreateColVector()
    z = a.mat.CreateColVector()
    U = u.FV().NumPy()
    Z = z.FV().NumPy()
    ncalls = [0]

    def op(vec):
        U[:] = 0
        U[fidx] = vec.ravel()
        w.data = b.mat * u
        z.data = inv * w
        ncalls[0] += 1
        return Z[fidx].copy()

    OP = sla.LinearOperator((nfree, nfree), matvec=op, dtype=complex)
    krylov = min(nfree, int(ncv))
    rng = np.random.default_rng(0)

    t_eig0 = time.perf_counter()
    try:
        with TaskManager():
            nu, vecs = sla.eigs(
                OP,
                k=n_modes,
                which="LM",
                tol=tol,
                ncv=krylov,
                v0=rng.standard_normal(nfree) + 1j * rng.standard_normal(nfree),
            )
    except sla.ArpackNoConvergence as ex:
        t_eig = time.perf_counter() - t_eig0
        return dict(
            arpack_converged=False,
            ncalls=int(ncalls[0]),
            eig_s=float(t_eig),
            refine_s=0.0,
            error=f"ArpackNoConvergence ({len(ex.eigenvalues)}/{n_modes})",
        )
    t_eig = time.perf_counter() - t_eig0

    t_ref0 = time.perf_counter()
    lam = sigma + 1.0 / nu
    for j in range(vecs.shape[1]):
        pivot = vecs[np.argmax(np.abs(vecs[:, j])), j]
        vecs[:, j] *= np.exp(-1j * np.angle(pivot))
        if rayleigh_refine:
            U[:] = 0
            U[fidx] = vecs[:, j]
            with TaskManager():
                w.data = a.mat * u
                z.data = b.mat * u
            vector = U[fidx]
            av, bv = w.FV().NumPy()[fidx], Z[fidx]

            def compensated_dot(left, right):
                products = left * right
                return complex(math.fsum(products.real), math.fsum(products.imag))

            center = float(lam[j].real)
            denominator = compensated_dot(vector, bv)
            if abs(denominator) <= 1e-14 * np.linalg.norm(vector) * np.linalg.norm(bv):
                continue
            correction = compensated_dot(vector, av - center * bv) / denominator
            candidate = center + correction
            if np.isfinite(candidate) and np.linalg.norm(
                av - candidate * bv
            ) <= 1.01 * np.linalg.norm(av - lam[j] * bv) + 1e-25:
                lam[j] = candidate

    beta = np.sqrt(-lam + 0j)
    beta = np.where(beta.real < 0, -beta, beta)
    neff_phys = beta / k0
    neff = np.conj(neff_phys)
    order = np.argsort(np.abs(neff - nguess))
    neff, neff_phys, lam = neff[order], neff_phys[order], lam[order]
    vecs = vecs[:, order]

    full = np.zeros((len(order), ndof), dtype=complex)
    full[:, fidx] = vecs.T
    res = np.zeros(len(order))
    for i in range(len(order)):
        U[:] = full[i]
        w.data = a.mat * u
        z.data = b.mat * u
        Ax, Bx = w.FV().NumPy()[fidx], Z[fidx]
        res[i] = np.linalg.norm(Ax - lam[i] * Bx) / max(np.linalg.norm(Ax), 1e-300)
    t_ref = time.perf_counter() - t_ref0

    del OP, op, U, Z, u, w, z, vecs
    return dict(
        arpack_converged=True,
        ncalls=int(ncalls[0]),
        eig_s=float(t_eig),
        refine_s=float(t_ref),
        lam=lam,
        neff=neff,
        neff_phys=neff_phys,
        vecs_full=full,
        residual=res,
        max_residual=float(np.max(res)),
    )


def _solve_shift_bundle(
    mesh,
    X,
    wl_um: float,
    rc_um: float,
    Rb_um: float,
    pml_rad: float,
    center: tuple[float, float],
    settings: dict,
    shift_override: float | None,
    run_fallback_if_k3_fails: bool = True,
) -> dict:
    """Assemble A, B, factor (A - sigma*B) ONCE for `shift_override`, then run k=3/ncv=20 & k=2/ncv=8."""
    from ngsolve import BilinearForm, TaskManager, curl, dx, grad
    from fiber_solve import _release_native_memory, epsilon_cf

    k0 = 2.0 * math.pi / wl_um
    if shift_override is None:
        guess_sq = 1.0 - settings["U01_normal"] ** 2 / (k0 ** 2 * rc_um ** 2)
        nguess = math.sqrt(guess_sq)
    else:
        nguess = float(shift_override)
    sigma = -((k0 * nguess) ** 2)
    eps = epsilon_cf(mesh, wl_um, Rb_um, settings["pml_material"])

    (E, ez), (F, fz) = X.TnT()
    a = BilinearForm(X)
    a += (curl(E) * curl(F) - k0 ** 2 * eps * E * F) * dx
    b = BilinearForm(X)
    b += ((E + grad(ez)) * (F + grad(fz)) - k0 ** 2 * eps * ez * fz) * dx

    t0 = time.perf_counter()
    with TaskManager():
        a.Assemble()
        b.Assemble()
    S = a.mat.CreateMatrix()
    S.AsVector().data = a.mat.AsVector() - sigma * b.mat.AsVector()
    free = X.FreeDofs()
    t1 = time.perf_counter()
    with TaskManager():
        inv = S.Inverse(free, inverse=settings["inverse"])
    t2 = time.perf_counter()

    assembly_s = t1 - t0
    factor_s = t2 - t1
    fidx = np.flatnonzero(np.array(list(free), dtype=bool))
    nfree = len(fidx)

    out = dict(
        nguess=float(nguess),
        sigma=float(sigma),
        assembly_s=float(assembly_s),
        factor_s=float(factor_s),
    )

    try:
        for tag, k_req, ncv_req in (("k3", 3, 20), ("k2", 2, 8)):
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
                out[tag] = dict(
                    arpack_converged=False,
                    ncalls=ar["ncalls"],
                    eig_s=ar["eig_s"],
                    refine_s=0.0,
                    post_s=0.0,
                    max_residual=float("nan"),
                    verified=False,
                    lp01_count=0,
                    neff_fm_1=float("nan"),
                    neff_fm_2=float("nan"),
                    neff_lp01_mean=float("nan"),
                    cl_fm=float("nan"),
                    cl_fm_2=float("nan"),
                    p_core_fm=float("nan"),
                    min_purity=float("nan"),
                    families="arpack_no_convergence",
                )
                continue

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
            out[tag] = dict(
                arpack_converged=True,
                ncalls=ar["ncalls"],
                eig_s=ar["eig_s"],
                refine_s=ar["refine_s"],
                max_residual=ar["max_residual"],
                **qual,
            )
            del ar

        # If k=3 failed to verify LP01, measure fallback escalation (k=10, ncv=25) on the same LU factor
        if run_fallback_if_k3_fails and not out["k3"]["verified"]:
            ar_fb = _run_arpack_on_factor(
                a=a,
                b=b,
                inv=inv,
                fidx=fidx,
                nfree=nfree,
                ndof=X.ndof,
                sigma=sigma,
                k0=k0,
                nguess=nguess,
                n_modes=10,
                ncv=25,
                tol=settings["tol"],
            )
            if ar_fb["arpack_converged"]:
                qual_fb = _qualify_modes_in_memory(
                    mesh=mesh,
                    X=X,
                    neff_phys=ar_fb["neff_phys"],
                    lam=ar_fb["lam"],
                    vecs_full=ar_fb["vecs_full"],
                    residuals=ar_fb["residual"],
                    k0=k0,
                    rc_um=rc_um,
                    pml_rad=pml_rad,
                    center=center,
                    pml_alpha=settings["pml_alpha"],
                    order=settings["order"],
                    p_core_threshold=settings["p_core_threshold"],
                    residual_tol=settings["residual_tol"],
                    n_modes_expected=10,
                )
                out["fallback"] = dict(
                    ran=True,
                    arpack_converged=True,
                    ncalls=ar_fb["ncalls"],
                    eig_s=ar_fb["eig_s"],
                    refine_s=ar_fb["refine_s"],
                    post_s=qual_fb["post_s"],
                    verified=qual_fb["verified"],
                    neff_lp01_mean=qual_fb["neff_lp01_mean"],
                    cl_fm=qual_fb["cl_fm"],
                )
            else:
                out["fallback"] = dict(
                    ran=True,
                    arpack_converged=False,
                    ncalls=ar_fb["ncalls"],
                    eig_s=ar_fb["eig_s"],
                    refine_s=0.0,
                    post_s=0.0,
                    verified=False,
                    neff_lp01_mean=float("nan"),
                    cl_fm=float("nan"),
                )
        else:
            out["fallback"] = dict(
                ran=False,
                arpack_converged=True,
                ncalls=0,
                eig_s=0.0,
                refine_s=0.0,
                post_s=0.0,
                verified=out["k3"]["verified"],
                neff_lp01_mean=out["k3"]["neff_lp01_mean"],
                cl_fm=out["k3"]["cl_fm"],
            )
    finally:
        del inv, S, a, b
        _release_native_memory()

    return out


def evaluate_one_geometry_task(task: dict) -> dict:
    """Worker function: benchmark ONE unseen geometry with Normal vs. GNN first-iteration shift."""
    _ensure_paths()
    import ngsolve as ngs
    import geometry_builder as geometry
    from fiber_mesh import make_mesh
    from fiber_solve import MAT_PML, _release_native_memory, build_space, load_meta

    global _WORKER_PREDICTOR
    sample = task["sample"]
    definition = task["definition"]
    settings = task["settings"]
    experiment_name = task["experiment_name"]
    sample_id = int(sample["sample_id"])
    params = dict(sample["parameters"])
    wl_um = float(settings["wavelength_um"])

    try:
        if _WORKER_PREDICTOR is None:
            from gnn_predictor import GNNWarmStartPredictor
            _WORKER_PREDICTOR = GNNWarmStartPredictor(Path(task["checkpoint_path"]), torch_threads=1)

        _WORKER_PREDICTOR.warmup(definition, params, wl_um=wl_um)
        gnn_pred = _WORKER_PREDICTOR.predict(definition, params, wl_um=wl_um)

        geometry.configure(definition)
        with tempfile.TemporaryDirectory(prefix=f"arhcf_tr_{sample_id:03d}_") as tmpdir:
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
                    experiment_name=experiment_name,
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

            # Alternate execution order to cancel any CPU thermal / cache ordering effects
            run_order = ("normal", "gnn") if (sample_id % 2 == 0) else ("gnn", "normal")
            bundles = {}
            for mode_name in run_order:
                sh = None if mode_name == "normal" else gnn_pred["pred_neff_lp01"]
                bundles[mode_name] = _solve_shift_bundle(
                    mesh=mesh,
                    X=X,
                    wl_um=wl_um,
                    rc_um=rc_um,
                    Rb_um=Rb_um,
                    pml_rad=pml_rad,
                    center=(cx, cy),
                    settings=settings,
                    shift_override=sh,
                    run_fallback_if_k3_fails=True,
                )

            del X, mesh
            _release_native_memory()

        norm = bundles["normal"]
        gnn = bundles["gnn"]

        # Ground-truth LP01 effective index (prefer verified k3/k2/fallback)
        ref_neff = float("nan")
        for cand_neff in (
            norm["k3"]["neff_lp01_mean"],
            gnn["k3"]["neff_lp01_mean"],
            gnn["k2"]["neff_lp01_mean"],
            norm["k2"]["neff_lp01_mean"],
            gnn["fallback"]["neff_lp01_mean"],
            norm["fallback"]["neff_lp01_mean"],
        ):
            if math.isfinite(cand_neff):
                ref_neff = float(cand_neff)
                break

        cap_neff_err = abs(ref_neff - norm["nguess"]) if math.isfinite(ref_neff) else float("nan")
        gnn_neff_err = abs(ref_neff - gnn["nguess"]) if math.isfinite(ref_neff) else float("nan")

        # Solution agreement between Normal (k=3) and GNN (k=2 and k=3)
        if norm["k3"]["verified"] and gnn["k2"]["verified"]:
            neff_agree_k2 = abs(gnn["k2"]["neff_lp01_mean"] - norm["k3"]["neff_lp01_mean"])
            cl_rel_agree_k2 = abs(gnn["k2"]["cl_fm"] - norm["k3"]["cl_fm"]) / max(norm["k3"]["cl_fm"], 1e-12)
        else:
            neff_agree_k2 = float("nan")
            cl_rel_agree_k2 = float("nan")

        if norm["k3"]["verified"] and gnn["k3"]["verified"]:
            neff_agree_k3 = abs(gnn["k3"]["neff_lp01_mean"] - norm["k3"]["neff_lp01_mean"])
            cl_rel_agree_k3 = abs(gnn["k3"]["cl_fm"] - norm["k3"]["cl_fm"]) / max(norm["k3"]["cl_fm"], 1e-12)
        else:
            neff_agree_k3 = float("nan")
            cl_rel_agree_k3 = float("nan")

        # Compute exact solve timings (assembly + factor + eig + refine + postprocess + GNN inference)
        t_gnn_inf = gnn_pred["inference_time_s"]
        norm_k3_solve_s = norm["assembly_s"] + norm["factor_s"] + norm["k3"]["eig_s"] + norm["k3"]["refine_s"] + norm["k3"]["post_s"]
        gnn_k3_solve_s = t_gnn_inf + gnn["assembly_s"] + gnn["factor_s"] + gnn["k3"]["eig_s"] + gnn["k3"]["refine_s"] + gnn["k3"]["post_s"]
        norm_k2_solve_s = norm["assembly_s"] + norm["factor_s"] + norm["k2"]["eig_s"] + norm["k2"]["refine_s"] + norm["k2"]["post_s"]
        gnn_k2_solve_s = t_gnn_inf + gnn["assembly_s"] + gnn["factor_s"] + gnn["k2"]["eig_s"] + gnn["k2"]["refine_s"] + gnn["k2"]["post_s"]

        # Adaptive pipelines:
        # - Normal Adaptive: start with production k=3; if unresolved, run k=10 fallback on same factor
        norm_adaptive_solve_s = norm_k3_solve_s + (
            norm["fallback"]["eig_s"] + norm["fallback"]["refine_s"] + norm["fallback"]["post_s"]
            if norm["fallback"]["ran"]
            else 0.0
        )
        norm_adaptive_verified = bool(norm["k3"]["verified"] or norm["fallback"]["verified"])

        # - GNN Adaptive: start fast with GNN k=2 (ncv=8); if unresolved, escalate to k=3 then k=10 on same factor
        if gnn["k2"]["verified"]:
            gnn_adaptive_solve_s = gnn_k2_solve_s
            gnn_adaptive_eig_s = gnn["k2"]["eig_s"]
            gnn_adaptive_ncalls = gnn["k2"]["ncalls"]
            gnn_adaptive_verified = True
        elif gnn["k3"]["verified"]:
            gnn_adaptive_solve_s = gnn_k2_solve_s + gnn["k3"]["eig_s"] + gnn["k3"]["refine_s"] + gnn["k3"]["post_s"]
            gnn_adaptive_eig_s = gnn["k2"]["eig_s"] + gnn["k3"]["eig_s"]
            gnn_adaptive_ncalls = gnn["k2"]["ncalls"] + gnn["k3"]["ncalls"]
            gnn_adaptive_verified = True
        else:
            gnn_adaptive_solve_s = (
                gnn_k2_solve_s
                + gnn["k3"]["eig_s"] + gnn["k3"]["refine_s"] + gnn["k3"]["post_s"]
                + (gnn["fallback"]["eig_s"] + gnn["fallback"]["refine_s"] + gnn["fallback"]["post_s"] if gnn["fallback"]["ran"] else 0.0)
            )
            gnn_adaptive_eig_s = gnn["k2"]["eig_s"] + gnn["k3"]["eig_s"] + (gnn["fallback"]["eig_s"] if gnn["fallback"]["ran"] else 0.0)
            gnn_adaptive_ncalls = gnn["k2"]["ncalls"] + gnn["k3"]["ncalls"] + (gnn["fallback"]["ncalls"] if gnn["fallback"]["ran"] else 0)
            gnn_adaptive_verified = bool(gnn["fallback"]["verified"])

        return dict(
            experiment_name=experiment_name,
            design_name=sample["design_name"],
            sample_id=sample_id,
            status="ok",
            run_order="->".join(run_order),
            ndof=ndof,
            n_elements=n_elements,
            core_radius_um=rc_um,
            min_norm_dist_to_history=float(sample["min_norm_dist_to_history"]),
            mesh_s=float(t_mesh),
            gnn_inference_s=float(t_gnn_inf),
            cap_nguess_lp01=float(norm["nguess"]),
            gnn_pred_neff_lp01=float(gnn["nguess"]),
            ref_true_neff_lp01=ref_neff,
            cap_neff_err=cap_neff_err,
            gnn_neff_err=gnn_neff_err,
            shift_error_reduction=(cap_neff_err / max(gnn_neff_err, 1e-12)) if (math.isfinite(cap_neff_err) and math.isfinite(gnn_neff_err)) else float("nan"),
            gnn_pred_cl_fm=float(gnn_pred["pred_cl_fm"]),
            # Normal timings & metrics
            normal_assembly_s=norm["assembly_s"],
            normal_factor_s=norm["factor_s"],
            normal_k3_ncalls=norm["k3"]["ncalls"],
            normal_k3_eig_s=norm["k3"]["eig_s"],
            normal_k3_refine_s=norm["k3"]["refine_s"],
            normal_k3_post_s=norm["k3"]["post_s"],
            normal_k3_solve_s=norm_k3_solve_s,
            normal_k3_total_s=t_mesh + norm_k3_solve_s,
            normal_k3_verified=norm["k3"]["verified"],
            normal_k3_lp01_count=norm["k3"]["lp01_count"],
            normal_k3_neff_lp01=norm["k3"]["neff_lp01_mean"],
            normal_k3_cl_fm=norm["k3"]["cl_fm"],
            normal_k3_p_core=norm["k3"]["p_core_fm"],
            normal_k3_max_res=norm["k3"]["max_residual"],
            normal_k3_families=norm["k3"]["families"],
            normal_k2_ncalls=norm["k2"]["ncalls"],
            normal_k2_eig_s=norm["k2"]["eig_s"],
            normal_k2_refine_s=norm["k2"]["refine_s"],
            normal_k2_post_s=norm["k2"]["post_s"],
            normal_k2_solve_s=norm_k2_solve_s,
            normal_k2_total_s=t_mesh + norm_k2_solve_s,
            normal_k2_verified=norm["k2"]["verified"],
            normal_k2_lp01_count=norm["k2"]["lp01_count"],
            normal_k2_neff_lp01=norm["k2"]["neff_lp01_mean"],
            normal_k2_cl_fm=norm["k2"]["cl_fm"],
            normal_k2_families=norm["k2"]["families"],
            normal_fallback_ran=norm["fallback"]["ran"],
            normal_fallback_ncalls=norm["fallback"]["ncalls"],
            normal_fallback_eig_s=norm["fallback"]["eig_s"],
            normal_fallback_verified=norm["fallback"]["verified"],
            normal_adaptive_solve_s=norm_adaptive_solve_s,
            normal_adaptive_total_s=t_mesh + norm_adaptive_solve_s,
            normal_adaptive_verified=norm_adaptive_verified,
            # GNN timings & metrics
            gnn_assembly_s=gnn["assembly_s"],
            gnn_factor_s=gnn["factor_s"],
            gnn_k3_ncalls=gnn["k3"]["ncalls"],
            gnn_k3_eig_s=gnn["k3"]["eig_s"],
            gnn_k3_refine_s=gnn["k3"]["refine_s"],
            gnn_k3_post_s=gnn["k3"]["post_s"],
            gnn_k3_solve_s=gnn_k3_solve_s,
            gnn_k3_total_s=t_mesh + gnn_k3_solve_s,
            gnn_k3_verified=gnn["k3"]["verified"],
            gnn_k3_lp01_count=gnn["k3"]["lp01_count"],
            gnn_k3_neff_lp01=gnn["k3"]["neff_lp01_mean"],
            gnn_k3_cl_fm=gnn["k3"]["cl_fm"],
            gnn_k3_p_core=gnn["k3"]["p_core_fm"],
            gnn_k3_max_res=gnn["k3"]["max_residual"],
            gnn_k3_families=gnn["k3"]["families"],
            gnn_k2_ncalls=gnn["k2"]["ncalls"],
            gnn_k2_eig_s=gnn["k2"]["eig_s"],
            gnn_k2_refine_s=gnn["k2"]["refine_s"],
            gnn_k2_post_s=gnn["k2"]["post_s"],
            gnn_k2_solve_s=gnn_k2_solve_s,
            gnn_k2_total_s=t_mesh + gnn_k2_solve_s,
            gnn_k2_verified=gnn["k2"]["verified"],
            gnn_k2_lp01_count=gnn["k2"]["lp01_count"],
            gnn_k2_neff_lp01=gnn["k2"]["neff_lp01_mean"],
            gnn_k2_cl_fm=gnn["k2"]["cl_fm"],
            gnn_k2_p_core=gnn["k2"]["p_core_fm"],
            gnn_k2_max_res=gnn["k2"]["max_residual"],
            gnn_k2_families=gnn["k2"]["families"],
            gnn_fallback_ran=gnn["fallback"]["ran"],
            gnn_fallback_ncalls=gnn["fallback"]["ncalls"],
            gnn_fallback_eig_s=gnn["fallback"]["eig_s"],
            gnn_fallback_verified=gnn["fallback"]["verified"],
            gnn_adaptive_ncalls=gnn_adaptive_ncalls,
            gnn_adaptive_eig_s=gnn_adaptive_eig_s,
            gnn_adaptive_solve_s=gnn_adaptive_solve_s,
            gnn_adaptive_total_s=t_mesh + gnn_adaptive_solve_s,
            gnn_adaptive_verified=gnn_adaptive_verified,
            # Solution fidelity & speedups
            neff_agreement_k2_vs_norm_k3=neff_agree_k2,
            cl_rel_agreement_k2_vs_norm_k3=cl_rel_agree_k2,
            neff_agreement_k3_vs_norm_k3=neff_agree_k3,
            cl_rel_agreement_k3_vs_norm_k3=cl_rel_agree_k3,
            speedup_eig_k2_paired=norm["k2"]["eig_s"] / max(gnn["k2"]["eig_s"], 1e-9),
            speedup_ncalls_k2_paired=norm["k2"]["ncalls"] / max(gnn["k2"]["ncalls"], 1),
            speedup_eig_gnn_k2_vs_norm_k3=norm["k3"]["eig_s"] / max(gnn["k2"]["eig_s"], 1e-9),
            speedup_solve_gnn_k2_vs_norm_k3=norm_k3_solve_s / max(gnn_k2_solve_s, 1e-9),
            speedup_solve_adaptive=norm_adaptive_solve_s / max(gnn_adaptive_solve_s, 1e-9),
            speedup_total_adaptive=(t_mesh + norm_adaptive_solve_s) / max(t_mesh + gnn_adaptive_solve_s, 1e-9),
            parameters_json=json.dumps(params, sort_keys=True),
            error="",
        )
    except BaseException as exc:
        gc.collect()
        return dict(
            experiment_name=experiment_name,
            design_name=sample["design_name"],
            sample_id=sample_id,
            status="error",
            error=f"{type(exc).__name__}: {exc} | {traceback.format_exc().splitlines()[-1]}",
        )


def _atomic_save_df(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def run_benchmark_experiment(
    experiment_name: str,
    design_name: str,
    checkpoint_path: Path,
    definition: dict,
    samples: list[dict],
    results_csv: Path,
    target_ok_count: int = 100,
    workers: int = 3,
    ngs_threads: int = 8,
    settings: dict | None = None,
    resume: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Execute paired Normal vs. GNN benchmark across `samples` until `target_ok_count` complete."""
    cfg = {**DEFAULT_FEM_SETTINGS, **(settings or {})}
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
                f"  [Resume | {experiment_name}] Loaded {len(completed_rows)} cached rows "
                f"({ok_so_far}/{target_ok_count} completed 'ok').",
                flush=True,
            )
        if ok_so_far >= target_ok_count:
            return prev_df.sort_values("sample_id").reset_index(drop=True)

    pending = [s for s in samples if int(s["sample_id"]) not in done_ids]
    ok_count = sum(1 for r in completed_rows if r.get("status") == "ok")
    needed = max(0, target_ok_count - ok_count)
    # Submit up to needed + small buffer if available; submit sequentially in batches to stop right at target_ok_count
    t_start = time.perf_counter()

    if workers <= 1:
        _init_worker(str(checkpoint_path), ngs_threads)
        for s in pending:
            if ok_count >= target_ok_count:
                break
            row = evaluate_one_geometry_task(
                dict(
                    experiment_name=experiment_name,
                    definition=definition,
                    sample=s,
                    checkpoint_path=str(checkpoint_path),
                    settings=cfg,
                )
            )
            completed_rows.append(row)
            if row.get("status") == "ok":
                ok_count += 1
            df_out = pd.DataFrame(completed_rows).sort_values("sample_id").reset_index(drop=True)
            _atomic_save_df(df_out, results_csv)
            if verbose:
                _log_progress(experiment_name, row, ok_count, target_ok_count, time.perf_counter() - t_start)
    else:
        pending_iter = iter(pending)
        in_flight = {}
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(checkpoint_path), ngs_threads),
        ) as pool:
            # Prime worker pool up to min(workers, needed)
            for _ in range(min(workers, needed)):
                s = next(pending_iter, None)
                if s is None:
                    break
                fut = pool.submit(
                    evaluate_one_geometry_task,
                    dict(
                        experiment_name=experiment_name,
                        definition=definition,
                        sample=s,
                        checkpoint_path=str(checkpoint_path),
                        settings=cfg,
                    ),
                )
                in_flight[fut] = s["sample_id"]

            while in_flight:
                done_futs = next(as_completed(list(in_flight.keys())))
                in_flight.pop(done_futs)
                row = done_futs.result()
                completed_rows.append(row)
                if row.get("status") == "ok":
                    ok_count += 1

                df_out = pd.DataFrame(completed_rows).sort_values("sample_id").reset_index(drop=True)
                _atomic_save_df(df_out, results_csv)
                if verbose:
                    _log_progress(experiment_name, row, ok_count, target_ok_count, time.perf_counter() - t_start)

                if ok_count + len(in_flight) < target_ok_count:
                    s_next = next(pending_iter, None)
                    if s_next is not None:
                        fut = pool.submit(
                            evaluate_one_geometry_task,
                            dict(
                                experiment_name=experiment_name,
                                definition=definition,
                                sample=s_next,
                                checkpoint_path=str(checkpoint_path),
                                settings=cfg,
                            ),
                        )
                        in_flight[fut] = s_next["sample_id"]

    df_final = pd.DataFrame(completed_rows).sort_values("sample_id").reset_index(drop=True)
    _atomic_save_df(df_final, results_csv)
    return df_final


def _log_progress(exp_name: str, row: dict, ok_count: int, target: int, elapsed_s: float) -> None:
    sid = int(row["sample_id"])
    st = row.get("status")
    if st == "ok":
        print(
            f"  [{exp_name} | {ok_count:3d}/{target} | #{sid:03d} | {elapsed_s:6.1f}s] "
            f"ndof={int(row['ndof']):7d} | "
            f"k2 ncalls: {int(row['normal_k2_ncalls']):2d}->{int(row['gnn_k2_ncalls']):2d} "
            f"(eig {row['normal_k2_eig_s']:4.2f}s->{row['gnn_k2_eig_s']:4.2f}s) | "
            f"k3->k2 solve: {row['normal_k3_solve_s']:5.2f}s->{row['gnn_k2_solve_s']:5.2f}s "
            f"({row['speedup_solve_gnn_k2_vs_norm_k3']:.2f}x) | "
            f"ver N3={str(row['normal_k3_verified'])[0]} G3={str(row['gnn_k3_verified'])[0]} "
            f"N2={str(row['normal_k2_verified'])[0]} G2={str(row['gnn_k2_verified'])[0]}",
            flush=True,
        )
    else:
        print(
            f"  [{exp_name} | {ok_count:3d}/{target} | #{sid:03d} | {elapsed_s:6.1f}s] "
            f"status={st} | {row.get('error', '')}",
            flush=True,
        )
