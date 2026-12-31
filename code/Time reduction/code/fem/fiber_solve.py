#!/usr/bin/env python
"""
fiber_solve.py -- STEP 2/3 of the open-source FEM modal solver.
Full-vector H(curl) x H1 FEM mode solver using NGSolve with radial PML and
phase-aligned complex-symmetric compensated Rayleigh quotient refinement.
"""
import ctypes
import gc
import json
import math
import os
import re
import sys
import time
import uuid
import numpy as np


def _release_native_memory():
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

try:
    import ngsolve as ngs
    from ngsolve import (
        Mesh,
        HCurl,
        H1,
        BilinearForm,
        curl,
        grad,
        dx,
        exp,
        x,
        y,
        pml,
        TaskManager,
        SetNumThreads,
    )
except ImportError as exc:
    raise ImportError("NGSolve is required: pip install ngsolve") from exc
import scipy.sparse.linalg as sla
from scipy.optimize import linear_sum_assignment
from fiber_io import relative_path, resolve_path, wavelength_tag

C0 = 299792458.0
MAT_AIR, MAT_SILICA, MAT_PML = "air", "silica", "pml"
BND_OUTER = "outer"


def n_silica(wl_um):
    """Sellmeier equation for fused silica (Malitson)."""
    l2 = wl_um**2
    return math.sqrt(
        1
        + 0.6961663 * l2 / (l2 - 0.0684043**2)
        + 0.4079426 * l2 / (l2 - 0.1162414**2)
        + 0.8974794 * l2 / (l2 - 9.896161**2)
    )


def parse_wavelengths(s):
    s = s.strip()
    values = [float(t) for t in re.split(r"[,\s;]+", s) if t]
    if not values or not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("Wavelengths must be finite positive numbers.")
    return sorted(values)


def build_space(mesh, order, order_z):
    V = HCurl(mesh, order=order, dirichlet=BND_OUTER, complex=True)
    Q = H1(mesh, order=order_z, dirichlet=BND_OUTER, complex=True)
    return V * Q


def epsilon_cf(mesh, wl_um, Rb_um, pml_material="silica"):
    ns = n_silica(wl_um)
    vals = {
        MAT_AIR: 1.0,
        MAT_SILICA: ns**2,
        MAT_PML: ns**2 if pml_material == "silica" else 1.0,
    }
    eps = mesh.MaterialCF(vals, default=1.0)
    if Rb_um and Rb_um > 0:
        eps = eps * exp(2 * x / Rb_um)
    return eps


def load_meta(path):
    if path.endswith(".vol"):
        path = path[:-4] + "_meta.json"
    with open(path, encoding="utf-8") as fh:
        meta = json.load(fh)
    meta["files"] = {
        key: resolve_path(value, path, "mesh") for key, value in meta["files"].items()
    }
    return meta, path


def match_modes(previous, current, metric):
    work = metric.CreateColVector()
    product = metric.CreateRowVector()
    weighted = []
    for vector in current:
        work.FV().NumPy()[:] = vector
        product.data = metric * work
        weighted.append(product.FV().NumPy().copy())
    weighted = np.asarray(weighted)
    norms = np.maximum(np.real(np.einsum("ij,ij->i", current.conj(), weighted)), 1e-300)
    prev_norms = []
    for vector in previous:
        work.FV().NumPy()[:] = vector
        product.data = metric * work
        prev_norms.append(max(float(np.real(np.vdot(vector, product.FV().NumPy()))), 1e-300))
    overlap = np.abs(previous.conj() @ weighted.T) / np.sqrt(np.outer(prev_norms, norms))
    rr, cc = linear_sum_assignment(-overlap)
    permutation = cc[np.argsort(rr)]
    return permutation, np.clip(overlap[np.arange(len(permutation)), permutation], 0, 1)


def solve_one_wavelength(
    mesh,
    X,
    wl,
    n_modes,
    rc_um,
    Umn,
    Rb_um,
    pml_material,
    inverse,
    tol,
    ncv,
    shift_override=None,
    verbose=True,
    return_operators=False,
    rayleigh_refine=True,
):
    k0 = 2 * math.pi / wl
    guess_squared = 1 - Umn**2 / (k0**2 * rc_um**2)
    if shift_override is None and guess_squared <= 0:
        raise ValueError("Core-radius shift is below cutoff; use a larger rc or an explicit shift.")
    nguess = shift_override if shift_override is not None else math.sqrt(guess_squared)
    sigma = -(k0 * nguess) ** 2
    eps = epsilon_cf(mesh, wl, Rb_um, pml_material)

    (E, ez), (F, fz) = X.TnT()
    a = BilinearForm(X)
    a += (curl(E) * curl(F) - k0**2 * eps * E * F) * dx
    b = BilinearForm(X)
    b += ((E + grad(ez)) * (F + grad(fz)) - k0**2 * eps * ez * fz) * dx
    t0 = time.time()
    with TaskManager():
        a.Assemble()
        b.Assemble()
    S = a.mat.CreateMatrix()
    S.AsVector().data = a.mat.AsVector() - sigma * b.mat.AsVector()
    free = X.FreeDofs()
    t1 = time.time()
    with TaskManager():
        inv = S.Inverse(free, inverse=inverse)
    t2 = time.time()

    fidx = np.flatnonzero(np.array(list(free), dtype=bool))
    nfree = len(fidx)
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
    k = n_modes
    if not 0 < k < nfree - 1:
        raise ValueError(f"Requested {k} modes but only {nfree} free degrees of freedom.")
    krylov = ncv if ncv is not None else min(nfree, max(2 * k + 1, 20))
    rng = np.random.default_rng(0)
    try:
        with TaskManager():
            nu, vecs = sla.eigs(
                OP,
                k=k,
                which="LM",
                tol=tol,
                ncv=krylov,
                v0=rng.standard_normal(nfree) + 1j * rng.standard_normal(nfree),
            )
    except sla.ArpackNoConvergence as ex:
        del OP, op, inv, S
        _release_native_memory()
        raise RuntimeError(
            f"ARPACK converged {len(ex.eigenvalues)}/{k} modes at {wl} um."
        ) from ex
    t3 = time.time()
    del OP, op, inv, S
    _release_native_memory()

    lam = sigma + 1.0 / nu
    raw_lam = lam.copy()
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

    full = np.zeros((len(order), X.ndof), dtype=complex)
    full[:, fidx] = vecs.T
    del vecs
    res = np.zeros(len(order))
    for i in range(len(order)):
        U[:] = full[i]
        w.data = a.mat * u
        z.data = b.mat * u
        Ax, Bx = w.FV().NumPy()[fidx], Z[fidx]
        res[i] = np.linalg.norm(Ax - lam[i] * Bx) / max(np.linalg.norm(Ax), 1e-300)

    result = dict(
        wl=wl,
        k0=k0,
        nguess=nguess,
        sigma=sigma,
        lam=lam,
        neff=neff,
        neff_phys=neff_phys,
        vecs=full,
        n_silica=n_silica(wl),
        residual=res,
        rayleigh_refined=rayleigh_refine,
        raw_lam=raw_lam[order],
        ncalls=int(ncalls[0]),
        timings=dict(assembly=t1 - t0, factor=t2 - t1, eig=t3 - t2),
    )
    if return_operators:
        result["operator_forms"] = (a, b)
    else:
        del U, Z, u, w, z, a, b
        _release_native_memory()
    return result


class ResourceLimitError(RuntimeError):
    pass


def run(
    meta_path,
    out_dir=None,
    wavelengths="1.55",
    n_modes=10,
    rc=15.4495,
    core_cx=0.0,
    core_cy=0.0,
    Umn=2.405,
    cir_um=1e6,
    order=2,
    order_z=None,
    pml_alpha=2.0,
    pml_material="silica",
    inverse="auto",
    tol=1e-12,
    ncv=None,
    threads=None,
    shift=None,
    precision="double",
    residual_tol=1e-7,
    max_dofs=None,
):
    meta, meta_path = load_meta(meta_path)
    base = meta["base"]
    out_dir = out_dir or os.path.dirname(os.path.dirname(os.path.abspath(meta_path)))
    sol_dir = os.path.join(out_dir, "solution")
    os.makedirs(sol_dir, exist_ok=True)
    if threads:
        SetNumThreads(threads)
    order_z = order_z if order_z is not None else order + 1
    wls = parse_wavelengths(str(wavelengths))
    Rb_um = cir_um / (2 * math.pi) if cir_um and cir_um > 0 else 0.0
    if inverse == "auto":
        inverse = "sparsecholesky"

    mesh = Mesh(meta["files"]["vol"])
    cx, cy = meta["center"]
    X = build_space(mesh, order, order_z)
    if max_dofs is not None and X.ndof > max_dofs:
        raise ResourceLimitError(
            f"{X.ndof} DOFs exceeds the configured cloud limit {max_dofs}; no objective scored"
        )
    mesh.SetPML(pml.Radial(origin=(cx, cy), rad=meta["r_silica"], alpha=1j * pml_alpha), MAT_PML)

    files = []
    diagnostics = []
    sweep_dir = os.path.join(sol_dir, f"s{uuid.uuid4().hex[:12]}")
    os.makedirs(sweep_dir, exist_ok=True)
    for wl in wls:
        r = solve_one_wavelength(
            mesh,
            X,
            wl,
            n_modes,
            rc,
            Umn,
            Rb_um,
            pml_material,
            inverse,
            tol,
            ncv,
            shift,
            verbose=False,
        )
        if not np.all(np.isfinite(r["residual"])) or np.max(r["residual"]) > residual_tol:
            raise RuntimeError(f"Eigen-residual exceeds {residual_tol:g} at {wl} um.")
        fn = os.path.join(sweep_dir, f"wl_{wavelength_tag(wl)}um.npz")
        vec_dtype = np.complex64 if precision == "single" else np.complex128
        np.savez(
            fn,
            wl=wl,
            k0=r["k0"],
            nguess=r["nguess"],
            sigma=r["sigma"],
            lam=r["lam"],
            neff=r["neff"],
            neff_phys=r["neff_phys"],
            n_silica=r["n_silica"],
            residual=r["residual"],
            mode_overlap=np.ones(n_modes),
            vecs=r["vecs"].astype(vec_dtype),
        )
        files.append(os.path.abspath(fn))
        diagnostics.append(
            dict(wl=wl, residual=r["residual"].tolist(), timings=r["timings"])
        )

    run_path = os.path.join(sol_dir, f"{base}_run.json")
    run_info = dict(
        schema_version=2,
        meta=relative_path(meta_path, run_path),
        base=base,
        mesh=relative_path(meta["files"]["vol"], run_path),
        wavelengths=wls,
        num_modes=n_modes,
        rc=rc,
        core_cx=core_cx,
        core_cy=core_cy,
        Umn=Umn,
        cir_um=cir_um,
        Rb_um=Rb_um,
        order=order,
        order_z=order_z,
        pml_alpha=pml_alpha,
        pml_material=pml_material,
        pml_type="radial-linear",
        pml_rad=meta["r_silica"],
        center=meta["center"],
        r_silica=meta["r_silica"],
        r_pml=meta["r_pml"],
        ndof=X.ndof,
        solver=inverse,
        solution_files=[relative_path(f, run_path) for f in files],
        diagnostics=diagnostics,
        precision=precision,
        residual_tol=residual_tol,
        ngsolve_version=ngs.__version__,
    )
    with open(run_path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(run_info, fh, indent=2)
    os.replace(run_path + ".tmp", run_path)
    return run_path
