"""Minimize only CL of the lower-loss, field-qualified LP_01 polarization."""
import math
from mode_identification import IDENTIFICATION_VERSION

OBJECTIVE_VERSION = "supported-lp01-cl-only-three-modes-v1"


def physical(row, threshold, residual_tol):
    values = [row.get(k) for k in ("re", "CL", "pcore", "residual")]
    return (
        all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
        and 0.98 <= values[0] <= 1.0
        and values[1] > 0
        and threshold <= values[2] <= 1.001
        and 0 <= values[3] <= residual_tol
    )


def select_modes(
    rows,
    p_core_threshold=0.4,
    residual_tol=1e-7,
    allow_cladding_hom=False,
    name="lp01_cl",
    **unused,
):
    if name != "lp01_cl" or allow_cladding_hom:
        raise ValueError("Bayesian Optimization stage optimizes only field-qualified LP_01 CL")
    if len(rows) != 3 or len({r.get("mode") for r in rows}) != 3:
        return None
    candidates = [r for r in rows if physical(r, p_core_threshold, residual_tol)]
    fm = [r for r in candidates if r.get("lp", {}).get("family") == "LP01"]
    if len(fm) != 2 or not all(
        r["lp"].get("method") == IDENTIFICATION_VERSION
        and all(r["lp"].get(k) for k in ("qualified", "sampling_stable", "family_complete"))
        for r in fm
    ):
        return None
    if any(
        r not in fm and r.get("lp", {}).get("scores", {}).get("LP01", 0) >= 0.20
        for r in candidates
    ):
        return None
    fm.sort(key=lambda r: r["CL"])
    return dict(
        objective=fm[0]["CL"],
        base_objective=fm[0]["CL"],
        penalty=0.0,
        objective_definition=OBJECTIVE_VERSION,
        cl_fm=fm[0]["CL"],
        cl_fm_2=fm[1]["CL"],
        p_core_fm=fm[0]["pcore"],
        p_core_fm_2=fm[1]["pcore"],
        neff_fm=fm[0]["re"],
        neff_fm_im=fm[0].get("im"),
        lam_fm_re=fm[0].get("lam_re"),
        lam_fm_im=fm[0].get("lam_im"),
        neff_fm_2=fm[1]["re"],
        neff_fm_2_im=fm[1].get("im"),
        lam_fm_2_re=fm[1].get("lam_re"),
        lam_fm_2_im=fm[1].get("lam_im"),
        fm_modes=[r["mode"] for r in fm],
        lp01_verified=True,
        identification=IDENTIFICATION_VERSION,
        num_solved_modes=3,
        lp01_min_purity=min(r["lp"]["purity"] for r in fm),
    )


def verified_metrics(metrics):
    if not metrics or metrics.get("objective_definition") != OBJECTIVE_VERSION:
        return False
    ids = metrics.get("fm_modes", [])
    cl = metrics.get("cl_fm")
    return bool(
        metrics.get("lp01_verified") is True
        and metrics.get("num_solved_modes") == 3
        and metrics.get("identification") == IDENTIFICATION_VERSION
        and len(ids) == 2
        and len(set(ids)) == 2
        and isinstance(cl, (int, float))
        and math.isfinite(cl)
        and cl > 0
        and metrics.get("objective") == cl
    )
