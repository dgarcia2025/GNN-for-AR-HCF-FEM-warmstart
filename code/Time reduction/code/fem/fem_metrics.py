"""Power integrals and LP-mode field annotations for modal evaluation."""
import json
import math
from pathlib import Path
import numpy as np
from ngsolve import IfPos, x, y, sqrt, SetNumThreads
from fiber_io import resolve_path
from fiber_postprocess import FieldEvaluator
from mode_identification import annotate_modes


def modal_metrics(
    run_path,
    power_domains="physical",
    threads=2,
    identification_radius=None,
    identification=None,
    p_core_threshold=0.4,
    residual_tol=1e-7,
):
    SetNumThreads(threads)
    run = json.loads(Path(run_path).read_text(encoding="utf-8"))
    run["meta"] = resolve_path(run["meta"], run_path, "mesh")
    run["mesh"] = resolve_path(run["mesh"], run_path, "mesh")
    ev = FieldEvaluator(run)
    mask = IfPos(run["rc"] - sqrt((x - run["core_cx"]) ** 2 + (y - run["core_cy"]) ** 2), 1.0, 0.0)
    domains = "air|silica" if power_domains == "physical" else "air|silica|pml"
    rows = []
    for filename in run["solution_files"]:
        path = resolve_path(filename, run_path, "solution")
        with np.load(path) as data:
            vecs, neffs = data["vecs"], data["neff"]
            lams = data["lam"] if "lam" in data else None
            sigma_val = complex(data["sigma"]) if "sigma" in data else None
            nguess_val = float(np.real(data["nguess"])) if "nguess" in data else None
            n_sil_val = float(data["n_silica"]) if "n_silica" in data else None
            wavelength_rows = []
            for m, ne in enumerate(neffs):
                ev.set(vecs[m].astype(complex), complex(ne), float(data["k0"]))
                total = ev.integrate(ev.Sz, domains)
                core = ev.integrate(ev.Sz * mask, "air|silica")
                pc = core / total if total > 0 and math.isfinite(total) else None
                loss = -20 / math.log(10) * ne.imag * float(data["k0"]) * 1e9
                lam_c = complex(lams[m]) if lams is not None else complex(float("nan"), float("nan"))
                wavelength_rows.append(
                    dict(
                        mode=m + 1,
                        wl=float(data["wl"]),
                        re=float(ne.real),
                        im=float(ne.imag),
                        lam_re=float(lam_c.real),
                        lam_im=float(lam_c.imag),
                        sigma_re=float(sigma_val.real) if sigma_val is not None else None,
                        sigma_im=float(sigma_val.imag) if sigma_val is not None else None,
                        nguess=nguess_val,
                        k0=float(data["k0"]),
                        n_silica=n_sil_val,
                        CL=float(loss),
                        pcore=pc,
                        residual=float(data["residual"][m]),
                    )
                )
            if identification_radius is not None:
                annotate_modes(
                    wavelength_rows,
                    ev.mesh,
                    ev.X,
                    vecs,
                    identification_radius,
                    center=(run["core_cx"], run["core_cy"]),
                    settings=identification,
                    p_core_threshold=p_core_threshold,
                    residual_tol=residual_tol,
                )
            rows.extend(wavelength_rows)
    return rows
