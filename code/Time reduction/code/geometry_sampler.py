"""Leakage-free sampling of brand-new feasible AR-HCF geometries.

Ensures every sampled geometry:
  1. Satisfies all fabrication & geometric constraints in `geometry_builder.validate_geometry`.
  2. Has strictly positive inscribed core radius.
  3. Is strictly disjoint (minimum normalized L2 distance >= `min_norm_dist`) from ALL
     historical evaluations across training, validation, test, and raw optimization logs,
     as well as from every other sampled benchmark geometry.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import random
import sys
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
FEM_DIR = THIS_DIR / "fem"
PROJECT_ROOT = THIS_DIR.parents[1]
REPO_ROOT = THIS_DIR.parents[2]
SIMULATION_DESIGNS_DIR = Path(os.environ.get("ARHCF_DESIGNS_DIR", str(REPO_ROOT / "designs")))
LOCAL_DESIGNS_DIR = PROJECT_ROOT / "Designs"
LOGS_DIR = Path(os.environ.get("ARHCF_LOGS_DIR", str(REPO_ROOT / "optimization_logs")))

if str(FEM_DIR) not in sys.path:
    sys.path.insert(0, str(FEM_DIR))

import geometry_builder as geometry  # noqa: E402


def load_design_definition(design_name: str) -> tuple[dict, Path]:
    """Load `geometry.json` for `design_name` from `designs/`."""
    for base in (SIMULATION_DESIGNS_DIR, LOCAL_DESIGNS_DIR):
        p = base / design_name / "geometry.json"
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8")), p
    raise FileNotFoundError(f"Could not find geometry.json for design {design_name!r}")


def collect_historical_parameter_vectors(
    design_name: str,
    definition: dict,
    param_names: list[str],
) -> np.ndarray:
    """Gather ALL previously evaluated parameter vectors for `design_name` across all logs & splits."""
    vectors: list[list[float]] = []

    # 1. Default and best_parameters from geometry.json
    defaults = [float(definition["parameters"][k]["value"]) for k in param_names]
    vectors.append(defaults)
    best_p = definition.get("best_parameters")
    if isinstance(best_p, dict) and all(k in best_p for k in param_names):
        vectors.append([float(best_p[k]) for k in param_names])

    # 2. Cleaned dataset (contains train + val + test)
    clean_csv = PROJECT_ROOT / "GNN" / "data" / "all_evaluations_clean.csv"
    if not clean_csv.is_file():
        clean_csv = PROJECT_ROOT / "data" / "all_evaluations_clean.csv"
    if clean_csv.is_file():
        df_clean = pd.read_csv(clean_csv, usecols=["design_name", "parameters_json"])
        sub = df_clean[df_clean["design_name"] == design_name]
        for pjson in sub["parameters_json"].dropna():
            try:
                d = json.loads(pjson)
                vec = [float(d[k]) for k in param_names]
                if all(math.isfinite(v) for v in vec):
                    vectors.append(vec)
            except Exception:
                continue

    # 3. Raw optimization logs (including unresolved/failed runs)
    candidate_csvs = [
        LOGS_DIR / f"{design_name}_gnn_eigenvalue_log.csv",
        SIMULATION_DESIGNS_DIR / design_name / "simulation_log.csv",
        LOCAL_DESIGNS_DIR / design_name / "simulation_log.csv",
        PROJECT_ROOT / "GNN" / "data" / "raw_drive_logs" / f"{design_name}_gnn_eigenvalue_log.csv",
    ]
    for csv_path in candidate_csvs:
        if not csv_path.is_file():
            continue
        try:
            with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh)
                if not reader.fieldnames or not all(k in reader.fieldnames for k in param_names):
                    continue
                for row in reader:
                    try:
                        vec = [float(row[k]) for k in param_names]
                    except (ValueError, TypeError):
                        continue
                    if all(math.isfinite(v) for v in vec):
                        vectors.append(vec)
        except Exception:
            continue

    if not vectors:
        return np.zeros((0, len(param_names)), dtype=np.float64)
    arr = np.asarray(vectors, dtype=np.float64)
    # Deduplicate rounded rows for fast nearest-neighbor checks
    _, uniq_idx = np.unique(np.round(arr, 7), axis=0, return_index=True)
    return arr[np.sort(uniq_idx)]


def sample_unseen_feasible_geometries(
    design_name: str,
    n_samples: int,
    seed: int = 20261126,
    min_norm_dist_history: float = 1e-3,
    min_norm_dist_self: float = 1e-2,
    max_attempts: int = 400000,
) -> tuple[dict, list[dict], dict]:
    """Sample `n_samples` brand-new feasible geometries guaranteed outside train/val/test/logs.

    Returns `(definition, samples_list, audit_info)`.
    Each entry in `samples_list` is a dict containing:
      - `sample_id` (int, 0..n_samples-1)
      - `parameters` (dict[str, float], full parameter dict without wavelength)
      - `core_radius_um` (float)
      - `min_norm_dist_to_history` (float)
    """
    definition, def_path = load_design_definition(design_name)
    geometry.configure(definition)
    bounds = geometry.variable_bounds()
    defaults = geometry.default_parameters()
    param_names = list(bounds.keys())
    fixed_params = {k: float(v) for k, v in defaults.items() if k not in bounds}

    lo = np.asarray([float(bounds[k][0]) for k in param_names], dtype=np.float64)
    hi = np.asarray([float(bounds[k][1]) for k in param_names], dtype=np.float64)
    span = np.maximum(hi - lo, 1e-12)

    hist_raw = collect_historical_parameter_vectors(design_name, definition, param_names)
    hist_norm = (hist_raw - lo) / span if len(hist_raw) > 0 else np.zeros((0, len(param_names)))

    rng = random.Random(seed)
    accepted_norm: list[np.ndarray] = []
    samples: list[dict] = []
    attempts = 0
    rejected_invalid = 0
    rejected_close_hist = 0
    rejected_close_self = 0

    while len(samples) < n_samples and attempts < max_attempts:
        attempts += 1
        pt = [rng.uniform(float(lo[j]), float(hi[j])) for j in range(len(param_names))]
        cand = {param_names[j]: pt[j] for j in range(len(param_names))} | fixed_params

        if geometry.validate_geometry(**cand):
            rejected_invalid += 1
            continue

        rc = float(geometry.core_radius(cand))
        if not math.isfinite(rc) or rc <= 0.0:
            rejected_invalid += 1
            continue

        pt_norm = (np.asarray(pt, dtype=np.float64) - lo) / span

        if len(hist_norm) > 0:
            dists_h = np.linalg.norm(hist_norm - pt_norm[None, :], axis=1)
            min_d_hist = float(np.min(dists_h))
            if min_d_hist < min_norm_dist_history:
                rejected_close_hist += 1
                continue
        else:
            min_d_hist = float("inf")

        if accepted_norm:
            acc_arr = np.asarray(accepted_norm, dtype=np.float64)
            min_d_self = float(np.min(np.linalg.norm(acc_arr - pt_norm[None, :], axis=1)))
            if min_d_self < min_norm_dist_self:
                rejected_close_self += 1
                continue

        accepted_norm.append(pt_norm)
        samples.append(
            dict(
                sample_id=len(samples),
                design_name=design_name,
                parameters=cand,
                core_radius_um=rc,
                min_norm_dist_to_history=min_d_hist,
            )
        )

    if len(samples) < n_samples:
        raise RuntimeError(
            f"Only found {len(samples)}/{n_samples} feasible unseen geometries for {design_name} "
            f"in {attempts} attempts (invalid={rejected_invalid}, close_hist={rejected_close_hist})."
        )

    audit = dict(
        design_name=design_name,
        definition_path=str(def_path),
        n_requested=n_samples,
        n_sampled=len(samples),
        historical_unique_vectors=int(len(hist_raw)),
        total_attempts=attempts,
        feasibility_rate=float(len(samples) / max(attempts, 1)),
        rejected_invalid=rejected_invalid,
        rejected_close_hist=rejected_close_hist,
        rejected_close_self=rejected_close_self,
        global_min_dist_to_history=float(min(s["min_norm_dist_to_history"] for s in samples)),
    )
    return definition, samples, audit


def save_sampled_geometries_csv(samples: list[dict], out_path: Path) -> None:
    """Persist sampled geometry specifications to CSV for full reproducibility."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in samples:
        row = dict(
            sample_id=s["sample_id"],
            design_name=s["design_name"],
            core_radius_um=s["core_radius_um"],
            min_norm_dist_to_history=s["min_norm_dist_to_history"],
            parameters_json=json.dumps(s["parameters"], sort_keys=True),
        )
        for k, v in s["parameters"].items():
            row[f"param_{k}"] = v
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_path, index=False)


def load_sampled_geometries_csv(csv_path: Path) -> list[dict]:
    """Reload previously saved sampled geometries for exact resumability."""
    df = pd.read_csv(csv_path)
    out = []
    for _, r in df.iterrows():
        out.append(
            dict(
                sample_id=int(r["sample_id"]),
                design_name=str(r["design_name"]),
                parameters=json.loads(str(r["parameters_json"])),
                core_radius_um=float(r["core_radius_um"]),
                min_norm_dist_to_history=float(r["min_norm_dist_to_history"]),
            )
        )
    return out
