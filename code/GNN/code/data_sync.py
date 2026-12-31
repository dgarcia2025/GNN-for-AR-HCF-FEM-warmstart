"""Data loading and cleaning for AR-HCF parametric designs and FEM eigenvalue logs.

Reads parametric design definitions from `designs/<Design>/geometry.json` and
optimization/eigenvalue logs from `optimization_logs/<Design>_gnn_eigenvalue_log.csv`
(with optional overrides via `ARHCF_DESIGNS_DIR` and `ARHCF_LOGS_DIR`).

Deduplicates repeated parameter evaluations to prevent group leakage across splits
and writes clean CSV datasets to `data/`.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd

from graph_builder import (
    U01_BESSEL_ROOT,
    U11_BESSEL_ROOT,
    build_ar_hcf_graph,
    capillary_shift_guess,
    resolve_design_layout,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DESIGNS_DIR = Path(os.environ.get("ARHCF_DESIGNS_DIR", str(REPO_ROOT / "designs")))
LOGS_DIR = Path(os.environ.get("ARHCF_LOGS_DIR", str(REPO_ROOT / "optimization_logs")))
VALID_STATUSES = {"ok", "initial", "accepted", "rejected_line_search"}
MODE3_PCORE_THRESHOLD = 0.40  # Matches `lp01_objective.physical` core-power qualification
MODE3_NEFF_MIN = 0.98
MODE3_NEFF_MAX = 1.0


def sync_drive_csv_logs(raw_drive_dir: Path, verbose: bool = True) -> dict[str, Path]:
    """Discover per-design `*_gnn_eigenvalue_log.csv` files from `optimization_logs/` or `raw_drive_dir`."""
    raw_drive_dir.mkdir(parents=True, exist_ok=True)
    found: dict[str, Path] = {}
    for search_dir in (raw_drive_dir, LOGS_DIR):
        if search_dir.is_dir():
            for p in sorted(search_dir.glob("*_gnn_eigenvalue_log.csv")):
                dname = p.name.replace("_gnn_eigenvalue_log.csv", "")
                found[dname] = p
    if verbose:
        print(f"  [Data Loader] Found {len(found)} per-design eigenvalue CSV logs.")
    return found


def _safe_float(val) -> float:
    if val is None or val == "" or (isinstance(val, float) and math.isnan(val)):
        return float("nan")
    try:
        return float(val)
    except (ValueError, TypeError):
        return float("nan")


def _safe_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() == "true"


def load_all_designs_and_data(data_dir: Path, verbose: bool = True) -> tuple[dict[str, dict], pd.DataFrame, pd.DataFrame]:
    """Load design definitions and merge Google Drive + local simulation logs for all 10 designs.

    Returns:
      - definitions: dict[design_name, geometry_json_dict]
      - clean_df: deduplicated DataFrame of valid evaluations with unified columns
      - quality_df: summary DataFrame of row counts, missing/invalid rows, and target availability per design
    """
    data_dir = Path(data_dir)
    raw_drive_dir = data_dir / "raw_drive_logs"
    per_design_dir = data_dir / "per_design"
    per_design_dir.mkdir(parents=True, exist_ok=True)

    drive_csv_map = sync_drive_csv_logs(raw_drive_dir, verbose=verbose)

    definitions: dict[str, dict] = {}
    all_clean_rows: list[dict] = []
    quality_rows: list[dict] = []

    design_dirs = sorted(p for p in DESIGNS_DIR.iterdir() if p.is_dir() and (p / "geometry.json").is_file())

    for d_dir in design_dirs:
        dname = d_dir.name
        # Non-locking snapshot read of geometry.json
        geo_text = (d_dir / "geometry.json").read_text(encoding="utf-8")
        definition = json.loads(geo_text)
        definitions[dname] = definition
        param_names = list(definition["parameters"].keys())

        # 1. Load Drive GNN log if available
        merged_by_key: dict[tuple[str, int], dict] = {}
        drive_csv_path = drive_csv_map.get(dname)
        if drive_csv_path and drive_csv_path.is_file():
            text = drive_csv_path.read_text(encoding="utf-8", errors="replace")
            for row in csv.DictReader(io.StringIO(text)):
                stage = str(row.get("stage", "bayesian")).strip()
                try:
                    ev_id = int(row.get("evaluation_id", 0))
                except ValueError:
                    continue
                if ev_id > 0:
                    merged_by_key[(stage, ev_id)] = dict(row)

        # 2. Load local simulation_log.csv and backfill any newer evaluations not yet in Drive CSV
        sim_csv_path = d_dir / "simulation_log.csv"
        if sim_csv_path.is_file():
            sim_text = sim_csv_path.read_text(encoding="utf-8", errors="replace")
            for row in csv.DictReader(io.StringIO(sim_text)):
                stage = str(row.get("stage", "bayesian")).strip()
                try:
                    ev_id = int(row.get("evaluation_id", 0))
                except ValueError:
                    continue
                if ev_id <= 0:
                    continue
                if (stage, ev_id) not in merged_by_key:
                    merged_by_key[(stage, ev_id)] = dict(row)
                else:
                    # Fill any missing basic fields
                    existing = merged_by_key[(stage, ev_id)]
                    for k, v in row.items():
                        if existing.get(k) in (None, "") and v not in (None, ""):
                            existing[k] = v

        total_raw = len(merged_by_key)
        n_invalid_status = 0
        n_missing_target = 0
        n_duplicates = 0

        # Deduplicate exact parameter vectors (keeping the row with the most complete spectral info)
        seen_param_hashes: dict[tuple, dict] = {}

        for (stage, ev_id), raw in sorted(merged_by_key.items()):
            status = str(raw.get("status", "")).strip()
            if status not in VALID_STATUSES:
                n_invalid_status += 1
                continue

            # Extract parameter dictionary
            params = {}
            valid_params = True
            for pname in param_names:
                val = _safe_float(raw.get(pname))
                if not math.isfinite(val):
                    valid_params = False
                    break
                params[pname] = val
            if not valid_params:
                n_invalid_status += 1
                continue

            cl_fm = _safe_float(raw.get("cl_fm"))
            cl_fm_2 = _safe_float(raw.get("cl_fm_2"))
            cl_hom = _safe_float(raw.get("cl_hom"))
            lp01_ver = _safe_bool(raw.get("lp01_verified"))
            lp11_ver = _safe_bool(raw.get("lp11_verified"))

            if not lp01_ver or not math.isfinite(cl_fm) or cl_fm <= 0.0:
                n_missing_target += 1
                continue

            if not math.isfinite(cl_fm_2) or cl_fm_2 <= 0.0:
                cl_fm_2 = cl_fm

            wl_um = _safe_float(raw.get("wavelength_um"))
            if not math.isfinite(wl_um) or wl_um <= 0.0:
                wl_um = 1.55

            layout = resolve_design_layout(definition, params)
            rc_um = layout["core_radius"]
            nguess_01, sigma_01 = capillary_shift_guess(wl_um, rc_um, U01_BESSEL_ROOT)
            nguess_11, sigma_11 = capillary_shift_guess(wl_um, rc_um, U11_BESSEL_ROOT)

            lp01_1_re = _safe_float(raw.get("lp01_1_neff_re"))
            lp01_2_re = _safe_float(raw.get("lp01_2_neff_re"))
            lp01_neff_mean = (
                0.5 * (lp01_1_re + lp01_2_re)
                if (math.isfinite(lp01_1_re) and math.isfinite(lp01_2_re))
                else lp01_1_re
            )

            lp11_res = [_safe_float(raw.get(f"lp11_{m}_neff_re")) for m in (1, 2, 3, 4)]
            finite_lp11 = [v for v in lp11_res if math.isfinite(v)]

            # 3rd solved mode from 3-mode Bayesian solves (Drive `mode3_*` or local `mode_3_*` schema)
            mode3_family = str(raw.get("mode3_family") or raw.get("mode_3_family") or "").strip()
            mode3_neff_re = _safe_float(raw.get("mode3_neff_re"))
            if not math.isfinite(mode3_neff_re):
                mode3_neff_re = _safe_float(raw.get("neff_mode_3"))
            mode3_pcore = _safe_float(raw.get("mode3_pcore"))
            if not math.isfinite(mode3_pcore):
                mode3_pcore = _safe_float(raw.get("p_core_mode_3"))
            mode3_purity = _safe_float(raw.get("mode3_purity"))
            if not math.isfinite(mode3_purity):
                mode3_purity = _safe_float(raw.get("mode_3_purity"))
            cl_mode_3 = _safe_float(raw.get("cl_mode_3"))

            mode3_is_valid_lp11 = (
                mode3_family.upper() == "LP11"
                and math.isfinite(mode3_neff_re)
                and MODE3_NEFF_MIN <= mode3_neff_re <= MODE3_NEFF_MAX
                and math.isfinite(mode3_pcore)
                and MODE3_PCORE_THRESHOLD <= mode3_pcore <= 1.001
                and (not math.isfinite(lp01_neff_mean) or mode3_neff_re < lp01_neff_mean)
                and (not math.isfinite(cl_mode_3) or cl_mode_3 > 0.0)
            )

            if len(finite_lp11) == 4:
                lp11_neff_mean = float(np.mean(finite_lp11))
                lp11_label_source = "quad"
                lp11_mode_count = 4
            elif mode3_is_valid_lp11:
                lp11_neff_mean = float(mode3_neff_re)
                lp11_label_source = "mode3"
                lp11_mode_count = 1
            else:
                lp11_neff_mean = float("nan")
                lp11_label_source = ""
                lp11_mode_count = 0

            # Parameter rounding key to deduplicate repeated identical mesh evaluations
            param_key = tuple(round(params[p], 6) for p in param_names)
            completeness = (
                (4 if lp11_mode_count == 4 else (2 if lp11_mode_count == 1 else 0))
                + (1 if math.isfinite(lp01_neff_mean) else 0)
            )

            record = dict(
                design_name=dname,
                stage=stage,
                evaluation_id=ev_id,
                status=status,
                wavelength_um=wl_um,
                core_radius_um=rc_um,
                inner_radius_um=layout["inner_radius"],
                min_glued_contact_um=layout["min_glued_contact_um"],
                nguess_lp01=nguess_01,
                sigma_lp01_re=sigma_01,
                nguess_lp11=nguess_11,
                sigma_lp11_re=sigma_11,
                cl_fm=cl_fm,
                cl_fm_2=cl_fm_2,
                cl_mode_3=cl_mode_3,
                log10_cl_fm=math.log10(max(cl_fm, 1e-12)),
                log10_cl_fm_2=math.log10(max(cl_fm_2, 1e-12)),
                cl_hom=cl_hom,
                lp01_verified=lp01_ver,
                lp11_verified=lp11_ver and (lp11_mode_count == 4),
                lp11_mode3_valid=bool(lp11_mode_count == 1),
                lp11_mode_count=lp11_mode_count,
                lp11_label_source=lp11_label_source,
                mode3_family=mode3_family,
                mode3_neff_re=mode3_neff_re,
                mode3_pcore=mode3_pcore,
                mode3_purity=mode3_purity,
                lp01_1_neff_re=lp01_1_re,
                lp01_2_neff_re=lp01_2_re,
                lp01_neff_re=lp01_neff_mean,
                delta_neff_lp01=(lp01_neff_mean - nguess_01) if math.isfinite(lp01_neff_mean) else float("nan"),
                lp11_1_neff_re=lp11_res[0],
                lp11_2_neff_re=lp11_res[1],
                lp11_3_neff_re=lp11_res[2],
                lp11_4_neff_re=lp11_res[3],
                lp11_neff_re=lp11_neff_mean,
                delta_neff_lp11=(lp11_neff_mean - nguess_11) if math.isfinite(lp11_neff_mean) else float("nan"),
                parameters_json=json.dumps(params, sort_keys=True),
                _completeness=completeness,
            )

            if param_key in seen_param_hashes:
                n_duplicates += 1
                if completeness > seen_param_hashes[param_key]["_completeness"]:
                    seen_param_hashes[param_key] = record
            else:
                seen_param_hashes[param_key] = record

        design_records = []
        for rec in seen_param_hashes.values():
            rec.pop("_completeness", None)
            design_records.append(rec)

        design_df = pd.DataFrame(design_records)
        if len(design_df) > 0:
            design_df.to_csv(per_design_dir / f"{dname}.csv", index=False)
            all_clean_rows.extend(design_records)
        else:
            # Write header-only CSV for pending designs so downstream files are always consistent
            pd.DataFrame(columns=[
                "design_name", "stage", "evaluation_id", "status", "wavelength_um",
                "core_radius_um", "inner_radius_um", "min_glued_contact_um",
                "nguess_lp01", "sigma_lp01_re", "nguess_lp11", "sigma_lp11_re",
                "cl_fm", "cl_fm_2", "cl_mode_3", "log10_cl_fm", "log10_cl_fm_2", "cl_hom",
                "lp01_verified", "lp11_verified", "lp11_mode3_valid", "lp11_mode_count",
                "lp11_label_source", "mode3_family", "mode3_neff_re", "mode3_pcore",
                "mode3_purity", "lp01_1_neff_re", "lp01_2_neff_re",
                "lp01_neff_re", "delta_neff_lp01", "lp11_1_neff_re", "lp11_2_neff_re",
                "lp11_3_neff_re", "lp11_4_neff_re", "lp11_neff_re", "delta_neff_lp11",
                "parameters_json",
            ]).to_csv(per_design_dir / f"{dname}.csv", index=False)

        n_valid = len(design_records)
        n_lp01_neff = sum(1 for r in design_records if math.isfinite(r["lp01_neff_re"]))
        n_lp11_quad = sum(1 for r in design_records if r["lp11_mode_count"] == 4)
        n_lp11_mode3 = sum(1 for r in design_records if r["lp11_mode_count"] == 1)
        n_lp11_neff = n_lp11_quad + n_lp11_mode3
        sample_graph = build_ar_hcf_graph(definition, definition.get("best_parameters"))

        quality_rows.append(dict(
            design_name=dname,
            campaign_stage=(definition.get("campaign_state") or {}).get("current_stage", "pending"),
            num_graph_nodes=int(sample_graph["node_features"].shape[0]),
            num_graph_edges=int(sample_graph["edge_index"].shape[1]),
            total_logged_rows=total_raw,
            dropped_solver_or_unresolved_rows=n_invalid_status + n_missing_target,
            deduplicated_repeat_rows=n_duplicates,
            valid_unique_evaluations=n_valid,
            valid_cl_lp01_count=n_valid,
            valid_neff_lp01_count=n_lp01_neff,
            valid_neff_lp11_count=n_lp11_neff,
            valid_neff_lp11_quad_count=n_lp11_quad,
            valid_neff_lp11_mode3_count=n_lp11_mode3,
        ))

    clean_df = pd.DataFrame(all_clean_rows)
    quality_df = pd.DataFrame(quality_rows)

    clean_df.to_csv(data_dir / "all_evaluations_clean.csv", index=False)
    quality_df.to_csv(data_dir / "data_quality_summary.csv", index=False)

    return definitions, clean_df, quality_df
