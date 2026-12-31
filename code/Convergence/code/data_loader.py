"""Flexible loader for AR-HCF Bayesian & Adjoint optimization logs.

Dynamically discovers all design directories (`designs/<Design>/geometry.json`) and
loads optimization trajectories from `optimization_logs/<Design>_gnn_eigenvalue_log.csv`
and/or per-design `simulation_log.csv` files (configurable via `ARHCF_DESIGNS_DIR` and
`ARHCF_LOGS_DIR`).
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import re
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DESIGNS_DIR = Path(
    os.environ.get("ARHCF_DESIGNS_DIR", str(REPO_ROOT / "designs"))
)
DEFAULT_LOGS_DIR = Path(
    os.environ.get("ARHCF_LOGS_DIR", str(REPO_ROOT / "optimization_logs"))
)

BAYES_VALID_STATUSES = {"ok"}
ADJOINT_ACCEPTED_STATUSES = {"initial", "accepted"}
ADJOINT_ALL_STATUSES = {"initial", "accepted", "rejected_line_search"}
STAGE_ORDER = {"bayesian": 0, "adjoint": 1}

EXTRA_DRIVE_COLS = (
    "wavelength_um",
    "core_radius_um",
    "inner_radius_um",
    "r_silica_um",
    "min_glued_contact_um",
    "ndof",
    "num_solved_modes",
    "lp01_1_neff_re",
    "lp01_2_neff_re",
    "lp11_1_neff_re",
    "lp11_2_neff_re",
    "lp11_3_neff_re",
    "lp11_4_neff_re",
)


def make_short_design_name(design_name: str, max_len: int = 26) -> str:
    """Create a concise readable label such as `D01 Pentagonal Tripod` from folder names."""
    m = re.match(r"^Design_(\d+)_(.+)$", design_name)
    if m:
        num = m.group(1)
        words = m.group(2).replace("_", " ")
        label = f"D{num} {words}"
    else:
        label = design_name.replace("_", " ")
    if len(label) > max_len:
        return label[: max_len - 2].rstrip() + ".."
    return label


def _safe_float(val) -> float:
    if val is None or val == "":
        return float("nan")
    try:
        out = float(val)
        return out if math.isfinite(out) else float("nan")
    except (ValueError, TypeError):
        return float("nan")


def _safe_int(val, default: int = -1) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return default


def _safe_bool(val) -> bool | None:
    if isinstance(val, bool):
        return val
    if val is None or val == "":
        return None
    s = str(val).strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    return None


def sync_drive_logs(
    raw_drive_dir: Path,
    fallback_raw_dirs: list[Path] | None = None,
    enable_drive: bool = False,
    verbose: bool = True,
) -> dict[str, Path]:
    """Discover per-design `*_gnn_eigenvalue_log.csv` snapshots from local directories."""
    raw_drive_dir = Path(raw_drive_dir)
    raw_drive_dir.mkdir(parents=True, exist_ok=True)

    cached: dict[str, Path] = {}
    for search_dir in [DEFAULT_LOGS_DIR, *(fallback_raw_dirs or []), raw_drive_dir]:
        if search_dir and Path(search_dir).is_dir():
            for p in Path(search_dir).glob("*_gnn_eigenvalue_log.csv"):
                dname = p.name.replace("_gnn_eigenvalue_log.csv", "")
                prev = cached.get(dname)
                if prev is None:
                    cached[dname] = p
                else:
                    p_st, prev_st = p.stat(), prev.stat()
                    if (p_st.st_size, p_st.st_mtime) > (prev_st.st_size, prev_st.st_mtime):
                        cached[dname] = p

    return cached


def _read_csv_rows(csv_path: Path) -> list[dict]:
    if not csv_path or not csv_path.is_file():
        return []
    text = csv_path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return []
    return [dict(r) for r in csv.DictReader(io.StringIO(text))]


def _parse_iso_timestamp(ts: str | None) -> float:
    if not ts:
        return float("nan")
    try:
        dt = pd.to_datetime(ts, utc=True, errors="coerce")
        if pd.isna(dt):
            return float("nan")
        return float(dt.timestamp())
    except Exception:
        return float("nan")


def _merge_design_rows(
    local_rows: list[dict],
    drive_rows: list[dict],
) -> tuple[list[dict], str]:
    """Merge local `simulation_log.csv` (authoritative) and Drive `gnn_eigenvalue_log.csv`.

    Returns (merged_rows, source_label).
    """
    if not local_rows and not drive_rows:
        return [], "none"

    local_by_key: dict[tuple[str, int], dict] = {}
    max_local_id: dict[str, int] = {}
    max_local_ts: dict[str, float] = {}

    for row in local_rows:
        stage = str(row.get("stage", "")).strip().lower()
        ev_id = _safe_int(row.get("evaluation_id"), default=-1)
        if not stage or ev_id <= 0:
            continue
        key = (stage, ev_id)
        local_by_key[key] = dict(row)
        max_local_id[stage] = max(max_local_id.get(stage, 0), ev_id)
        ts_val = _parse_iso_timestamp(row.get("timestamp_utc"))
        if math.isfinite(ts_val):
            max_local_ts[stage] = max(max_local_ts.get(stage, float("-inf")), ts_val)

    drive_by_key: dict[tuple[str, int], dict] = {}
    for row in drive_rows:
        stage = str(row.get("stage", "")).strip().lower()
        ev_id = _safe_int(row.get("evaluation_id"), default=-1)
        if not stage or ev_id <= 0:
            continue
        key = (stage, ev_id)
        ts_val = _parse_iso_timestamp(row.get("timestamp_utc"))
        prev = drive_by_key.get(key)
        if prev is None:
            drive_by_key[key] = dict(row)
        else:
            prev_ts = _parse_iso_timestamp(prev.get("timestamp_utc"))
            if math.isfinite(ts_val) and (not math.isfinite(prev_ts) or ts_val >= prev_ts):
                drive_by_key[key] = dict(row)

    merged: dict[tuple[str, int], dict] = {}
    n_drive_extra = 0

    for key, row in local_by_key.items():
        enriched = dict(row)
        drow = drive_by_key.get(key)
        if drow is not None:
            local_ts = _parse_iso_timestamp(row.get("timestamp_utc"))
            drive_ts = _parse_iso_timestamp(drow.get("timestamp_utc"))
            same_run = (
                not math.isfinite(local_ts)
                or not math.isfinite(drive_ts)
                or abs(local_ts - drive_ts) <= 5.0
            )
            if same_run:
                for col in EXTRA_DRIVE_COLS:
                    if enriched.get(col) in (None, "") and drow.get(col) not in (None, ""):
                        enriched[col] = drow[col]
        merged[key] = enriched

    for key, drow in drive_by_key.items():
        stage, ev_id = key
        if key in merged:
            continue
        if stage not in max_local_id:
            merged[key] = dict(drow)
            n_drive_extra += 1
        else:
            drive_ts = _parse_iso_timestamp(drow.get("timestamp_utc"))
            last_local_ts = max_local_ts.get(stage, float("-inf"))
            if ev_id > max_local_id[stage] and (
                not math.isfinite(drive_ts) or drive_ts > last_local_ts
            ):
                merged[key] = dict(drow)
                n_drive_extra += 1

    ordered = sorted(
        merged.values(),
        key=lambda r: (
            STAGE_ORDER.get(str(r.get("stage", "")).strip().lower(), 99),
            _safe_int(r.get("evaluation_id"), default=0),
            _parse_iso_timestamp(r.get("timestamp_utc"))
            if math.isfinite(_parse_iso_timestamp(r.get("timestamp_utc")))
            else 0.0,
        ),
    )

    if local_by_key and n_drive_extra > 0:
        src = "local+drive_newer"
    elif local_by_key:
        src = "local_sim_log"
    else:
        src = "drive_only"
    return ordered, src


def _infer_bounds_from_rows(rows: list[dict], param_names: list[str]) -> dict[str, tuple[float, float]]:
    bounds: dict[str, tuple[float, float]] = {}
    for p in param_names:
        vals = [_safe_float(r.get(p)) for r in rows]
        vals = [v for v in vals if math.isfinite(v)]
        if vals:
            lo, hi = min(vals), max(vals)
            bounds[p] = (lo, hi if hi > lo else lo + 1.0)
        else:
            bounds[p] = (0.0, 1.0)
    return bounds


def _build_design_trajectory(
    design_name: str,
    definition: dict,
    raw_rows: list[dict],
) -> pd.DataFrame:
    """Normalize raw merged rows into an enriched per-design trajectory DataFrame."""
    param_spec = definition.get("parameters") or {}
    param_names = list(param_spec.keys())
    if not param_names and raw_rows:
        reserved = {
            "design_name", "stage", "evaluation_id", "timestamp_utc", "status", "objective",
            "best_objective_so_far", "cl_fm", "cl_fm_2", "cl_hom", "homer", "lp01_verified",
            "lp11_verified", "p_core_fm", "p_core_hom", "elapsed_seconds", "npz_file",
            "nguess_lp01", "sigma_lp01_re", "nguess_lp11", "sigma_lp11_re", "sigma_used_re",
            *EXTRA_DRIVE_COLS,
        }
        param_names = [
            k for k in raw_rows[0].keys()
            if k not in reserved and not k.startswith("lp01_") and not k.startswith("lp11_")
        ]

    bounds: dict[str, tuple[float, float]] = {}
    for p in param_names:
        b = (param_spec.get(p) or {}).get("bounds")
        if isinstance(b, (list, tuple)) and len(b) == 2:
            bounds[p] = (float(b[0]), float(b[1]))
    if len(bounds) < len(param_names):
        inferred = _infer_bounds_from_rows(raw_rows, param_names)
        for p in param_names:
            bounds.setdefault(p, inferred[p])

    short_name = make_short_design_name(design_name)
    records: list[dict] = []

    best_bayes_cl = float("inf")
    best_adj_obj = float("inf")
    best_adj_cl = float("inf")
    best_overall_cl = float("inf")
    cum_hours_total = 0.0
    stage_hours = {"bayesian": 0.0, "adjoint": 0.0}
    prev_adj_param_key: tuple | None = None
    seen_adj_param_keys: set[tuple] = set()

    for global_idx, raw in enumerate(raw_rows, start=1):
        stage = str(raw.get("stage", "")).strip().lower()
        ev_id = _safe_int(raw.get("evaluation_id"), default=global_idx)
        status = str(raw.get("status", "")).strip()
        ts_str = str(raw.get("timestamp_utc", "")).strip()
        elapsed_s = _safe_float(raw.get("elapsed_seconds"))
        if math.isfinite(elapsed_s) and elapsed_s >= 0.0:
            cum_hours_total += elapsed_s / 3600.0
            if stage in stage_hours:
                stage_hours[stage] += elapsed_s / 3600.0

        obj = _safe_float(raw.get("objective"))
        logged_best_obj = _safe_float(raw.get("best_objective_so_far"))
        cl_fm = _safe_float(raw.get("cl_fm"))
        cl_fm_2 = _safe_float(raw.get("cl_fm_2"))
        cl_hom = _safe_float(raw.get("cl_hom"))
        homer = _safe_float(raw.get("homer"))
        if not math.isfinite(homer) and math.isfinite(cl_fm) and cl_fm > 0 and math.isfinite(cl_hom) and cl_hom > 0:
            homer = cl_hom / cl_fm

        p_core_fm = _safe_float(raw.get("p_core_fm"))
        lp01_ver = _safe_bool(raw.get("lp01_verified"))
        lp11_ver = _safe_bool(raw.get("lp11_verified"))

        is_valid_bayes = (
            stage == "bayesian"
            and status in BAYES_VALID_STATUSES
            and math.isfinite(cl_fm)
            and cl_fm > 0.0
        )
        is_valid_adjoint = (
            stage == "adjoint"
            and status in ADJOINT_ACCEPTED_STATUSES
            and math.isfinite(obj)
            and math.isfinite(cl_fm)
            and cl_fm > 0.0
        )
        is_eval_adjoint = (
            stage == "adjoint"
            and math.isfinite(obj)
            and math.isfinite(cl_fm)
            and cl_fm > 0.0
        )

        if is_valid_bayes:
            if cl_fm < best_bayes_cl:
                best_bayes_cl = cl_fm
            if cl_fm < best_overall_cl:
                best_overall_cl = cl_fm
        elif is_valid_adjoint:
            if obj < best_adj_obj:
                best_adj_obj = obj
            if cl_fm < best_adj_cl:
                best_adj_cl = cl_fm
            if cl_fm < best_overall_cl:
                best_overall_cl = cl_fm

        params: dict[str, float] = {}
        norm_params: dict[str, float] = {}
        for p in param_names:
            val = _safe_float(raw.get(p))
            if math.isfinite(val):
                params[p] = val
                lo, hi = bounds[p]
                span = hi - lo
                norm_params[p] = (val - lo) / span if span > 0 else 0.5

        is_unique_adj = False
        is_repeat_restart = False
        if stage == "adjoint" and len(params) == len(param_names) and param_names:
            pkey = tuple(round(params[p], 6) for p in param_names)
            is_unique_adj = pkey not in seen_adj_param_keys
            is_repeat_restart = (
                status == "initial"
                and prev_adj_param_key is not None
                and pkey == prev_adj_param_key
            )
            seen_adj_param_keys.add(pkey)
            prev_adj_param_key = pkey

        cl_pol_ratio = (
            cl_fm_2 / cl_fm
            if math.isfinite(cl_fm) and cl_fm > 0 and math.isfinite(cl_fm_2) and cl_fm_2 > 0
            else float("nan")
        )

        best_stage_obj = float("nan")
        if stage == "bayesian":
            best_stage_obj = best_bayes_cl if math.isfinite(best_bayes_cl) else logged_best_obj
        elif stage == "adjoint":
            best_stage_obj = best_adj_obj if math.isfinite(best_adj_obj) else logged_best_obj

        records.append(
            dict(
                design_name=design_name,
                short_name=short_name,
                global_eval_index=global_idx,
                stage=stage,
                evaluation_id=ev_id,
                timestamp_utc=ts_str,
                status=status,
                is_valid_bayes=is_valid_bayes,
                is_valid_adjoint=is_valid_adjoint,
                is_eval_adjoint=is_eval_adjoint,
                is_unique_adjoint_point=is_unique_adj,
                is_repeat_restart=is_repeat_restart,
                objective=obj,
                logged_best_objective_so_far=logged_best_obj,
                best_objective_so_far=best_stage_obj,
                cl_fm=cl_fm,
                cl_fm_2=cl_fm_2,
                cl_pol_ratio=cl_pol_ratio,
                cl_hom=cl_hom,
                homer=homer,
                log10_cl_fm=math.log10(cl_fm) if math.isfinite(cl_fm) and cl_fm > 0 else float("nan"),
                log10_cl_fm_2=math.log10(cl_fm_2) if math.isfinite(cl_fm_2) and cl_fm_2 > 0 else float("nan"),
                log10_cl_hom=math.log10(cl_hom) if math.isfinite(cl_hom) and cl_hom > 0 else float("nan"),
                log10_homer=math.log10(homer) if math.isfinite(homer) and homer > 0 else float("nan"),
                best_cl_fm_stage=(
                    best_bayes_cl
                    if stage == "bayesian" and math.isfinite(best_bayes_cl)
                    else (best_adj_cl if stage == "adjoint" and math.isfinite(best_adj_cl) else float("nan"))
                ),
                best_cl_fm_overall=best_overall_cl if math.isfinite(best_overall_cl) else float("nan"),
                p_core_fm=p_core_fm,
                lp01_verified=lp01_ver,
                lp11_verified=lp11_ver,
                elapsed_seconds=elapsed_s,
                stage_compute_hours=stage_hours.get(stage, 0.0),
                cumulative_compute_hours=cum_hours_total,
                ndof=_safe_float(raw.get("ndof")),
                num_solved_modes=_safe_float(raw.get("num_solved_modes")),
                parameters_json=json.dumps(params, sort_keys=True),
                normalized_parameters_json=json.dumps(norm_params, sort_keys=True),
            )
        )

    return pd.DataFrame(records)


EMPTY_TRAJECTORY_COLS = [
    "design_name", "short_name", "global_eval_index", "stage", "evaluation_id",
    "timestamp_utc", "status", "is_valid_bayes", "is_valid_adjoint", "is_eval_adjoint",
    "is_unique_adjoint_point", "is_repeat_restart", "objective",
    "logged_best_objective_so_far", "best_objective_so_far", "cl_fm", "cl_fm_2",
    "cl_pol_ratio", "cl_hom", "homer", "log10_cl_fm", "log10_cl_fm_2", "log10_cl_hom",
    "log10_homer", "best_cl_fm_stage", "best_cl_fm_overall", "p_core_fm",
    "lp01_verified", "lp11_verified", "elapsed_seconds", "stage_compute_hours",
    "cumulative_compute_hours", "ndof", "num_solved_modes", "parameters_json",
    "normalized_parameters_json",
]


def load_campaign_data(
    data_dir: Path,
    designs_dir: Path | None = None,
    fallback_raw_dirs: list[Path] | None = None,
    enable_drive: bool = True,
    verbose: bool = True,
) -> dict:
    """Discover all designs, sync local + Drive optimization logs, and write clean CSVs.

    Returns a dictionary containing:
      - `designs_dir`: resolved local designs directory
      - `design_names`: sorted list of all discovered design names
      - `active_designs`: designs with >= 1 logged evaluation
      - `pending_designs`: designs with 0 logged evaluations
      - `definitions`: dict[design_name, geometry.json dict]
      - `per_design_dfs`: dict[design_name, trajectory DataFrame]
      - `all_logs_df`: concatenated DataFrame across all active designs
      - `sources_used`: dict[design_name, str]
    """
    data_dir = Path(data_dir)
    raw_drive_dir = data_dir / "raw_drive_logs"
    per_design_dir = data_dir / "per_design"
    raw_drive_dir.mkdir(parents=True, exist_ok=True)
    per_design_dir.mkdir(parents=True, exist_ok=True)

    resolved_designs_dir = Path(designs_dir) if designs_dir is not None else DEFAULT_DESIGNS_DIR
    drive_csv_map = sync_drive_logs(
        raw_drive_dir=raw_drive_dir,
        fallback_raw_dirs=fallback_raw_dirs,
        enable_drive=enable_drive,
        verbose=verbose,
    )

    discovered: dict[str, Path | None] = {}
    if resolved_designs_dir.is_dir():
        for p in sorted(resolved_designs_dir.iterdir()):
            if p.is_dir() and (p / "geometry.json").is_file():
                discovered[p.name] = p

    for dname in sorted(drive_csv_map.keys()):
        discovered.setdefault(dname, None)

    design_names = sorted(discovered.keys())
    definitions: dict[str, dict] = {}
    per_design_dfs: dict[str, pd.DataFrame] = {}
    sources_used: dict[str, str] = {}
    active_dfs: list[pd.DataFrame] = []
    active_designs: list[str] = []
    pending_designs: list[str] = []

    for dname in design_names:
        d_dir = discovered[dname]
        if d_dir is not None and (d_dir / "geometry.json").is_file():
            definition = json.loads((d_dir / "geometry.json").read_text(encoding="utf-8"))
        else:
            definition = {"name": dname, "parameters": {}, "campaign_state": {"current_stage": "unknown"}}
        definitions[dname] = definition

        local_rows = _read_csv_rows(d_dir / "simulation_log.csv") if d_dir is not None else []
        drive_rows = _read_csv_rows(drive_csv_map.get(dname)) if dname in drive_csv_map else []
        merged_rows, src = _merge_design_rows(local_rows, drive_rows)
        sources_used[dname] = src

        if merged_rows:
            df = _build_design_trajectory(dname, definition, merged_rows)
            df.to_csv(per_design_dir / f"{dname}.csv", index=False)
            per_design_dfs[dname] = df
            active_dfs.append(df)
            active_designs.append(dname)
        else:
            empty_df = pd.DataFrame(columns=EMPTY_TRAJECTORY_COLS)
            empty_df.to_csv(per_design_dir / f"{dname}.csv", index=False)
            per_design_dfs[dname] = empty_df
            pending_designs.append(dname)

    all_logs_df = pd.concat(active_dfs, ignore_index=True) if active_dfs else pd.DataFrame(columns=EMPTY_TRAJECTORY_COLS)
    all_logs_df.to_csv(data_dir / "all_optimization_logs.csv", index=False)

    return dict(
        designs_dir=resolved_designs_dir,
        design_names=design_names,
        active_designs=active_designs,
        pending_designs=pending_designs,
        definitions=definitions,
        per_design_dfs=per_design_dfs,
        all_logs_df=all_logs_df,
        sources_used=sources_used,
    )
