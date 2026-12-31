"""Statistical variability and convergence metrics for AR-HCF optimization campaigns."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


def _finite_array(series: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(series, dtype=float)
    return arr[np.isfinite(arr)]


def describe_array(values: pd.Series | np.ndarray, prefix: str = "") -> dict[str, float]:
    """Compute robust location, dispersion, and shape statistics safely for any sample size."""
    arr = _finite_array(values)
    n = int(arr.size)
    if n == 0:
        keys = (
            "count", "mean", "std", "cv", "min", "p05", "q25",
            "median", "q75", "p95", "max", "iqr", "mad", "skew",
        )
        out = {f"{prefix}{k}": float("nan") for k in keys}
        out[f"{prefix}count"] = 0
        return out

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    cv = float(std / abs(mean)) if n > 1 and abs(mean) > 1e-30 else float("nan")
    p05, q25, med, q75, p95 = [float(v) for v in np.percentile(arr, [5, 25, 50, 75, 95])]
    iqr = float(q75 - q25)
    mad = float(np.median(np.abs(arr - med)))
    if n >= 3 and std > 1e-30:
        skew = float(scipy_stats.skew(arr, bias=False))
    else:
        skew = float("nan")

    return {
        f"{prefix}count": n,
        f"{prefix}mean": mean,
        f"{prefix}std": std,
        f"{prefix}cv": cv,
        f"{prefix}min": float(np.min(arr)),
        f"{prefix}p05": p05,
        f"{prefix}q25": q25,
        f"{prefix}median": med,
        f"{prefix}q75": q75,
        f"{prefix}p95": p95,
        f"{prefix}max": float(np.max(arr)),
        f"{prefix}iqr": iqr,
        f"{prefix}mad": mad,
        f"{prefix}skew": skew,
    }


def _safe_ratio(num: float, den: float) -> float:
    if not (math.isfinite(num) and math.isfinite(den)) or abs(den) <= 1e-30:
        return float("nan")
    return float(num / den)


def _infer_stage(definition: dict, df: pd.DataFrame) -> str:
    state_stage = str((definition.get("campaign_state") or {}).get("current_stage", "")).strip()
    if state_stage:
        return state_stage
    if len(df) == 0:
        return "pending"
    stages = set(df["stage"].dropna().astype(str))
    if "adjoint" in stages:
        return "adjoint"
    if "bayesian" in stages:
        return "bayesian"
    return "pending"


def _extract_param_frame(
    df: pd.DataFrame,
    definition: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[float, float, float]]]:
    """Extract raw and [0,1]-normalized parameter DataFrames alongside parameter metadata."""
    param_spec = definition.get("parameters") or {}
    param_names = list(param_spec.keys())

    raw_rows = [json.loads(s) if isinstance(s, str) and s else {} for s in df["parameters_json"]]
    norm_rows = [json.loads(s) if isinstance(s, str) and s else {} for s in df["normalized_parameters_json"]]

    if not param_names and raw_rows:
        param_names = sorted({k for r in raw_rows for k in r.keys()})

    raw_df = pd.DataFrame(raw_rows, index=df.index)
    norm_df = pd.DataFrame(norm_rows, index=df.index)
    for p in param_names:
        if p not in raw_df.columns:
            raw_df[p] = np.nan
        if p not in norm_df.columns:
            norm_df[p] = np.nan

    meta: dict[str, tuple[float, float, float]] = {}
    for p in param_names:
        spec = param_spec.get(p) or {}
        b = spec.get("bounds")
        default_v = float(spec["value"]) if "value" in spec and spec["value"] is not None else float("nan")
        if isinstance(b, (list, tuple)) and len(b) == 2:
            lo, hi = float(b[0]), float(b[1])
        else:
            vals = _finite_array(raw_df[p]) if p in raw_df else np.array([])
            lo = float(np.min(vals)) if vals.size else 0.0
            hi = float(np.max(vals)) if vals.size else 1.0
        meta[p] = (lo, hi, default_v)

    return raw_df[param_names] if param_names else raw_df, norm_df[param_names] if param_names else norm_df, meta


def compute_all_statistics(campaign_data: dict, data_dir: Path) -> dict:
    """Compute per-design, overall, and parameter-level convergence & variability statistics."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    design_names: list[str] = campaign_data["design_names"]
    definitions: dict[str, dict] = campaign_data["definitions"]
    per_design_dfs: dict[str, pd.DataFrame] = campaign_data["per_design_dfs"]

    by_design_rows: list[dict] = []
    param_rows: list[dict] = []

    for dname in design_names:
        defn = definitions[dname]
        df = per_design_dfs[dname]
        short_name = df["short_name"].iloc[0] if len(df) > 0 else dname[:26]
        if len(df) == 0:
            from data_loader import make_short_design_name
            short_name = make_short_design_name(dname)

        stage_label = _infer_stage(defn, df)
        n_params = len((defn.get("parameters") or {}))

        bayes_df = df[df["stage"] == "bayesian"] if len(df) else df
        adj_df = df[df["stage"] == "adjoint"] if len(df) else df
        bayes_ok = bayes_df[bayes_df["is_valid_bayes"]] if len(bayes_df) else bayes_df
        adj_acc = adj_df[adj_df["is_valid_adjoint"]] if len(adj_df) else adj_df
        adj_eval = adj_df[adj_df["is_eval_adjoint"]] if len(adj_df) else adj_df

        # --- Bayesian outcome & convergence metrics ---
        b_total = int(len(bayes_df))
        b_ok = int(len(bayes_ok))
        b_unres = int((bayes_df["status"] == "unresolved_modes").sum()) if b_total else 0
        b_reslim = int((bayes_df["status"] == "resource_limit").sum()) if b_total else 0
        b_other_fail = int(b_total - b_ok - b_unres - b_reslim)
        b_ok_rate = (100.0 * b_ok / b_total) if b_total > 0 else float("nan")

        b_hours = float(bayes_df["elapsed_seconds"].fillna(0.0).sum() / 3600.0) if b_total else 0.0
        b_el_stats = describe_array(bayes_df["elapsed_seconds"], prefix="bayes_elapsed_") if b_total else describe_array([], prefix="bayes_elapsed_")

        b_cl_raw_stats = describe_array(bayes_ok["cl_fm"], prefix="bayes_cl_")
        b_cl_log_stats = describe_array(bayes_ok["log10_cl_fm"], prefix="bayes_log10_cl_")

        if b_ok > 0:
            b_first_cl = float(bayes_ok["cl_fm"].iloc[0])
            best_idx = int(bayes_ok["cl_fm"].idxmin())
            b_best_row = bayes_ok.loc[best_idx]
            b_best_cl = float(b_best_row["cl_fm"])
            b_best_ev_id = int(b_best_row["evaluation_id"])
            b_hours_to_best = float(b_best_row["stage_compute_hours"])
            below_02 = bayes_ok[bayes_ok["cl_fm"] <= 0.2]
            b_eval_to_02 = int(below_02["evaluation_id"].iloc[0]) if len(below_02) > 0 else float("nan")
            b_orders = float(math.log10(b_cl_raw_stats["bayes_cl_max"] / max(b_cl_raw_stats["bayes_cl_min"], 1e-30)))
        else:
            b_first_cl = b_best_cl = b_hours_to_best = b_orders = float("nan")
            b_best_ev_id = b_eval_to_02 = float("nan")

        # Chronological quartile spread decay inside Bayesian stage
        if b_ok >= 8:
            q_split = np.array_split(bayes_ok["log10_cl_fm"].to_numpy(dtype=float), 4)
            q1_arr, q4_arr = q_split[0], q_split[-1]
            q1_med = float(np.median(q1_arr))
            q4_med = float(np.median(q4_arr))
            q1_iqr = float(np.percentile(q1_arr, 75) - np.percentile(q1_arr, 25))
            q4_iqr = float(np.percentile(q4_arr, 75) - np.percentile(q4_arr, 25))
            q1_std = float(np.std(q1_arr, ddof=1)) if len(q1_arr) > 1 else 0.0
            q4_std = float(np.std(q4_arr, ddof=1)) if len(q4_arr) > 1 else 0.0
        else:
            q1_med = q4_med = q1_iqr = q4_iqr = q1_std = q4_std = float("nan")

        pol_stats = describe_array(bayes_ok["cl_pol_ratio"], prefix="bayes_pol_ratio_")
        pcore_stats = describe_array(bayes_ok["p_core_fm"], prefix="bayes_pcore_")

        # --- Adjoint stage metrics ---
        a_total = int(len(adj_df))
        a_init = int((adj_df["status"] == "initial").sum()) if a_total else 0
        a_acc = int((adj_df["status"] == "accepted").sum()) if a_total else 0
        a_rej = int((adj_df["status"] == "rejected_line_search").sum()) if a_total else 0
        a_unique = int(adj_df["is_unique_adjoint_point"].sum()) if a_total else 0
        a_repeats = int(adj_df["is_repeat_restart"].sum()) if a_total else 0
        a_trials = a_acc + a_rej
        a_acc_rate = (100.0 * a_acc / a_trials) if a_trials > 0 else float("nan")

        a_hours = float(adj_df["elapsed_seconds"].fillna(0.0).sum() / 3600.0) if a_total else 0.0
        a_el_stats = describe_array(adj_df["elapsed_seconds"], prefix="adj_elapsed_") if a_total else describe_array([], prefix="adj_elapsed_")

        a_obj_stats = describe_array(adj_eval["objective"], prefix="adj_obj_")
        a_cl_stats = describe_array(adj_eval["cl_fm"], prefix="adj_cl_")
        a_log_cl_stats = describe_array(adj_eval["log10_cl_fm"], prefix="adj_log10_cl_")
        a_hom_stats = describe_array(adj_eval["cl_hom"], prefix="adj_cl_hom_")
        a_homer_stats = describe_array(adj_eval["homer"], prefix="adj_homer_")

        if len(adj_acc) > 0:
            a_init_row = adj_acc.iloc[0]
            a_best_row = adj_acc.loc[int(adj_acc["objective"].idxmin())]
            a_init_obj = float(a_init_row["objective"])
            a_best_obj = float(a_best_row["objective"])
            a_obj_delta = float(a_best_obj - a_init_obj)
            a_init_cl = float(a_init_row["cl_fm"])
            a_best_cl = float(a_best_row["cl_fm"])
            a_cl_red_pct = (100.0 * (a_init_cl - a_best_cl) / a_init_cl) if a_init_cl > 0 else float("nan")
            a_init_hom = float(a_init_row["cl_hom"])
            a_best_hom = float(a_best_row["cl_hom"])
            a_hom_chg_pct = (100.0 * (a_best_hom - a_init_hom) / a_init_hom) if a_init_hom > 0 else float("nan")
            a_init_homer = float(a_init_row["homer"])
            a_best_homer = float(a_best_row["homer"])
            a_homer_gain = _safe_ratio(a_best_homer, a_init_homer)
            a_best_ev_id = int(a_best_row["evaluation_id"])
        else:
            a_init_obj = a_best_obj = a_obj_delta = float("nan")
            a_init_cl = a_best_cl = a_cl_red_pct = float("nan")
            a_init_hom = a_best_hom = a_hom_chg_pct = float("nan")
            a_init_homer = a_best_homer = a_homer_gain = float("nan")
            a_best_ev_id = float("nan")

        # Unique Adjoint evaluations (deduplicating trailing identical session-restart initial rows)
        adj_unique_df = adj_eval[adj_eval["is_unique_adjoint_point"]] if len(adj_eval) else adj_eval
        a_unique_log10_cl_std = (
            float(np.std(_finite_array(adj_unique_df["log10_cl_fm"]), ddof=1))
            if len(_finite_array(adj_unique_df["log10_cl_fm"])) > 1
            else float("nan")
        )

        overall_best_cl = (
            a_best_cl
            if math.isfinite(a_best_cl)
            else b_best_cl
        )
        overall_imp = _safe_ratio(b_first_cl, overall_best_cl)

        row_summary = {
            "design_name": dname,
            "short_name": short_name,
            "campaign_stage": stage_label,
            "n_parameters": n_params,
            "total_evaluations": int(len(df)),
            "total_compute_hours": round(b_hours + a_hours, 4),
            "bayes_total_evals": b_total,
            "bayes_ok_evals": b_ok,
            "bayes_unresolved_modes": b_unres,
            "bayes_resource_limit": b_reslim,
            "bayes_other_failed": b_other_fail,
            "bayes_ok_rate_pct": b_ok_rate,
            "bayes_compute_hours": round(b_hours, 4),
            **{k: v for k, v in b_el_stats.items() if k.endswith(("mean", "std", "median", "iqr", "min", "max"))},
            "bayes_first_cl_fm": b_first_cl,
            "bayes_best_cl_fm": b_best_cl,
            "bayes_best_eval_id": b_best_ev_id,
            "bayes_hours_to_best": b_hours_to_best,
            "bayes_evals_to_below_0_2": b_eval_to_02,
            "bayes_improvement_first_to_best": _safe_ratio(b_first_cl, b_best_cl),
            "bayes_improvement_med_to_best": _safe_ratio(b_cl_raw_stats["bayes_cl_median"], b_best_cl),
            "bayes_cl_orders_of_magnitude": b_orders,
            **b_cl_raw_stats,
            **b_cl_log_stats,
            "bayes_q1_log10_cl_median": q1_med,
            "bayes_q4_log10_cl_median": q4_med,
            "bayes_q1_log10_cl_iqr": q1_iqr,
            "bayes_q4_log10_cl_iqr": q4_iqr,
            "bayes_q1_log10_cl_std": q1_std,
            "bayes_q4_log10_cl_std": q4_std,
            "bayes_q4_over_q1_iqr_ratio": _safe_ratio(q4_iqr, q1_iqr),
            "bayes_pol_ratio_median": pol_stats["bayes_pol_ratio_median"],
            "bayes_pol_ratio_iqr": pol_stats["bayes_pol_ratio_iqr"],
            "bayes_pol_ratio_p95": pol_stats["bayes_pol_ratio_p95"],
            "bayes_pcore_mean": pcore_stats["bayes_pcore_mean"],
            "bayes_pcore_std": pcore_stats["bayes_pcore_std"],
            "bayes_pcore_min": pcore_stats["bayes_pcore_min"],
            "adj_total_evals": a_total,
            "adj_initial_evals": a_init,
            "adj_accepted_evals": a_acc,
            "adj_rejected_evals": a_rej,
            "adj_unique_param_evals": a_unique,
            "adj_repeat_restarts": a_repeats,
            "adj_acceptance_rate_pct": a_acc_rate,
            "adj_compute_hours": round(a_hours, 4),
            **{k: v for k, v in a_el_stats.items() if k.endswith(("mean", "std", "median", "iqr", "min", "max"))},
            "adj_initial_obj": a_init_obj,
            "adj_best_obj": a_best_obj,
            "adj_obj_delta": a_obj_delta,
            "adj_best_eval_id": a_best_ev_id,
            "adj_initial_cl_fm": a_init_cl,
            "adj_best_cl_fm": a_best_cl,
            "adj_cl_fm_reduction_pct": a_cl_red_pct,
            "adj_initial_cl_hom": a_init_hom,
            "adj_best_cl_hom": a_best_hom,
            "adj_cl_hom_change_pct": a_hom_chg_pct,
            "adj_initial_homer": a_init_homer,
            "adj_best_homer": a_best_homer,
            "adj_homer_gain_factor": a_homer_gain,
            "adj_unique_log10_cl_std": a_unique_log10_cl_std,
            **{k: v for k, v in a_obj_stats.items() if k.endswith(("mean", "std", "median", "iqr", "min", "max"))},
            **{k: v for k, v in a_cl_stats.items() if k.endswith(("mean", "std", "cv", "median", "iqr", "min", "max"))},
            **{k: v for k, v in a_log_cl_stats.items() if k.endswith(("mean", "std", "median", "iqr"))},
            **{k: v for k, v in a_hom_stats.items() if k.endswith(("mean", "std", "cv", "median", "iqr", "min", "max"))},
            **{k: v for k, v in a_homer_stats.items() if k.endswith(("mean", "std", "cv", "median", "iqr", "min", "max"))},
            "overall_best_cl_fm": overall_best_cl,
            "overall_improvement_factor": overall_imp,
        }
        by_design_rows.append(row_summary)

        # --- Parameter-level variability stats ---
        if len(df) > 0:
            raw_p_df, norm_p_df, p_meta = _extract_param_frame(df, defn)
            bayes_mask = df["is_valid_bayes"].to_numpy(dtype=bool)
            fail_mask = ((df["stage"] == "bayesian") & (~df["is_valid_bayes"])).to_numpy(dtype=bool)
            adj_mask = df["is_valid_adjoint"].to_numpy(dtype=bool)

            b_best_pos = int(bayes_ok["cl_fm"].idxmin()) if b_ok > 0 else None
            a_best_pos = int(adj_acc["objective"].idxmin()) if len(adj_acc) > 0 else None
            y_log_cl = df.loc[bayes_mask, "log10_cl_fm"].to_numpy(dtype=float)

            for p in raw_p_df.columns:
                lo, hi, def_v = p_meta[p]
                span = hi - lo if hi > lo else 1.0
                vals_ok = _finite_array(raw_p_df.loc[bayes_mask, p])
                norm_ok = _finite_array(norm_p_df.loc[bayes_mask, p])
                norm_fail = _finite_array(norm_p_df.loc[fail_mask, p])

                p_raw_stats = describe_array(vals_ok, prefix="")
                p_norm_stats = describe_array(norm_ok, prefix="norm_")
                cov_pct = (
                    100.0 * (p_raw_stats["max"] - p_raw_stats["min"]) / span
                    if p_raw_stats["count"] > 0
                    else float("nan")
                )

                b_best_v = float(raw_p_df.loc[b_best_pos, p]) if b_best_pos is not None else float("nan")
                b_best_n = float(norm_p_df.loc[b_best_pos, p]) if b_best_pos is not None else float("nan")
                a_best_v = float(raw_p_df.loc[a_best_pos, p]) if a_best_pos is not None else float("nan")
                a_best_n = float(norm_p_df.loc[a_best_pos, p]) if a_best_pos is not None else float("nan")

                shift_abs = (
                    abs(a_best_v - b_best_v)
                    if math.isfinite(a_best_v) and math.isfinite(b_best_v)
                    else float("nan")
                )
                shift_norm_pct = (
                    100.0 * abs(a_best_n - b_best_n)
                    if math.isfinite(a_best_n) and math.isfinite(b_best_n)
                    else float("nan")
                )

                # Spearman correlation between parameter and log10(CL_FM) over valid Bayesian evals
                if vals_ok.size >= 5 and y_log_cl.size == vals_ok.size and np.std(vals_ok) > 1e-12 and np.std(y_log_cl) > 1e-12:
                    sp_r, sp_p = scipy_stats.spearmanr(vals_ok, y_log_cl)
                    sp_r, sp_p = float(sp_r), float(sp_p)
                else:
                    sp_r, sp_p = float("nan"), float("nan")

                fail_norm_shift = (
                    float(np.mean(norm_fail) - np.mean(norm_ok))
                    if norm_fail.size >= 3 and norm_ok.size >= 3
                    else float("nan")
                )

                adj_vals = _finite_array(raw_p_df.loc[adj_mask, p])
                adj_p_std = float(np.std(adj_vals, ddof=1)) if adj_vals.size > 1 else float("nan")

                param_rows.append(
                    dict(
                        design_name=dname,
                        short_name=short_name,
                        parameter=p,
                        bound_lo=lo,
                        bound_hi=hi,
                        bound_span=span,
                        default_value=def_v,
                        n_valid_bayes=p_raw_stats["count"],
                        mean=p_raw_stats["mean"],
                        std=p_raw_stats["std"],
                        median=p_raw_stats["median"],
                        q25=p_raw_stats["q25"],
                        q75=p_raw_stats["q75"],
                        iqr=p_raw_stats["iqr"],
                        min=p_raw_stats["min"],
                        max=p_raw_stats["max"],
                        norm_mean=p_norm_stats["norm_mean"],
                        norm_std=p_norm_stats["norm_std"],
                        norm_median=p_norm_stats["norm_median"],
                        norm_q25=p_norm_stats["norm_q25"],
                        norm_q75=p_norm_stats["norm_q75"],
                        norm_p05=p_norm_stats["norm_p05"],
                        norm_p95=p_norm_stats["norm_p95"],
                        norm_iqr=p_norm_stats["norm_iqr"],
                        norm_coverage_pct=cov_pct,
                        fail_vs_ok_norm_mean_diff=fail_norm_shift,
                        bayes_best_val=b_best_v,
                        bayes_best_norm=b_best_n,
                        adjoint_best_val=a_best_v,
                        adjoint_best_norm=a_best_n,
                        bayes_to_adj_shift_abs=shift_abs,
                        bayes_to_adj_shift_norm_pct=shift_norm_pct,
                        adjoint_std=adj_p_std,
                        spearman_r_vs_log10_cl=sp_r,
                        spearman_p_value=sp_p,
                    )
                )

    by_design_df = pd.DataFrame(by_design_rows)
    param_df = pd.DataFrame(param_rows)

    # --- Overall pooled & cross-design statistics ---
    all_df = campaign_data["all_logs_df"]
    active_b_df = by_design_df[by_design_df["bayes_total_evals"] > 0] if len(by_design_df) else by_design_df
    active_a_df = by_design_df[by_design_df["adj_total_evals"] > 0] if len(by_design_df) else by_design_df

    pooled_bayes_ok = all_df[all_df["is_valid_bayes"]] if len(all_df) else all_df
    pooled_adj_eval = all_df[all_df["is_eval_adjoint"]] if len(all_df) else all_df

    pooled_b_cl = describe_array(pooled_bayes_ok["cl_fm"], prefix="") if len(pooled_bayes_ok) else describe_array([])
    pooled_b_log = describe_array(pooled_bayes_ok["log10_cl_fm"], prefix="") if len(pooled_bayes_ok) else describe_array([])
    pooled_a_cl = describe_array(pooled_adj_eval["cl_fm"], prefix="") if len(pooled_adj_eval) else describe_array([])
    pooled_a_log = describe_array(pooled_adj_eval["log10_cl_fm"], prefix="") if len(pooled_adj_eval) else describe_array([])
    pooled_a_hom = describe_array(pooled_adj_eval["cl_hom"], prefix="") if len(pooled_adj_eval) else describe_array([])
    pooled_a_homer = describe_array(pooled_adj_eval["homer"], prefix="") if len(pooled_adj_eval) else describe_array([])

    total_b = int(by_design_df["bayes_total_evals"].sum()) if len(by_design_df) else 0
    total_b_ok = int(by_design_df["bayes_ok_evals"].sum()) if len(by_design_df) else 0
    total_a_acc = int(by_design_df["adj_accepted_evals"].sum()) if len(by_design_df) else 0
    total_a_rej = int(by_design_df["adj_rejected_evals"].sum()) if len(by_design_df) else 0

    bayes_stds = _finite_array(active_b_df["bayes_log10_cl_std"]) if len(active_b_df) else np.array([])
    adj_stds = _finite_array(active_a_df["adj_log10_cl_std"]) if len(active_a_df) else np.array([])
    between_best = _finite_array(active_b_df["bayes_best_cl_fm"]) if len(active_b_df) else np.array([])
    between_best = between_best[between_best > 0]

    overall_rows = [
        dict(scope="campaign_counts", metric="total_discovered_designs", value=len(design_names)),
        dict(scope="campaign_counts", metric="active_designs_with_data", value=len(campaign_data["active_designs"])),
        dict(scope="campaign_counts", metric="adjoint_active_designs", value=len(active_a_df)),
        dict(scope="campaign_counts", metric="pending_designs", value=len(campaign_data["pending_designs"])),
        dict(scope="campaign_counts", metric="total_logged_evaluations", value=int(len(all_df))),
        dict(scope="campaign_counts", metric="total_compute_hours", value=float(by_design_df["total_compute_hours"].sum()) if len(by_design_df) else 0.0),
        dict(scope="campaign_rates", metric="pooled_bayesian_success_rate_pct", value=(100.0 * total_b_ok / total_b) if total_b else float("nan")),
        dict(scope="campaign_rates", metric="pooled_adjoint_acceptance_rate_pct", value=(100.0 * total_a_acc / (total_a_acc + total_a_rej)) if (total_a_acc + total_a_rej) else float("nan")),
        dict(scope="bayesian_pooled_cl_fm", metric="mean_db_km", value=pooled_b_cl["mean"]),
        dict(scope="bayesian_pooled_cl_fm", metric="std_db_km", value=pooled_b_cl["std"]),
        dict(scope="bayesian_pooled_cl_fm", metric="cv_raw", value=pooled_b_cl["cv"]),
        dict(scope="bayesian_pooled_cl_fm", metric="median_db_km", value=pooled_b_cl["median"]),
        dict(scope="bayesian_pooled_cl_fm", metric="iqr_db_km", value=pooled_b_cl["iqr"]),
        dict(scope="bayesian_pooled_cl_fm", metric="min_db_km", value=pooled_b_cl["min"]),
        dict(scope="bayesian_pooled_cl_fm", metric="max_db_km", value=pooled_b_cl["max"]),
        dict(scope="bayesian_pooled_log10_cl_fm", metric="mean", value=pooled_b_log["mean"]),
        dict(scope="bayesian_pooled_log10_cl_fm", metric="std", value=pooled_b_log["std"]),
        dict(scope="bayesian_pooled_log10_cl_fm", metric="median", value=pooled_b_log["median"]),
        dict(scope="bayesian_pooled_log10_cl_fm", metric="iqr", value=pooled_b_log["iqr"]),
        dict(scope="bayesian_pooled_log10_cl_fm", metric="mad", value=pooled_b_log["mad"]),
        dict(scope="adjoint_pooled_cl_fm", metric="mean_db_km", value=pooled_a_cl["mean"]),
        dict(scope="adjoint_pooled_cl_fm", metric="std_db_km", value=pooled_a_cl["std"]),
        dict(scope="adjoint_pooled_log10_cl_fm", metric="std", value=pooled_a_log["std"]),
        dict(scope="adjoint_pooled_cl_hom", metric="median_db_km", value=pooled_a_hom["median"]),
        dict(scope="adjoint_pooled_cl_hom", metric="iqr_db_km", value=pooled_a_hom["iqr"]),
        dict(scope="adjoint_pooled_homer", metric="median", value=pooled_a_homer["median"]),
        dict(scope="adjoint_pooled_homer", metric="iqr", value=pooled_a_homer["iqr"]),
        dict(scope="cross_design_variation", metric="between_design_bayes_best_log10_cl_std", value=float(np.std(np.log10(between_best), ddof=1)) if between_best.size > 1 else float("nan")),
        dict(scope="cross_design_variation", metric="within_design_mean_bayes_log10_cl_std", value=float(np.mean(bayes_stds)) if bayes_stds.size > 0 else float("nan")),
        dict(scope="cross_design_variation", metric="within_design_mean_adjoint_log10_cl_std", value=float(np.mean(adj_stds)) if adj_stds.size > 0 else float("nan")),
    ]
    overall_df = pd.DataFrame(overall_rows)

    by_design_df.to_csv(data_dir / "statistical_summary_by_design.csv", index=False)
    overall_df.to_csv(data_dir / "statistical_summary_overall.csv", index=False)
    param_df.to_csv(data_dir / "parameter_variation_summary.csv", index=False)

    return dict(
        by_design_df=by_design_df,
        overall_df=overall_df,
        param_df=param_df,
    )


def _fmt(val, fmt_str: str = ".4g", fallback: str = "-") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return fallback
    try:
        return format(val, fmt_str)
    except Exception:
        return fallback


def print_statistical_report(campaign_data: dict, stats_bundle: dict):
    """Print structured convergence and statistical variability tables to stdout."""
    by_df: pd.DataFrame = stats_bundle["by_design_df"]
    param_df: pd.DataFrame = stats_bundle["param_df"]
    n_total = len(campaign_data["design_names"])
    n_active = len(campaign_data["active_designs"])
    n_pending = len(campaign_data["pending_designs"])

    print("\n" + "=" * 124)
    print(f"1. CAMPAIGN OVERVIEW & CONVERGENCE SUMMARY ({n_active}/{n_total} active designs, {n_pending} pending)")
    print("=" * 124)
    print(
        f"{'Design':<27} | {'Stage':<9} | {'Bayes OK/Tot':<12} | {'Bayes CL: 1st -> Best':<22} | "
        f"{'Adj Acc/Tot':<11} | {'Adj J: Init -> Best':<20} | {'HOMER Gain':<11}"
    )
    print("-" * 124)
    for _, r in by_df.iterrows():
        b_cnt = f"{int(r['bayes_ok_evals'])}/{int(r['bayes_total_evals'])}" if r["bayes_total_evals"] > 0 else "0/0"
        if r["bayes_ok_evals"] > 0:
            b_prog = f"{_fmt(r['bayes_first_cl_fm'], '.3g')} -> {_fmt(r['bayes_best_cl_fm'], '.4g')}"
        else:
            b_prog = "-"
        a_cnt = f"{int(r['adj_accepted_evals'])}/{int(r['adj_total_evals'])}" if r["adj_total_evals"] > 0 else "-"
        if r["adj_total_evals"] > 0 and math.isfinite(r["adj_best_obj"]):
            a_prog = f"{_fmt(r['adj_initial_obj'], '.3f')} -> {_fmt(r['adj_best_obj'], '.3f')}"
        else:
            a_prog = "-"
        if math.isfinite(r["adj_best_homer"]):
            h_str = f"{_fmt(r['adj_initial_homer'], '.1f')}->{_fmt(r['adj_best_homer'], '.1f')}"
        else:
            h_str = "-"
        print(
            f"{r['short_name']:<27} | {str(r['campaign_stage']):<9} | {b_cnt:<12} | "
            f"{b_prog:<22} | {a_cnt:<11} | {a_prog:<20} | {h_str:<11}"
        )

    active_rows = by_df[by_df["bayes_ok_evals"] > 0]
    if len(active_rows) > 0:
        print("\n" + "=" * 124)
        print("2. STATISTICAL VARIABILITY & DISPERSION OF CONFINEMENT LOSS (CL_FM [dB/km] & log10(CL_FM))")
        print("=" * 124)
        print(
            f"{'Design':<27} | {'Raw Mean ± SD (CV)':<26} | {'Raw Med [IQR]':<19} | "
            f"{'log10 Mean±SD':<14} | {'log10 IQR':<9} | {'Span (OOM)':<10} | {'Q4/Q1 IQR':<9}"
        )
        print("-" * 124)
        for _, r in active_rows.iterrows():
            raw_ms = f"{_fmt(r['bayes_cl_mean'], '.3g')}±{_fmt(r['bayes_cl_std'], '.3g')} ({_fmt(r['bayes_cl_cv'], '.2f')})"
            raw_mi = f"{_fmt(r['bayes_cl_median'], '.3g')} [{_fmt(r['bayes_cl_iqr'], '.3g')}]"
            l_ms = f"{_fmt(r['bayes_log10_cl_mean'], '.2f')}±{_fmt(r['bayes_log10_cl_std'], '.2f')}"
            l_iqr = _fmt(r["bayes_log10_cl_iqr"], ".3f")
            oom = f"{_fmt(r['bayes_cl_orders_of_magnitude'], '.2f')} dec"
            q_rat = _fmt(r["bayes_q4_over_q1_iqr_ratio"], ".2f") + "x" if math.isfinite(r["bayes_q4_over_q1_iqr_ratio"]) else "-"
            print(
                f"{r['short_name']:<27} | {raw_ms:<26} | {raw_mi:<19} | "
                f"{l_ms:<14} | {l_iqr:<9} | {oom:<10} | {q_rat:<9}"
            )

        print("\n" + "=" * 124)
        print("3. SOLVER RELIABILITY, RUNTIME VARIABILITY & ADJOINT REFINEMENT")
        print("=" * 124)
        print(
            f"{'Design':<27} | {'Bayes OK%':<9} | {'Unres%':<7} | {'ResLim%':<8} | "
            f"{'Bayes Time (s) μ±σ':<19} | {'Adj Time (s) μ±σ':<18} | {'Adj CL Red%':<11} | {'Total Hrs':<9}"
        )
        print("-" * 124)
        for _, r in active_rows.iterrows():
            btot = max(int(r["bayes_total_evals"]), 1)
            okp = f"{r['bayes_ok_rate_pct']:.1f}%"
            unrp = f"{100.0 * r['bayes_unresolved_modes'] / btot:.1f}%"
            rlp = f"{100.0 * r['bayes_resource_limit'] / btot:.1f}%"
            bt_s = f"{_fmt(r['bayes_elapsed_mean'], '.1f')}±{_fmt(r['bayes_elapsed_std'], '.1f')}"
            at_s = (
                f"{_fmt(r['adj_elapsed_mean'], '.1f')}±{_fmt(r['adj_elapsed_std'], '.1f')}"
                if r["adj_total_evals"] > 0
                else "-"
            )
            ared = f"{r['adj_cl_fm_reduction_pct']:+.1f}%" if math.isfinite(r["adj_cl_fm_reduction_pct"]) else "-"
            thrs = f"{r['total_compute_hours']:.2f}h"
            print(
                f"{r['short_name']:<27} | {okp:<9} | {unrp:<7} | {rlp:<8} | "
                f"{bt_s:<19} | {at_s:<18} | {ared:<11} | {thrs:<9}"
            )

    if len(param_df) > 0:
        print("\n" + "=" * 124)
        print("4. TOP GEOMETRIC PARAMETERS BY LOSS SENSITIVITY (|Spearman r| vs log10(CL_FM)) & NORMALIZED VARIANCE")
        print("=" * 124)
        print(
            f"{'Design':<27} | {'Parameter':<14} | {'Norm SD':<8} | {'Norm IQR':<8} | "
            f"{'Cover%':<7} | {'Spearman r':<10} | {'Bayes -> Adj Shift':<20}"
        )
        print("-" * 124)
        for dname, grp in param_df.groupby("design_name", sort=False):
            sub = grp.copy()
            sub["_abs_r"] = sub["spearman_r_vs_log10_cl"].abs().fillna(-1.0)
            top = sub.sort_values(["_abs_r", "norm_std"], ascending=False).head(3)
            for _, r in top.iterrows():
                sh = (
                    f"{_fmt(r['bayes_best_val'], '.4g')} -> {_fmt(r['adjoint_best_val'], '.4g')}"
                    if math.isfinite(r["adjoint_best_val"])
                    else f"{_fmt(r['bayes_best_val'], '.4g')} (Bayes)"
                )
                print(
                    f"{r['short_name']:<27} | {r['parameter']:<14} | {_fmt(r['norm_std'], '.3f'):<8} | "
                    f"{_fmt(r['norm_iqr'], '.3f'):<8} | {_fmt(r['norm_coverage_pct'], '.1f'):<7} | "
                    f"{_fmt(r['spearman_r_vs_log10_cl'], '+.3f'):<10} | {sh:<20}"
                )
    print("=" * 124 + "\n")
