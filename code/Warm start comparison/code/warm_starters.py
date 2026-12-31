"""Warm-starter predictors and offline evaluation on the exact General GNN LODO split.

Compares four warm starters for predicting the real effective index Re(n_eff):
  1. `marcatili`: Circular Marcatili-Schmeltzer capillary estimate using the inscribed core
     radius (`graph_builder.capillary_shift_guess`).
  2. `raycast`: Existing azimuthal L^-3 ray-cast effective-radius estimate, reusing the
     project's exact `graph_builder._compute_raycast_invariants` and
     `gnn_model._compute_prior_delta_01` (and `gnn_model.BESSEL_RATIO_SQ` for LP_11).
  3. `ridge`: Ridge regressor predicting an additive correction to the ray-cast real
     effective index from the existing 16 global geometry descriptors (`GLOBAL_FEATURE_COLS`).
     Both `StandardScaler` and `Ridge` are fit strictly on `train_seen`, and regularization
     `alpha` is selected strictly on `val_seen`, using the exact same split as `General_GNN`.
  4. `gnn`: Trained `General_GNN` (`GNN/models/gnn_General_All_Designs.pt`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
PROJECT_ROOT = WS_ROOT.parent
GNN_CODE_DIR = PROJECT_ROOT / "GNN" / "code"
TR_CODE_DIR = PROJECT_ROOT / "Time reduction" / "code"
FEM_DIR = TR_CODE_DIR / "fem"

for _p in (str(GNN_CODE_DIR), str(TR_CODE_DIR), str(FEM_DIR), str(THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gnn_model import (  # noqa: E402
    ARHCFGraphNet,
    BESSEL_RATIO_SQ,
    GraphStandardScaler,
    NEFF_DELTA_SCALE,
    _compute_prior_delta_01,
)
from graph_builder import (  # noqa: E402
    GLOBAL_FEATURE_COLS,
    U01_BESSEL_ROOT,
    U11_BESSEL_ROOT,
    _compute_raycast_invariants,
    build_ar_hcf_graph,
    capillary_shift_guess,
    resolve_design_layout,
)
from trainer import (  # noqa: E402
    build_dataset_records,
    predict_records,
    stratified_split_records,
)

METHOD_ORDER = ("marcatili", "raycast", "ridge", "gnn")
METHOD_LABELS = {
    "marcatili": "Marcatili-Schmeltzer",
    "raycast": "Ray-Cast Eff. Radius",
    "ridge": "Ridge (Global + Ray-Cast)",
    "gnn": "General GNN",
}
METHOD_SHORT_LABELS = {
    "marcatili": "Marcatili",
    "raycast": "Ray-Cast",
    "ridge": "Ridge",
    "gnn": "GNN",
}

DEFAULT_ALPHA_GRID = np.logspace(-6, 6, 97)
REPO_ROOT = THIS_DIR.parents[2]
SIMULATION_DESIGNS_DIR = Path(os.environ.get("ARHCF_DESIGNS_DIR", str(REPO_ROOT / "designs")))
LOCAL_DESIGNS_DIR = PROJECT_ROOT / "Designs"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_all_design_definitions() -> dict[str, dict]:
    """Load all `geometry.json` definitions from `designs/`."""
    defs: dict[str, dict] = {}
    for base in (LOCAL_DESIGNS_DIR, SIMULATION_DESIGNS_DIR):
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            gp = d / "geometry.json"
            if d.is_dir() and gp.is_file():
                defs[d.name] = json.loads(gp.read_text(encoding="utf-8"))
    if not defs:
        raise FileNotFoundError("No design geometry.json files found.")
    return defs


def raycast_neff_lp01_from_graph(wl_um: float, rc_um: float, nguess_01: float, graph: dict) -> float:
    """Reuse the project's exact `_compute_prior_delta_01` to obtain the ray-cast LP_01 n_eff."""
    item = {
        "wavelength_um": float(wl_um),
        "core_radius_um": float(rc_um),
        "nguess_lp01": float(nguess_01),
        "graph": graph,
    }
    return float(nguess_01) + float(_compute_prior_delta_01(item))


def raycast_neff_lp11_from_graph(wl_um: float, rc_um: float, nguess_01: float, nguess_11: float, graph: dict) -> float:
    """Reuse `_compute_prior_delta_01` and `BESSEL_RATIO_SQ` for the ray-cast LP_11 n_eff prior."""
    item = {
        "wavelength_um": float(wl_um),
        "core_radius_um": float(rc_um),
        "nguess_lp01": float(nguess_01),
        "graph": graph,
    }
    return float(nguess_11) + float(BESSEL_RATIO_SQ) * float(_compute_prior_delta_01(item))


def load_general_gnn_and_split(
    gnn_dir: Path,
) -> tuple[dict, ARHCFGraphNet, GraphStandardScaler, dict[str, list[dict]], dict]:
    """Load `gnn_General_All_Designs.pt` and reconstruct its exact train/val/test/unseen split."""
    import torch

    gnn_dir = Path(gnn_dir)
    ckpt_path = gnn_dir / "models" / "gnn_General_All_Designs.pt"
    clean_csv = gnn_dir / "data" / "all_evaluations_clean.csv"
    split_csv = gnn_dir / "data" / "general_gnn_split.csv"

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing General GNN checkpoint: {ckpt_path}")
    if not clean_csv.is_file():
        raise FileNotFoundError(f"Missing cleaned dataset CSV: {clean_csv}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = dict(ckpt.get("metadata") or {})
    raw_left_out = meta.get("left_out_designs")
    if raw_left_out:
        left_out_designs = sorted(str(d) for d in raw_left_out)
    else:
        left_out_designs = [str(meta["left_out_design"])]
    left_out_set = set(left_out_designs)
    left_out_design = left_out_designs[0]
    split_seed = int(meta.get("split_seed", 42))

    model = ARHCFGraphNet(hidden_dim=96, num_layers=3, dropout=0.08)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    scaler = GraphStandardScaler.from_state_dict(ckpt["scaler_state_dict"])

    definitions = load_all_design_definitions()
    clean_df = pd.read_csv(clean_csv, low_memory=False)
    all_records = build_dataset_records(definitions, clean_df)

    used_persisted_split = False
    if split_csv.is_file():
        sp_df = pd.read_csv(split_csv)
        unseen_in_file = sorted(sp_df.loc[sp_df["split"] == "unseen_all", "design_name"].unique().tolist())
        if len(sp_df) == len(all_records) and unseen_in_file == left_out_designs:
            by_key = {(r["design_name"], r["stage"], r["evaluation_id"]): r for r in all_records}
            train_seen, val_seen, test_seen, unseen_all, unseen_test = [], [], [], [], []
            all_matched = True
            for _, sr in sp_df.iterrows():
                key = (str(sr["design_name"]), str(sr["stage"]), int(sr["evaluation_id"]))
                rec = by_key.get(key)
                if rec is None:
                    all_matched = False
                    break
                sp = str(sr["split"])
                if sp == "train_seen":
                    train_seen.append(rec)
                elif sp == "val_seen":
                    val_seen.append(rec)
                elif sp == "test_seen":
                    test_seen.append(rec)
                elif sp == "unseen_all":
                    unseen_all.append(rec)
                    if bool(sr.get("in_unseen_test", False)):
                        unseen_test.append(rec)
            if all_matched:
                used_persisted_split = True

    if not used_persisted_split:
        train_all, val_all, test_all = stratified_split_records(all_records, seed=split_seed)
        train_seen = [r for r in train_all if r["design_name"] not in left_out_set]
        val_seen = [r for r in val_all if r["design_name"] not in left_out_set]
        test_seen = [r for r in test_all if r["design_name"] not in left_out_set]
        unseen_all = [r for r in all_records if r["design_name"] in left_out_set]
        unseen_test = [r for r in test_all if r["design_name"] in left_out_set]

    # Strict parity assertions against the saved General GNN checkpoint metadata
    expected = {
        "n_train": len(train_seen),
        "n_val": len(val_seen),
        "n_test_seen": len(test_seen),
        "n_unseen_total": len(unseen_all),
    }
    for k, got in expected.items():
        if k in meta and int(meta[k]) != got:
            raise RuntimeError(
                f"Split mismatch against {ckpt_path.name}: metadata[{k!r}]={meta[k]} != reconstructed {got}. "
                "Re-run `GNN/main.py` so checkpoint, clean dataset, and split are synchronized."
            )

    # Disjointness sanity check (no leakage between seen train/val/test and unseen topology)
    tr_keys = {(r["design_name"], r["stage"], r["evaluation_id"]) for r in train_seen}
    va_keys = {(r["design_name"], r["stage"], r["evaluation_id"]) for r in val_seen}
    te_keys = {(r["design_name"], r["stage"], r["evaluation_id"]) for r in test_seen}
    un_keys = {(r["design_name"], r["stage"], r["evaluation_id"]) for r in unseen_all}
    assert tr_keys.isdisjoint(va_keys) and tr_keys.isdisjoint(te_keys) and va_keys.isdisjoint(te_keys)
    assert tr_keys.isdisjoint(un_keys) and va_keys.isdisjoint(un_keys) and te_keys.isdisjoint(un_keys)

    splits = {
        "train_seen": train_seen,
        "val_seen": val_seen,
        "test_seen": test_seen,
        "unseen_all": unseen_all,
        "unseen_test": unseen_test,
    }
    n_unseen_per_design = {
        d: sum(1 for r in unseen_all if r["design_name"] == d) for d in left_out_designs
    }
    info = {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": file_sha256(ckpt_path),
        "left_out_design": left_out_design,
        "left_out_designs": left_out_designs,
        "n_unseen_per_design": n_unseen_per_design,
        "split_seed": split_seed,
        "used_persisted_split": used_persisted_split,
        **expected,
        "n_unseen_test": len(unseen_test),
        "n_total_records": len(all_records),
    }
    return definitions, model, scaler, splits, info


def _extract_mode_arrays(records: list[dict], mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(X_global, y_true, y_marcatili, y_raycast)` filtered to finite `y_true` in float64."""
    xs, ys, ym, yr = [], [], [], []
    for r in records:
        g = r["graph"]
        wl = float(r["wavelength_um"])
        rc = float(r["core_radius_um"])
        n01 = float(r["nguess_lp01"])
        n11 = float(r["nguess_lp11"])
        if mode == "lp01":
            yt = float(r["lp01_neff_re"])
            if not math.isfinite(yt):
                continue
            ym_val = n01
            yr_val = raycast_neff_lp01_from_graph(wl, rc, n01, g)
        elif mode == "lp11":
            yt = float(r["lp11_neff_re"])
            if not math.isfinite(yt):
                continue
            ym_val = n11
            yr_val = raycast_neff_lp11_from_graph(wl, rc, n01, n11, g)
        else:
            raise ValueError(f"Unknown mode: {mode!r}")
        xs.append(np.asarray(g["global_features"], dtype=np.float64))
        ys.append(yt)
        ym.append(ym_val)
        yr.append(yr_val)

    if not xs:
        return (
            np.zeros((0, len(GLOBAL_FEATURE_COLS)), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )
    return (
        np.vstack(xs),
        np.asarray(ys, dtype=np.float64),
        np.asarray(ym, dtype=np.float64),
        np.asarray(yr, dtype=np.float64),
    )


def fit_ridge_residual_model(
    train_recs: list[dict],
    val_recs: list[dict],
    mode: str,
    alpha_grid: np.ndarray = DEFAULT_ALPHA_GRID,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Fit `StandardScaler` + `Ridge` strictly on `train_recs` and select `alpha` on `val_recs`.

    Predicts the residual correction `y_true - y_raycast` from `GLOBAL_FEATURE_COLS` (16 features).
    Target residuals are divided by `NEFF_DELTA_SCALE` (1e-4) during fitting for numerical
    conditioning and rescaled back when stored and applied.
    """
    X_tr, y_tr, _, r_tr = _extract_mode_arrays(train_recs, mode)
    X_va, y_va, _, r_va = _extract_mode_arrays(val_recs, mode)
    if len(X_tr) < 5:
        raise RuntimeError(f"Not enough finite {mode} training samples for Ridge ({len(X_tr)}).")

    res_tr = y_tr - r_tr
    res_va = y_va - r_va

    scaler = StandardScaler()
    Z_tr = scaler.fit_transform(X_tr)
    Z_va = scaler.transform(X_va) if len(X_va) > 0 else np.zeros((0, X_tr.shape[1]), dtype=np.float64)

    scale_y = float(NEFF_DELTA_SCALE)
    res_tr_s = res_tr / scale_y

    cv_rows = []
    best_alpha = float(alpha_grid[0])
    best_val_rmse = float("inf")
    best_model: Ridge | None = None

    for alpha in alpha_grid:
        a_val = float(alpha)
        reg = Ridge(alpha=a_val, fit_intercept=True, solver="cholesky")
        reg.fit(Z_tr, res_tr_s)

        pred_tr = reg.predict(Z_tr) * scale_y
        err_tr = pred_tr - res_tr
        tr_rmse = float(np.sqrt(np.mean(err_tr ** 2)))
        tr_mae = float(np.mean(np.abs(err_tr)))

        if len(Z_va) > 0:
            pred_va = reg.predict(Z_va) * scale_y
            err_va = pred_va - res_va
            va_rmse = float(np.sqrt(np.mean(err_va ** 2)))
            va_mae = float(np.mean(np.abs(err_va)))
        else:
            va_rmse, va_mae = tr_rmse, tr_mae

        cv_rows.append(
            dict(
                mode=mode,
                alpha=a_val,
                train_rmse=tr_rmse,
                train_mae=tr_mae,
                val_rmse=va_rmse,
                val_mae=va_mae,
                selected=False,
            )
        )
        if va_rmse < best_val_rmse:
            best_val_rmse = va_rmse
            best_alpha = a_val
            best_model = reg

    assert best_model is not None
    cv_df = pd.DataFrame(cv_rows)
    best_idx = int(cv_df["val_rmse"].idxmin())
    cv_df.loc[best_idx, "selected"] = True
    best_mae_alpha = float(cv_df.loc[int(cv_df["val_mae"].idxmin()), "alpha"])

    coef_raw = np.asarray(best_model.coef_, dtype=np.float64) * scale_y
    intercept_raw = float(best_model.intercept_) * scale_y
    # Ensure constant (zero-variance) features have strictly zero standardized coefficient
    is_const = np.asarray(scaler.var_, dtype=np.float64) <= 1e-18
    coef_raw[is_const] = 0.0

    coef_rows = []
    for fname, c_val, mu, sd, cst in zip(
        GLOBAL_FEATURE_COLS, coef_raw, scaler.mean_, scaler.scale_, is_const
    ):
        coef_rows.append(
            dict(
                mode=mode,
                feature=fname,
                coef_neff_per_sd=float(c_val),
                coef_ppm_per_sd=float(c_val * 1e6),
                abs_coef_ppm_per_sd=float(abs(c_val) * 1e6),
                train_mean=float(mu),
                train_std=0.0 if cst else float(sd),
                is_constant=bool(cst),
            )
        )
    coef_df = pd.DataFrame(coef_rows)

    artifact = dict(
        mode=mode,
        feature_cols=list(GLOBAL_FEATURE_COLS),
        selection_criterion="val_rmse",
        alpha=float(best_alpha),
        best_val_rmse=float(cv_df.loc[best_idx, "val_rmse"]),
        best_val_mae=float(cv_df.loc[best_idx, "val_mae"]),
        best_mae_alpha=best_mae_alpha,
        n_train=int(len(X_tr)),
        n_val=int(len(X_va)),
        scaler_mean=[float(v) for v in scaler.mean_],
        scaler_scale=[float(v) for v in scaler.scale_],
        scaler_var=[float(v) for v in scaler.var_],
        coef_neff=[float(v) for v in coef_raw],
        intercept_neff=float(intercept_raw),
    )
    return artifact, cv_df, coef_df


def predict_ridge_correction(artifact: dict, global_features: np.ndarray) -> np.ndarray:
    """Apply a serialized standardized Ridge correction model to `(N, 16)` or `(16,)` features."""
    X = np.asarray(global_features, dtype=np.float64)
    single = X.ndim == 1
    if single:
        X = X[None, :]
    mean = np.asarray(artifact["scaler_mean"], dtype=np.float64)
    scale = np.asarray(artifact["scaler_scale"], dtype=np.float64)
    coef = np.asarray(artifact["coef_neff"], dtype=np.float64)
    intercept = float(artifact["intercept_neff"])
    Z = (X - mean) / scale
    out = Z @ coef + intercept
    return float(out[0]) if single else out


def _bootstrap_mae_ci(abs_err: np.ndarray, n_boot: int = 800, seed: int = 42) -> tuple[float, float]:
    if len(abs_err) < 3:
        m = float(np.mean(abs_err)) if len(abs_err) else float("nan")
        return m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(abs_err), size=(n_boot, len(abs_err)))
    vals = np.mean(abs_err[idx], axis=1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-18)


def _wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    if len(diff) < 5 or np.all(np.abs(diff) < 1e-15):
        return float("nan")
    try:
        return float(stats.wilcoxon(a[mask], b[mask], zero_method="wilcox").pvalue)
    except Exception:
        return float("nan")


def _summarize_offline_subset(
    df: pd.DataFrame,
    split_label: str,
    mode: str,
    subset_label: str,
) -> list[dict]:
    if mode == "lp01":
        tcol = "true_lp01_neff_re"
        pcols = {
            "marcatili": "pred_marcatili_lp01",
            "raycast": "pred_raycast_lp01",
            "ridge": "pred_ridge_lp01",
            "gnn": "pred_gnn_lp01",
        }
    else:
        tcol = "true_lp11_neff_re"
        pcols = {
            "marcatili": "pred_marcatili_lp11",
            "raycast": "pred_raycast_lp11",
            "ridge": "pred_ridge_lp11",
            "gnn": "pred_gnn_lp11_target",
        }

    sub = df[df[tcol].notna()].copy()
    if len(sub) == 0:
        return []
    y_t = sub[tcol].to_numpy(dtype=np.float64)
    err_marc = np.abs(sub[pcols["marcatili"]].to_numpy(dtype=np.float64) - y_t)
    mae_marc = float(np.mean(err_marc))
    err_gnn = np.abs(sub[pcols["gnn"]].to_numpy(dtype=np.float64) - y_t)

    rows = []
    for m in METHOD_ORDER:
        y_p = sub[pcols[m]].to_numpy(dtype=np.float64)
        signed = y_p - y_t
        ae = np.abs(signed)
        mae = float(np.mean(ae))
        ci_lo, ci_hi = _bootstrap_mae_ci(ae)
        p_vs_gnn = _wilcoxon_p(ae, err_gnn) if m != "gnn" else float("nan")
        gnn_win_pct = 100.0 * float(np.mean(err_gnn < ae)) if m != "gnn" else float("nan")
        rows.append(
            dict(
                split=split_label,
                mode=mode,
                subset=subset_label,
                method=m,
                method_label=METHOD_LABELS[m],
                n=int(len(sub)),
                mae=mae,
                mae_ci95_lo=ci_lo,
                mae_ci95_hi=ci_hi,
                rmse=float(np.sqrt(np.mean(signed ** 2))),
                median_ae=float(np.median(ae)),
                iqr_ae=float(np.percentile(ae, 75) - np.percentile(ae, 25)),
                p95_ae=float(np.percentile(ae, 95)),
                max_ae=float(np.max(ae)),
                bias_mean=float(np.mean(signed)),
                bias_median=float(np.median(signed)),
                r2=_r2(y_t, y_p),
                gain_vs_marcatili=mae_marc / max(mae, 1e-12),
                wilcoxon_p_vs_gnn=p_vs_gnn,
                gnn_closer_pct=gnn_win_pct,
            )
        )
    return rows


def evaluate_offline_warm_starters(
    model: ARHCFGraphNet,
    scaler: GraphStandardScaler,
    splits: dict[str, list[dict]],
    ridge_01: dict,
    ridge_11: dict | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute offline predictions on `test_seen` and `unseen_all` plus a summary metrics table."""

    def _build_pred_df(recs: list[dict], unseen_test_keys: set | None = None) -> pd.DataFrame:
        gnn_df = predict_records(model, scaler, recs)
        X_g = np.vstack([np.asarray(r["graph"]["global_features"], dtype=np.float64) for r in recs])
        corr_01 = predict_ridge_correction(ridge_01, X_g)
        corr_11 = predict_ridge_correction(ridge_11, X_g) if ridge_11 is not None else np.zeros(len(recs))

        rows = []
        for i, r in enumerate(recs):
            g = r["graph"]
            wl = float(r["wavelength_um"])
            rc = float(r["core_radius_um"])
            n01 = float(r["nguess_lp01"])
            n11 = float(r["nguess_lp11"])
            rc01 = raycast_neff_lp01_from_graph(wl, rc, n01, g)
            rc11 = raycast_neff_lp11_from_graph(wl, rc, n01, n11, g)
            gr = gnn_df.iloc[i]
            key = (r["design_name"], r["stage"], r["evaluation_id"])
            rows.append(
                dict(
                    design_name=r["design_name"],
                    stage=r["stage"],
                    evaluation_id=r["evaluation_id"],
                    in_unseen_test=(key in unseen_test_keys) if unseen_test_keys is not None else False,
                    core_radius_um=rc,
                    r_hm3_um=float(g["r_hm3_um"]),
                    lp11_mode_count=int(r.get("lp11_mode_count", 0)),
                    lp11_label_source=str(r.get("lp11_label_source", "")),
                    true_lp01_neff_re=float(r["lp01_neff_re"]),
                    pred_marcatili_lp01=n01,
                    pred_raycast_lp01=rc01,
                    pred_ridge_lp01=rc01 + float(corr_01[i]),
                    pred_gnn_lp01=float(gr["pred_lp01_neff_re"]),
                    true_lp11_neff_re=float(r["lp11_neff_re"]),
                    pred_marcatili_lp11=n11,
                    pred_raycast_lp11=rc11,
                    pred_ridge_lp11=(rc11 + float(corr_11[i])) if ridge_11 is not None else float("nan"),
                    pred_gnn_lp11_mean=float(gr["pred_lp11_neff_re"]),
                    pred_gnn_lp11_max=float(gr.get("pred_lp11_max_neff_re", gr["pred_lp11_neff_re"])),
                    pred_gnn_lp11_target=float(gr.get("pred_lp11_target_neff_re", gr["pred_lp11_neff_re"])),
                )
            )
        return pd.DataFrame(rows)

    unseen_test_keys = {(r["design_name"], r["stage"], r["evaluation_id"]) for r in splits["unseen_test"]}
    df_seen = _build_pred_df(splits["test_seen"])
    df_unseen = _build_pred_df(splits["unseen_all"], unseen_test_keys=unseen_test_keys)

    summary_rows: list[dict] = []
    split_frames: list[tuple[str, pd.DataFrame]] = [
        ("seen_test", df_seen),
        ("unseen_all", df_unseen),
        ("unseen_test", df_unseen[df_unseen["in_unseen_test"]]),
    ]
    if len(df_unseen) > 0 and df_unseen["design_name"].nunique() > 1:
        for dn in sorted(df_unseen["design_name"].unique().tolist()):
            sub_u = df_unseen[df_unseen["design_name"] == dn]
            split_frames.append((f"unseen_all:{dn[:9]}", sub_u))
            split_frames.append((f"unseen_test:{dn[:9]}", sub_u[sub_u["in_unseen_test"]]))

    for sp_lbl, df_sp in split_frames:
        summary_rows.extend(_summarize_offline_subset(df_sp, sp_lbl, "lp01", "all"))
        if ridge_11 is not None:
            summary_rows.extend(_summarize_offline_subset(df_sp, sp_lbl, "lp11", "all"))
            if (df_sp["lp11_mode_count"] == 4).any():
                summary_rows.extend(
                    _summarize_offline_subset(df_sp[df_sp["lp11_mode_count"] == 4], sp_lbl, "lp11", "quad")
                )
            if (df_sp["lp11_mode_count"] == 1).any():
                summary_rows.extend(
                    _summarize_offline_subset(df_sp[df_sp["lp11_mode_count"] == 1], sp_lbl, "lp11", "mode3")
                )

    return df_seen, df_unseen, pd.DataFrame(summary_rows)


class WarmStartPredictorSuite:
    """Fast, timed worker-local predictor bundle for all 4 LP_01 warm starters."""

    def __init__(self, checkpoint_path: Path, ridge_lp01_artifact: dict, torch_threads: int = 1):
        from gnn_predictor import GNNWarmStartPredictor

        self.gnn = GNNWarmStartPredictor(Path(checkpoint_path), torch_threads=torch_threads)
        self.ridge_mean = np.asarray(ridge_lp01_artifact["scaler_mean"], dtype=np.float64)
        self.ridge_scale = np.asarray(ridge_lp01_artifact["scaler_scale"], dtype=np.float64)
        self.ridge_coef = np.asarray(ridge_lp01_artifact["coef_neff"], dtype=np.float64)
        self.ridge_intercept = float(ridge_lp01_artifact["intercept_neff"])
        self._warmed_up = False

    def warmup(self, definition: dict, params: dict, wl_um: float = 1.55) -> None:
        if not self._warmed_up:
            self.gnn.warmup(definition, params, wl_um=wl_um)
            _ = self.predict_all(definition, params, wl_um=wl_um)
            self._warmed_up = True

    def predict_all(self, definition: dict, params: dict, wl_um: float = 1.55) -> dict[str, dict]:
        """Return `{method: {nguess, pred_s, ...}}` with independent wall-clock overhead timing."""
        # 1. Marcatili-Schmeltzer capillary estimate on inscribed core radius
        t0 = time.perf_counter()
        layout = resolve_design_layout(definition, params)
        rc = max(float(layout["core_radius"]), 1e-3)
        n_marc, _ = capillary_shift_guess(wl_um, rc, U01_BESSEL_ROOT)
        t_marc = time.perf_counter() - t0

        # 2. Existing ray-cast effective-radius estimate (reusing exact project helpers)
        t0 = time.perf_counter()
        layout_r = resolve_design_layout(definition, params)
        rc_r = max(float(layout_r["core_radius"]), 1e-3)
        r_in_r = max(float(layout_r["inner_radius"]), 1e-3)
        n01_r, _ = capillary_shift_guess(wl_um, rc_r, U01_BESSEL_ROOT)
        r_hm3, _, _ = _compute_raycast_invariants(rc_r, r_in_r, layout_r["components"])
        n_ray = raycast_neff_lp01_from_graph(wl_um, rc_r, n01_r, {"r_hm3_um": r_hm3})
        t_ray = time.perf_counter() - t0

        # 3. Ridge residual correction on top of ray-cast estimate using 16 global descriptors
        t0 = time.perf_counter()
        g = build_ar_hcf_graph(definition, params, wl_um=wl_um)
        rc_g = max(float(g["layout"]["core_radius"]), 1e-3)
        n_ray_g = raycast_neff_lp01_from_graph(wl_um, rc_g, float(g["nguess_lp01"]), g)
        gf = np.asarray(g["global_features"], dtype=np.float64)
        z = (gf - self.ridge_mean) / self.ridge_scale
        corr = float(np.dot(z, self.ridge_coef) + self.ridge_intercept)
        n_ridge = n_ray_g + corr
        t_ridge = time.perf_counter() - t0

        # 4. General GNN (graph build + scaling + forward pass timed inside GNNWarmStartPredictor)
        gnn_out = self.gnn.predict(definition, params, wl_um=wl_um)
        n_gnn = float(gnn_out["pred_neff_lp01"])
        t_gnn = float(gnn_out["inference_time_s"])

        return {
            "marcatili": {"nguess": float(n_marc), "pred_s": float(t_marc), "core_radius_um": rc},
            "raycast": {"nguess": float(n_ray), "pred_s": float(t_ray), "r_hm3_um": float(r_hm3)},
            "ridge": {"nguess": float(n_ridge), "pred_s": float(t_ridge), "ridge_corr": corr},
            "gnn": {
                "nguess": float(n_gnn),
                "pred_s": float(t_gnn),
                "pred_cl_fm": float(gnn_out["pred_cl_fm"]),
            },
        }
