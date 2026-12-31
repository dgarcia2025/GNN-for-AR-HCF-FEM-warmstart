"""Training, validation, evaluation, and Leave-Two-Designs-Out (Unseen Geometry) testing for AR-HCF GNNs.

Trains:
  - 1 General GNN (`General_GNN`) with 2 randomly selected designs (configurable via `n_holdout`)
    completely held out of its training and validation sets (`left_out_designs`) to test
    zero-shot unseen geometry prediction.
  - Design-Specific GNNs (`Design_01` .. `Design_N`), one for each AR-HCF design.

Records per-epoch Train, Validation, Test, and Unseen-Design losses and task MAEs for both
linear-scale and log-scale convergence visualizations across all models.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from gnn_model import (
    ARHCFGraphNet,
    GraphStandardScaler,
    NEFF_DELTA_SCALE,
    collate_graphs,
)
from graph_builder import build_ar_hcf_graph

# Avoid 18-thread OpenMP contention on small graph tensors on Windows CPU
torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

MIN_ROWS_FOR_FULL_DESIGN_SPLIT = 25


def build_dataset_records(definitions: dict[str, dict], clean_df: pd.DataFrame) -> list[dict]:
    """Convert each row of `clean_df` into a graph + target dictionary."""
    records = []
    for idx, row in clean_df.iterrows():
        dname = str(row["design_name"])
        if dname not in definitions:
            continue
        params = json.loads(row["parameters_json"])
        wl_um = float(row["wavelength_um"])
        g = build_ar_hcf_graph(definitions[dname], params, wl_um=wl_um)

        lp11_modes = [
            float(row[f"lp11_{m}_neff_re"]) if pd.notna(row[f"lp11_{m}_neff_re"]) else float("nan")
            for m in (1, 2, 3, 4)
        ]
        lp11_val = float(row["lp11_neff_re"]) if pd.notna(row["lp11_neff_re"]) else float("nan")
        if "lp11_mode_count" in row and pd.notna(row["lp11_mode_count"]):
            lp11_mode_count = int(row["lp11_mode_count"])
        elif all(math.isfinite(v) for v in lp11_modes):
            lp11_mode_count = 4
        elif math.isfinite(lp11_val):
            lp11_mode_count = 1
        else:
            lp11_mode_count = 0
        if "lp11_label_source" in row and pd.notna(row["lp11_label_source"]):
            lp11_label_source = str(row["lp11_label_source"]).strip()
        else:
            lp11_label_source = "quad" if lp11_mode_count == 4 else ("mode3" if lp11_mode_count == 1 else "")
        records.append(dict(
            row_index=int(idx),
            design_name=dname,
            stage=str(row["stage"]),
            evaluation_id=int(row["evaluation_id"]),
            wavelength_um=wl_um,
            core_radius_um=float(row["core_radius_um"]),
            nguess_lp01=float(row["nguess_lp01"]),
            sigma_lp01_re=float(row["sigma_lp01_re"]),
            nguess_lp11=float(row["nguess_lp11"]),
            sigma_lp11_re=float(row["sigma_lp11_re"]),
            cl_fm=float(row["cl_fm"]),
            cl_fm_2=float(row["cl_fm_2"]),
            log10_cl_fm=float(row["log10_cl_fm"]),
            log10_cl_fm_2=float(row["log10_cl_fm_2"]),
            lp01_neff_re=float(row["lp01_neff_re"]) if pd.notna(row["lp01_neff_re"]) else float("nan"),
            lp01_1_neff_re=float(row["lp01_1_neff_re"]) if pd.notna(row["lp01_1_neff_re"]) else float("nan"),
            lp01_2_neff_re=float(row["lp01_2_neff_re"]) if pd.notna(row["lp01_2_neff_re"]) else float("nan"),
            delta_neff_lp01=float(row["delta_neff_lp01"]) if pd.notna(row["delta_neff_lp01"]) else float("nan"),
            lp11_neff_re=lp11_val,
            delta_neff_lp11=float(row["delta_neff_lp11"]) if pd.notna(row["delta_neff_lp11"]) else float("nan"),
            lp11_modes=lp11_modes,
            lp11_mode_count=lp11_mode_count,
            lp11_label_source=lp11_label_source,
            graph=g,
        ))
    return records


def stratified_split_records(
    records: list[dict],
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split records into 70% train, 15% val, 15% test stratified by (design_name, stage)."""
    rng = np.random.default_rng(seed)
    groups: dict[tuple[str, str], list[dict]] = {}
    for rec in records:
        key = (rec["design_name"], rec["stage"])
        groups.setdefault(key, []).append(rec)

    train_recs, val_recs, test_recs = [], [], []
    for key in sorted(groups.keys()):
        items = list(groups[key])
        n = len(items)
        perm = rng.permutation(n)
        items = [items[i] for i in perm]
        if n < 3:
            train_recs.extend(items)
        else:
            n_test = max(1, int(round(0.15 * n)))
            n_val = max(1, int(round(0.15 * n)))
            n_train = n - n_val - n_test
            train_recs.extend(items[:n_train])
            val_recs.extend(items[n_train:n_train + n_val])
            test_recs.extend(items[n_train + n_val:])

    return train_recs, val_recs, test_recs


def compute_multitask_loss(
    preds: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute masked multi-task Huber loss and exact task MAEs across CL(LP_01), neff(LP_01), and neff(LP_11)."""
    y_cl1 = batch["log10_cl_fm"].float()
    y_cl2 = batch["log10_cl_fm_2"].float()
    loss_cl1 = F.huber_loss(preds["pred_log10_cl_fm"], y_cl1, delta=0.25)
    loss_cl2 = F.huber_loss(preds["pred_log10_cl_fm_2"], y_cl2, delta=0.25)
    loss_cl = 0.75 * loss_cl1 + 0.25 * loss_cl2
    cl_mae = float(torch.mean(torch.abs(preds["pred_log10_cl_fm"] - y_cl1)).item())

    y_d01 = batch["delta_neff_lp01"]
    mask_01 = torch.isfinite(y_d01)
    if mask_01.any():
        p_d01_s = (preds["pred_delta_neff_lp01"][mask_01].double()) / NEFF_DELTA_SCALE
        t_d01_s = y_d01[mask_01] / NEFF_DELTA_SCALE
        loss_neff_01 = F.huber_loss(p_d01_s.float(), t_d01_s.float(), delta=0.2)
        neff01_mae = float(torch.mean(torch.abs(preds["pred_delta_neff_lp01"][mask_01] - y_d01[mask_01])).item())

        y_01_1 = batch["lp01_1_neff_re"][mask_01]
        y_01_2 = batch["lp01_2_neff_re"][mask_01]
        y_01_hi = torch.maximum(y_01_1, y_01_2)
        y_01_lo = torch.minimum(y_01_1, y_01_2)
        loss_split_01 = 0.5 * (
            F.huber_loss(
                ((preds["pred_neff_lp01_1"][mask_01] - y_01_hi) / NEFF_DELTA_SCALE).float(),
                torch.zeros_like(y_01_hi).float(),
                delta=0.1,
            )
            + F.huber_loss(
                ((preds["pred_neff_lp01_2"][mask_01] - y_01_lo) / NEFF_DELTA_SCALE).float(),
                torch.zeros_like(y_01_lo).float(),
                delta=0.1,
            )
        )
        loss_neff_01 = loss_neff_01 + 0.25 * loss_split_01
    else:
        loss_neff_01 = torch.tensor(0.0, device=y_cl1.device)
        neff01_mae = float("nan")

    y_d11 = batch["delta_neff_lp11"]
    mask_11 = torch.isfinite(y_d11)
    if mask_11.any():
        mode_cnt_11 = batch["lp11_mode_count"]
        mask_11_quad = mask_11 & (mode_cnt_11 == 4)
        mask_11_mode3 = mask_11 & (mode_cnt_11 == 1)

        # For 4-mode adjoint labels supervise the multiplet mean; for 3rd-mode Bayesian labels
        # (captured closest to the LP_01 shift from below) supervise the highest-n_eff multiplet member.
        pred_delta_11_mean = preds["pred_delta_neff_lp11"].double()
        pred_delta_11_top = preds["pred_neff_lp11_modes"].double().max(dim=-1).values - batch["nguess_lp11"].double()
        pred_delta_11_eff = torch.where(mask_11_mode3, pred_delta_11_top, pred_delta_11_mean)

        p_d11_s = pred_delta_11_eff[mask_11] / NEFF_DELTA_SCALE
        t_d11_s = y_d11[mask_11] / NEFF_DELTA_SCALE
        loss_neff_11 = F.huber_loss(p_d11_s.float(), t_d11_s.float(), delta=0.2)
        neff11_mae = float(torch.mean(torch.abs(pred_delta_11_eff[mask_11] - y_d11[mask_11])).item())

        if mask_11_quad.any():
            y_modes_11 = batch["lp11_modes"][mask_11_quad]
            if torch.isfinite(y_modes_11).all():
                y_sorted, _ = torch.sort(y_modes_11, dim=-1)
                p_sorted, _ = torch.sort(preds["pred_neff_lp11_modes"][mask_11_quad], dim=-1)
                loss_modes_11 = F.huber_loss(
                    ((p_sorted - y_sorted) / NEFF_DELTA_SCALE).float(),
                    torch.zeros_like(y_sorted).float(),
                    delta=0.1,
                )
                loss_neff_11 = loss_neff_11 + 0.25 * loss_modes_11

        if mask_11_mode3.any():
            # Keep zero-centered multiplet splitting on its physical ~1e-5 scale when supervising
            # only the upper multiplet edge (prevents drift on mode3-only design-specific models).
            spread_11 = (
                preds["pred_neff_lp11_modes"][mask_11_mode3]
                - preds["pred_neff_lp11"][mask_11_mode3].unsqueeze(-1)
            ).float() / 1e-5
            loss_neff_11 = loss_neff_11 + 0.02 * torch.mean(spread_11 ** 2)
    else:
        loss_neff_11 = torch.tensor(0.0, device=y_cl1.device)
        neff11_mae = float("nan")

    total_loss = loss_cl + 1.5 * loss_neff_01 + 1.5 * loss_neff_11
    metrics = dict(
        total=float(total_loss.item()),
        cl_loss=float(loss_cl.item()),
        neff01_loss=float(loss_neff_01.item()),
        neff11_loss=float(loss_neff_11.item()),
        cl_mae=cl_mae,
        neff01_mae=neff01_mae,
        neff11_mae=neff11_mae,
    )
    return total_loss, metrics


@torch.no_grad()
def _eval_batch_metrics(model: ARHCFGraphNet, batch: dict[str, torch.Tensor] | None) -> dict[str, float]:
    if batch is None:
        return dict(
            total=float("nan"),
            cl_loss=float("nan"),
            neff01_loss=float("nan"),
            neff11_loss=float("nan"),
            cl_mae=float("nan"),
            neff01_mae=float("nan"),
            neff11_mae=float("nan"),
        )
    model.eval()
    preds = model(batch)
    _, m = compute_multitask_loss(preds, batch)
    return m


def train_gnn_model(
    model_name: str,
    train_recs: list[dict],
    val_recs: list[dict],
    test_recs: list[dict] | None = None,
    unseen_recs: list[dict] | None = None,
    epochs: int = 100,
    batch_size: int = 96,
    lr: float = 2.2e-3,
    weight_decay: float = 5e-4,
    hidden_dim: int = 96,
    num_layers: int = 3,
    warm_start_state: dict | None = None,
    pretrained_scaler: GraphStandardScaler | None = None,
    l2_anchor_weight: float = 0.0,
    freeze_lp11_corr: bool = False,
    seed: int = 42,
) -> tuple[ARHCFGraphNet, GraphStandardScaler, list[dict]]:
    """Fit `GraphStandardScaler` on `train_recs` ONLY and train an `ARHCFGraphNet`,
    recording train, val, test, and (for General GNN) unseen-design metrics at every epoch.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    scaler = (
        copy.deepcopy(pretrained_scaler)
        if pretrained_scaler is not None
        else GraphStandardScaler().fit([r["graph"] for r in train_recs])
    )
    train_scaled = [{**r, "graph": scaler.transform_graph(r["graph"])} for r in train_recs]
    val_scaled = [{**r, "graph": scaler.transform_graph(r["graph"])} for r in val_recs] if val_recs else []
    test_scaled = [{**r, "graph": scaler.transform_graph(r["graph"])} for r in test_recs] if test_recs else []
    unseen_scaled = [{**r, "graph": scaler.transform_graph(r["graph"])} for r in unseen_recs] if unseen_recs else []

    val_batch = collate_graphs(val_scaled) if val_scaled else None
    test_batch = collate_graphs(test_scaled) if test_scaled else None
    unseen_batch = collate_graphs(unseen_scaled) if unseen_scaled else None

    model = ARHCFGraphNet(hidden_dim=hidden_dim, num_layers=num_layers, dropout=0.08)
    anchor_params = None
    if warm_start_state is not None:
        model.load_state_dict(copy.deepcopy(warm_start_state))
        if l2_anchor_weight > 0.0:
            anchor_params = {k: v.detach().clone() for k, v in model.named_parameters()}

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)

    best_val_loss = float("inf")
    best_epoch = 1
    best_weights = copy.deepcopy(model.state_dict())
    if val_batch is not None and warm_start_state is not None:
        m_init = _eval_batch_metrics(model, val_batch)
        best_val_loss = m_init["total"]
        best_epoch = 0

    history: list[dict] = []
    init_neff_head_w = model.neff_head[-1].weight[2:].detach().clone()
    init_neff_head_b = model.neff_head[-1].bias[2:].detach().clone()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(train_scaled))
        tr_totals, tr_cl_maes, tr_n01_maes, tr_n11_maes = [], [], [], []

        for start in range(0, len(train_scaled), batch_size):
            batch_items = [train_scaled[i] for i in perm[start:start + batch_size]]
            batch = collate_graphs(batch_items)
            optimizer.zero_grad()
            preds = model(batch)
            loss, m_b = compute_multitask_loss(preds, batch)

            if anchor_params is not None and l2_anchor_weight > 0.0:
                prox = sum(
                    torch.sum((p - anchor_params[name]) ** 2)
                    for name, p in model.named_parameters()
                )
                loss = loss + l2_anchor_weight * prox

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            if freeze_lp11_corr:
                with torch.no_grad():
                    model.neff_head[-1].weight[2:].copy_(init_neff_head_w)
                    model.neff_head[-1].bias[2:].copy_(init_neff_head_b)

            tr_totals.append(m_b["total"])
            tr_cl_maes.append(m_b["cl_mae"])
            if math.isfinite(m_b["neff01_mae"]):
                tr_n01_maes.append(m_b["neff01_mae"])
            if math.isfinite(m_b["neff11_mae"]):
                tr_n11_maes.append(m_b["neff11_mae"])

        scheduler.step()

        m_tr = dict(
            total=float(np.mean(tr_totals)) if tr_totals else float("nan"),
            cl_mae=float(np.mean(tr_cl_maes)) if tr_cl_maes else float("nan"),
            neff01_mae=float(np.mean(tr_n01_maes)) if tr_n01_maes else float("nan"),
            neff11_mae=float(np.mean(tr_n11_maes)) if tr_n11_maes else float("nan"),
        )
        m_va = _eval_batch_metrics(model, val_batch) if val_batch is not None else m_tr
        m_te = _eval_batch_metrics(model, test_batch)
        m_un = _eval_batch_metrics(model, unseen_batch)

        if m_va["total"] <= best_val_loss:
            best_val_loss = m_va["total"]
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())

        history.append(dict(
            model_name=model_name,
            epoch=epoch,
            best_epoch_so_far=best_epoch,
            train_loss=m_tr["total"],
            val_loss=m_va["total"],
            test_loss=m_te["total"],
            unseen_loss=m_un["total"],
            train_cl_mae=m_tr["cl_mae"],
            val_cl_mae=m_va["cl_mae"],
            test_cl_mae=m_te["cl_mae"],
            unseen_cl_mae=m_un["cl_mae"],
            train_neff01_mae=m_tr["neff01_mae"],
            val_neff01_mae=m_va["neff01_mae"],
            test_neff01_mae=m_te["neff01_mae"],
            unseen_neff01_mae=m_un["neff01_mae"],
            train_neff11_mae=m_tr["neff11_mae"],
            val_neff11_mae=m_va["neff11_mae"],
            test_neff11_mae=m_te["neff11_mae"],
            unseen_neff11_mae=m_un["neff11_mae"],
        ))

    model.load_state_dict(best_weights)
    model.eval()
    return model, scaler, history


def predict_records(
    model: ARHCFGraphNet,
    scaler: GraphStandardScaler,
    records: list[dict],
) -> pd.DataFrame:
    """Run GNN inference on a list of records and return a DataFrame of predictions vs. truth."""
    if not records:
        return pd.DataFrame()
    scaled = [{**r, "graph": scaler.transform_graph(r["graph"])} for r in records]
    model.eval()
    with torch.no_grad():
        batch = collate_graphs(scaled)
        preds = model(batch)

    rows = []
    for i, r in enumerate(records):
        wl_um = float(r["wavelength_um"])
        k0 = 2.0 * math.pi / wl_um
        p_log_cl1 = float(preds["pred_log10_cl_fm"][i].item())
        p_log_cl2 = float(preds["pred_log10_cl_fm_2"][i].item())
        p_neff_01 = float(preds["pred_neff_lp01"][i].item())
        p_neff_01_1 = float(preds["pred_neff_lp01_1"][i].item())
        p_neff_01_2 = float(preds["pred_neff_lp01_2"][i].item())
        p_neff_11 = float(preds["pred_neff_lp11"][i].item())
        p_neff_11_max = float(preds["pred_neff_lp11_modes"][i].max().item())
        lp11_mc = int(r.get("lp11_mode_count", 0))
        lp11_src = str(r.get("lp11_label_source", ""))
        p_neff_11_target = p_neff_11_max if lp11_mc == 1 else p_neff_11
        p_sigma_01 = -((k0 * p_neff_01) ** 2)
        p_sigma_11 = -((k0 * p_neff_11) ** 2)

        rows.append(dict(
            design_name=r["design_name"],
            stage=r["stage"],
            evaluation_id=r["evaluation_id"],
            core_radius_um=r["core_radius_um"],
            true_log10_cl_fm=r["log10_cl_fm"],
            pred_log10_cl_fm=p_log_cl1,
            true_cl_fm=r["cl_fm"],
            pred_cl_fm=10.0 ** p_log_cl1,
            true_log10_cl_fm_2=r["log10_cl_fm_2"],
            pred_log10_cl_fm_2=p_log_cl2,
            nguess_lp01=r["nguess_lp01"],
            true_lp01_neff_re=r["lp01_neff_re"],
            pred_lp01_neff_re=p_neff_01,
            pred_lp01_1_neff_re=p_neff_01_1,
            pred_lp01_2_neff_re=p_neff_01_2,
            pred_sigma_lp01_re=p_sigma_01,
            nguess_lp11=r["nguess_lp11"],
            true_lp11_neff_re=r["lp11_neff_re"],
            pred_lp11_neff_re=p_neff_11,
            pred_lp11_max_neff_re=p_neff_11_max,
            pred_lp11_target_neff_re=p_neff_11_target,
            lp11_mode_count=lp11_mc,
            lp11_label_source=lp11_src,
            pred_sigma_lp11_re=p_sigma_11,
        ))
    return pd.DataFrame(rows)


def _bootstrap_mae_ci(errors: np.ndarray, n_boot: int = 400, seed: int = 42) -> tuple[float, float, float]:
    if len(errors) == 0:
        return float("nan"), float("nan"), float("nan")
    mae = float(np.mean(errors))
    if len(errors) < 3:
        return mae, mae, mae
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(errors), size=(n_boot, len(errors)))
    boot_means = np.mean(errors[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mae, float(lo), float(hi)


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-18)


def _pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def evaluate_predictions_df(
    pred_df: pd.DataFrame,
    model_name: str,
    design_scope: str,
    training_status: str,
    n_train: int,
    n_val: int,
) -> dict:
    """Compute regression metrics, Pearson r, R^2, 95% bootstrap CIs, and shift gain factors."""
    n_test = len(pred_df)
    if n_test == 0:
        return dict(
            model_name=model_name,
            design_scope=design_scope,
            training_status=training_status,
            n_train=n_train,
            n_val=n_val,
            n_test=0,
            cl_log10_mae=float("nan"),
            cl_log10_mae_ci95_lo=float("nan"),
            cl_log10_mae_ci95_hi=float("nan"),
            cl_log10_rmse=float("nan"),
            cl_log10_r2=float("nan"),
            cl_log10_pearson_r=float("nan"),
            neff_lp01_mae=float("nan"),
            neff_lp01_capillary_mae=float("nan"),
            neff_lp01_improvement_factor=float("nan"),
            neff_lp01_r2=float("nan"),
            neff_lp11_mae=float("nan"),
            neff_lp11_capillary_mae=float("nan"),
            neff_lp11_improvement_factor=float("nan"),
            neff_lp11_r2=float("nan"),
            neff_lp11_count=0,
            neff_lp11_quad_count=0,
            neff_lp11_quad_mae=float("nan"),
            neff_lp11_mode3_count=0,
            neff_lp11_mode3_mae=float("nan"),
        )

    y_cl_t = pred_df["true_log10_cl_fm"].to_numpy()
    y_cl_p = pred_df["pred_log10_cl_fm"].to_numpy()
    err_cl = np.abs(y_cl_t - y_cl_p)
    cl_mae, cl_lo, cl_hi = _bootstrap_mae_ci(err_cl)
    cl_rmse = float(np.sqrt(np.mean(err_cl ** 2)))
    cl_r2 = _r2_score(y_cl_t, y_cl_p)
    cl_r = _pearson_r(y_cl_t, y_cl_p)

    sub01 = pred_df[pred_df["true_lp01_neff_re"].notna()]
    if len(sub01) > 0:
        err_01 = np.abs(sub01["true_lp01_neff_re"].to_numpy() - sub01["pred_lp01_neff_re"].to_numpy())
        cap_err_01 = np.abs(sub01["true_lp01_neff_re"].to_numpy() - sub01["nguess_lp01"].to_numpy())
        neff_01_mae = float(np.mean(err_01))
        cap_01_mae = float(np.mean(cap_err_01))
        gain_01 = cap_01_mae / max(neff_01_mae, 1e-12)
        r2_01 = _r2_score(sub01["true_lp01_neff_re"].to_numpy(), sub01["pred_lp01_neff_re"].to_numpy())
    else:
        neff_01_mae = cap_01_mae = gain_01 = r2_01 = float("nan")

    sub11 = pred_df[pred_df["true_lp11_neff_re"].notna()]
    if len(sub11) > 0:
        pred11_col = "pred_lp11_target_neff_re" if "pred_lp11_target_neff_re" in sub11.columns else "pred_lp11_neff_re"
        err_11 = np.abs(sub11["true_lp11_neff_re"].to_numpy() - sub11[pred11_col].to_numpy())
        cap_err_11 = np.abs(sub11["true_lp11_neff_re"].to_numpy() - sub11["nguess_lp11"].to_numpy())
        neff_11_mae = float(np.mean(err_11))
        cap_11_mae = float(np.mean(cap_err_11))
        gain_11 = cap_11_mae / max(neff_11_mae, 1e-12)
        r2_11 = _r2_score(sub11["true_lp11_neff_re"].to_numpy(), sub11[pred11_col].to_numpy())
        n11_count = int(len(sub11))
        if "lp11_mode_count" in sub11.columns:
            mc_arr = sub11["lp11_mode_count"].to_numpy()
            n11_quad = int(np.sum(mc_arr == 4))
            n11_m3 = int(np.sum(mc_arr == 1))
            mae11_quad = float(np.mean(err_11[mc_arr == 4])) if n11_quad > 0 else float("nan")
            mae11_m3 = float(np.mean(err_11[mc_arr == 1])) if n11_m3 > 0 else float("nan")
        else:
            n11_quad, n11_m3, mae11_quad, mae11_m3 = n11_count, 0, neff_11_mae, float("nan")
    else:
        neff_11_mae = cap_11_mae = gain_11 = r2_11 = float("nan")
        n11_count = n11_quad = n11_m3 = 0
        mae11_quad = mae11_m3 = float("nan")

    return dict(
        model_name=model_name,
        design_scope=design_scope,
        training_status=training_status,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        cl_log10_mae=cl_mae,
        cl_log10_mae_ci95_lo=cl_lo,
        cl_log10_mae_ci95_hi=cl_hi,
        cl_log10_rmse=cl_rmse,
        cl_log10_r2=cl_r2,
        cl_log10_pearson_r=cl_r,
        neff_lp01_mae=neff_01_mae,
        neff_lp01_capillary_mae=cap_01_mae,
        neff_lp01_improvement_factor=gain_01,
        neff_lp01_r2=r2_01,
        neff_lp11_mae=neff_11_mae,
        neff_lp11_capillary_mae=cap_11_mae,
        neff_lp11_improvement_factor=gain_11,
        neff_lp11_r2=r2_11,
        neff_lp11_count=n11_count,
        neff_lp11_quad_count=n11_quad,
        neff_lp11_quad_mae=mae11_quad,
        neff_lp11_mode3_count=n11_m3,
        neff_lp11_mode3_mae=mae11_m3,
    )


def save_checkpoint(path: Path, model: ARHCFGraphNet, scaler: GraphStandardScaler, metadata: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            model_state_dict=model.state_dict(),
            scaler_state_dict=scaler.state_dict(),
            metadata=metadata,
        ),
        path,
    )


def select_random_holdout_designs(
    all_records: list[dict],
    n_holdout: int = 2,
    holdout_overrides: list[str] | str | None = None,
    seed: int | None = None,
) -> list[str]:
    """Randomly select `n_holdout` distinct active designs to hold out from General GNN training."""
    counts: dict[str, int] = {}
    for r in all_records:
        counts[r["design_name"]] = counts.get(r["design_name"], 0) + 1
    eligible = sorted(d for d, c in counts.items() if c >= MIN_ROWS_FOR_FULL_DESIGN_SPLIT)
    if not eligible:
        raise RuntimeError("No designs have enough evaluations yet to perform holdout selection.")

    target_k = min(max(1, int(n_holdout)), max(1, len(eligible) - 1))

    tokens: list[str] = []
    if isinstance(holdout_overrides, str):
        tokens = [t.strip() for t in holdout_overrides.split(",") if t.strip()]
    elif holdout_overrides is not None:
        for item in holdout_overrides:
            if item:
                tokens.extend(t.strip() for t in str(item).split(",") if t.strip())

    selected: list[str] = []
    for tok in tokens:
        matches = [d for d in eligible if tok.lower() in d.lower() and d not in selected]
        if matches:
            selected.append(matches[0])
        if len(selected) >= target_k:
            break

    if len(selected) < target_k:
        rng = random.Random(seed) if seed is not None else random.SystemRandom()
        remaining = [d for d in eligible if d not in selected]
        need = target_k - len(selected)
        if need >= len(remaining):
            selected.extend(remaining)
        else:
            selected.extend(rng.sample(remaining, need))

    return sorted(selected)


def select_random_holdout_design(
    all_records: list[dict],
    holdout_override: str | None = None,
    seed: int | None = None,
) -> str:
    """Backward-compatible wrapper returning a single held-out design."""
    return select_random_holdout_designs(
        all_records,
        n_holdout=1,
        holdout_overrides=holdout_override,
        seed=seed,
    )[0]


def train_and_evaluate_all_gnns(
    definitions: dict[str, dict],
    clean_df: pd.DataFrame,
    data_dir: Path,
    models_dir: Path,
    n_holdout: int = 2,
    holdout_designs: list[str] | str | None = None,
    holdout_design: str | None = None,
    holdout_seed: int | None = None,
    verbose: bool = True,
) -> dict:
    """Train the General GNN (leaving out `n_holdout` randomly selected unseen designs) + Design-Specific GNNs."""
    data_dir = Path(data_dir)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    all_records = build_dataset_records(definitions, clean_df)
    train_all, val_all, test_all = stratified_split_records(all_records, seed=42)

    combined_overrides: list[str] = []
    if isinstance(holdout_designs, str):
        combined_overrides.extend(t.strip() for t in holdout_designs.split(",") if t.strip())
    elif holdout_designs is not None:
        for item in holdout_designs:
            if item:
                combined_overrides.extend(t.strip() for t in str(item).split(",") if t.strip())
    if holdout_design:
        combined_overrides.extend(t.strip() for t in str(holdout_design).split(",") if t.strip())

    # Randomly select `n_holdout` active designs (default 2) to leave out of General GNN
    left_out_designs = select_random_holdout_designs(
        all_records,
        n_holdout=n_holdout,
        holdout_overrides=combined_overrides or None,
        seed=holdout_seed,
    )
    left_out_set = set(left_out_designs)
    left_out_design = left_out_designs[0]

    train_seen = [r for r in train_all if r["design_name"] not in left_out_set]
    val_seen = [r for r in val_all if r["design_name"] not in left_out_set]
    test_seen = [r for r in test_all if r["design_name"] not in left_out_set]

    unseen_all_recs = [r for r in all_records if r["design_name"] in left_out_set]
    unseen_test_recs = [r for r in test_all if r["design_name"] in left_out_set]
    unseen_test_keys = {(r["design_name"], r["stage"], r["evaluation_id"]) for r in unseen_test_recs}
    n_unseen_per_design = {
        d: sum(1 for r in unseen_all_recs if r["design_name"] == d) for d in left_out_designs
    }

    # Persist the exact General GNN split so baseline comparators (e.g. Ridge) reuse it verbatim
    split_rows = []
    for split_name, grp_recs in (
        ("train_seen", train_seen),
        ("val_seen", val_seen),
        ("test_seen", test_seen),
        ("unseen_all", unseen_all_recs),
    ):
        for r in grp_recs:
            key = (r["design_name"], r["stage"], r["evaluation_id"])
            split_rows.append(dict(
                row_index=r["row_index"],
                design_name=r["design_name"],
                stage=r["stage"],
                evaluation_id=r["evaluation_id"],
                split=split_name,
                in_unseen_test=(split_name == "unseen_all" and key in unseen_test_keys),
            ))
    pd.DataFrame(split_rows).to_csv(data_dir / "general_gnn_split.csv", index=False)

    if verbose:
        k_lbl = len(left_out_designs)
        print("\n" + "*" * 106)
        print(f"  [LEAVE-{k_lbl}-DESIGNS-OUT] Randomly selected unseen design(s) held out of General GNN:")
        for d in left_out_designs:
            print(f"    -> Left-Out Design: {d} ({n_unseen_per_design[d]} total evaluations excluded from General GNN!)")
        print(f"    -> Pooled unseen evaluations excluded: {len(unseen_all_recs)} (test subset: {len(unseen_test_recs)})")
        print(f"    -> General GNN training on remaining seen designs: train={len(train_seen)}, val={len(val_seen)}, test={len(test_seen)}")
        print("*" * 106)

    general_model, general_scaler, general_hist = train_gnn_model(
        model_name="General_GNN",
        train_recs=train_seen,
        val_recs=val_seen,
        test_recs=test_seen,
        unseen_recs=unseen_all_recs,
        epochs=100,
        batch_size=96,
        lr=2.2e-3,
        weight_decay=5e-4,
        hidden_dim=96,
        num_layers=3,
        seed=42,
    )

    # Evaluate General GNN on seen designs test split and on the unseen left-out designs
    gen_pred_seen_test = predict_records(general_model, general_scaler, test_seen)
    gen_pred_seen_test["model_type"] = "General_GNN"

    gen_pred_unseen_test = predict_records(general_model, general_scaler, unseen_test_recs)
    gen_pred_unseen_test["model_type"] = "General_GNN_ZeroShot_Unseen"

    gen_pred_unseen_all = predict_records(general_model, general_scaler, unseen_all_recs)
    gen_pred_unseen_all["model_type"] = "General_GNN_ZeroShot_All"

    unseen_scope_joined = " + ".join(left_out_designs)
    excl_tag = "trained_excluding_" + "+".join(d[:9] for d in left_out_designs)

    metrics_rows = []
    # 1. General GNN on Seen Designs (In-Distribution Test)
    metrics_rows.append(
        evaluate_predictions_df(
            gen_pred_seen_test,
            model_name="General_GNN (Seen Designs Test)",
            design_scope="SEEN_DESIGNS",
            training_status=excl_tag,
            n_train=len(train_seen),
            n_val=len(val_seen),
        )
    )
    # 2. General GNN Zero-Shot on Left-Out Unseen Designs (Pooled Full & Test Splits)
    metrics_rows.append(
        evaluate_predictions_df(
            gen_pred_unseen_all,
            model_name="General_GNN (Zero-Shot Unseen All)",
            design_scope=unseen_scope_joined,
            training_status="zero_shot_never_seen_in_training",
            n_train=0,
            n_val=0,
        )
    )
    for dname in left_out_designs:
        d_unseen_all = (
            gen_pred_unseen_all[gen_pred_unseen_all["design_name"] == dname]
            if len(gen_pred_unseen_all) > 0
            else pd.DataFrame()
        )
        metrics_rows.append(
            evaluate_predictions_df(
                d_unseen_all,
                model_name="General_GNN (Zero-Shot Unseen All Slice)",
                design_scope=dname,
                training_status="zero_shot_never_seen_in_training",
                n_train=0,
                n_val=0,
            )
        )
    metrics_rows.append(
        evaluate_predictions_df(
            gen_pred_unseen_test,
            model_name="General_GNN (Zero-Shot Unseen Test)",
            design_scope=unseen_scope_joined,
            training_status="zero_shot_never_seen_in_training",
            n_train=0,
            n_val=0,
        )
    )

    # 3. Per-design slices for General GNN
    gen_pred_all_test = pd.concat([gen_pred_seen_test, gen_pred_unseen_test], ignore_index=True)
    for dname in sorted(definitions.keys()):
        d_sub = gen_pred_all_test[gen_pred_all_test["design_name"] == dname] if len(gen_pred_all_test) > 0 else pd.DataFrame()
        is_unseen = dname in left_out_set
        n_tr_d = 0 if is_unseen else sum(1 for r in train_seen if r["design_name"] == dname)
        n_va_d = 0 if is_unseen else sum(1 for r in val_seen if r["design_name"] == dname)
        metrics_rows.append(
            evaluate_predictions_df(
                d_sub,
                model_name="General_GNN (Unseen Slice)" if is_unseen else "General_GNN (Seen Slice)",
                design_scope=dname,
                training_status="zero_shot_unseen" if is_unseen else ("evaluated_slice" if len(d_sub) > 0 else "pending_data"),
                n_train=n_tr_d,
                n_val=n_va_d,
            )
        )

    save_checkpoint(
        models_dir / "gnn_General_All_Designs.pt",
        general_model,
        general_scaler,
        dict(
            model_name="General_GNN",
            left_out_design=left_out_design,
            left_out_designs=left_out_designs,
            n_holdout=len(left_out_designs),
            n_unseen_per_design=n_unseen_per_design,
            split_seed=42,
            n_train=len(train_seen),
            n_val=len(val_seen),
            n_test_seen=len(test_seen),
            n_unseen_total=len(unseen_all_recs),
        ),
    )

    # Train / initialize one GNN per design (Design-Specific GNNs)
    design_models: dict[str, tuple[ARHCFGraphNet, GraphStandardScaler, str]] = {}
    all_histories = list(general_hist)
    indiv_pred_dfs = []
    unseen_sup_pred_dfs: list[pd.DataFrame] = []

    n_total_designs = len(definitions)
    for idx_d, dname in enumerate(sorted(definitions.keys()), start=1):
        d_train = [r for r in train_all if r["design_name"] == dname]
        d_val = [r for r in val_all if r["design_name"] == dname]
        d_test = [r for r in test_all if r["design_name"] == dname]
        n_total_d = len(d_train) + len(d_val) + len(d_test)
        n_lp11_quad_tr = sum(1 for r in d_train if r["lp11_mode_count"] == 4)
        n_lp11_m3_tr = sum(1 for r in d_train if r["lp11_mode_count"] == 1)
        has_lp11 = (n_lp11_quad_tr + n_lp11_m3_tr) > 0
        is_left_out = dname in left_out_set

        if n_total_d >= MIN_ROWS_FOR_FULL_DESIGN_SPLIT:
            status_tag = (
                "trained_from_scratch (held_out_from_general)"
                if is_left_out
                else ("trained_from_scratch_per_design" if has_lp11 else "trained_from_scratch_lp01_physics_lp11")
            )
            if verbose:
                role_note = " (Held-Out from General GNN)" if is_left_out else ""
                print(
                    f"[Design GNN {idx_d:02d}/{n_total_designs:02d} | {dname}]{role_note} Training dedicated GNN from scratch "
                    f"(train={len(d_train)}, val={len(d_val)}, test={len(d_test)}, "
                    f"lp11_quad={n_lp11_quad_tr}, lp11_mode3={n_lp11_m3_tr})..."
                )
            d_model, d_scaler, d_hist = train_gnn_model(
                model_name=f"GNN_{dname}",
                train_recs=d_train,
                val_recs=d_val,
                test_recs=d_test,
                epochs=95,
                batch_size=48 if len(d_train) > 250 else 24,
                lr=1.8e-3,
                weight_decay=5e-4,
                hidden_dim=96,
                num_layers=3,
                warm_start_state=None,
                pretrained_scaler=None,
                l2_anchor_weight=0.0,
                freeze_lp11_corr=not has_lp11,
                seed=100 + idx_d,
            )

            all_histories.extend(d_hist)
            d_pred = predict_records(d_model, d_scaler, d_test)
            d_pred["model_type"] = "Design_Specific_GNN"
            indiv_pred_dfs.append(d_pred)

            if is_left_out:
                d_all_recs = [r for r in unseen_all_recs if r["design_name"] == dname]
                d_sup_all = predict_records(d_model, d_scaler, d_all_recs)
                d_sup_all["model_type"] = "Design_Specific_GNN_Supervised"
                unseen_sup_pred_dfs.append(d_sup_all)
        else:
            status_tag = "warm_started_from_general (pending simulation data)"
            if verbose:
                print(
                    f"[Design GNN {idx_d:02d}/{n_total_designs:02d} | {dname}] {n_total_d} evaluations so far -> "
                    "initializing design checkpoint from General GNN (ready for live data)..."
                )
            d_model = copy.deepcopy(general_model)
            d_scaler = copy.deepcopy(general_scaler)
            d_pred = pd.DataFrame()

        metrics_rows.append(
            evaluate_predictions_df(
                d_pred,
                model_name=f"GNN_{dname}",
                design_scope=dname,
                training_status=status_tag,
                n_train=len(d_train),
                n_val=len(d_val),
            )
        )
        save_checkpoint(
            models_dir / f"gnn_{dname}.pt",
            d_model,
            d_scaler,
            dict(
                model_name=f"GNN_{dname}",
                design_name=dname,
                training_status=status_tag,
                n_train=len(d_train),
                n_val=len(d_val),
                n_test=len(d_test),
            ),
        )
        design_models[dname] = (d_model, d_scaler, status_tag)

    unseen_design_supervised_all_pred = (
        pd.concat(unseen_sup_pred_dfs, ignore_index=True) if unseen_sup_pred_dfs else pd.DataFrame()
    )

    combined_preds = pd.concat([gen_pred_all_test, *indiv_pred_dfs], ignore_index=True) if indiv_pred_dfs else gen_pred_all_test
    combined_preds.to_csv(data_dir / "test_predictions_comparison.csv", index=False)

    # Save dedicated unseen-design zero-shot vs supervised comparison CSV
    unseen_comparison_df = pd.concat(
        [gen_pred_unseen_all, gen_pred_unseen_test, unseen_design_supervised_all_pred],
        ignore_index=True,
    )
    unseen_comparison_df.to_csv(data_dir / "unseen_design_predictions.csv", index=False)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(data_dir / "model_metrics_summary.csv", index=False)

    hist_df = pd.DataFrame(all_histories)
    hist_df.to_csv(data_dir / "training_history.csv", index=False)

    # Generate First-Iteration Solver Shift & CL Table for all Designs
    shift_rows = []
    for dname, definition in sorted(definitions.items()):
        best_params = definition.get("best_parameters") or {
            k: v["value"] for k, v in definition["parameters"].items()
        }
        g = build_ar_hcf_graph(definition, best_params, wl_um=1.55)
        rec = dict(
            design_name=dname,
            stage=(definition.get("campaign_state") or {}).get("current_stage", "pending"),
            evaluation_id=0,
            wavelength_um=1.55,
            core_radius_um=g["layout"]["core_radius"],
            nguess_lp01=g["nguess_lp01"],
            sigma_lp01_re=g["sigma_lp01"],
            nguess_lp11=g["nguess_lp11"],
            sigma_lp11_re=g["sigma_lp11"],
            cl_fm=float("nan"),
            cl_fm_2=float("nan"),
            log10_cl_fm=float("nan"),
            log10_cl_fm_2=float("nan"),
            lp01_neff_re=float("nan"),
            lp01_1_neff_re=float("nan"),
            lp01_2_neff_re=float("nan"),
            delta_neff_lp01=float("nan"),
            lp11_neff_re=float("nan"),
            delta_neff_lp11=float("nan"),
            lp11_modes=[float("nan")] * 4,
            graph=g,
        )
        d_model, d_scaler, status_tag = design_models[dname]
        p_des = predict_records(d_model, d_scaler, [rec]).iloc[0]
        p_gen = predict_records(general_model, general_scaler, [rec]).iloc[0]

        shift_rows.append(dict(
            design_name=dname,
            is_left_out_unseen=(dname in left_out_set),
            campaign_stage=rec["stage"],
            model_status=status_tag,
            core_radius_um=round(float(rec["core_radius_um"]), 4),
            capillary_nguess_lp01=round(float(rec["nguess_lp01"]), 8),
            design_gnn_neff_lp01=round(float(p_des["pred_lp01_neff_re"]), 8),
            general_gnn_neff_lp01=round(float(p_gen["pred_lp01_neff_re"]), 8),
            design_gnn_sigma_lp01=round(float(p_des["pred_sigma_lp01_re"]), 6),
            capillary_nguess_lp11=round(float(rec["nguess_lp11"]), 8),
            design_gnn_neff_lp11=round(float(p_des["pred_lp11_neff_re"]), 8),
            general_gnn_neff_lp11=round(float(p_gen["pred_lp11_neff_re"]), 8),
            design_gnn_sigma_lp11=round(float(p_des["pred_sigma_lp11_re"]), 6),
            design_gnn_pred_cl_fm_db_km=round(float(p_des["pred_cl_fm"]), 6),
            general_gnn_pred_cl_fm_db_km=round(float(p_gen["pred_cl_fm"]), 6),
        ))

    shifts_df = pd.DataFrame(shift_rows)
    shifts_df.to_csv(data_dir / "first_iteration_shifts_all_10_designs.csv", index=False)

    return dict(
        left_out_design=left_out_design,
        left_out_designs=left_out_designs,
        general_model=general_model,
        general_scaler=general_scaler,
        design_models=design_models,
        metrics_df=metrics_df,
        combined_preds=combined_preds,
        gen_pred_unseen_all=gen_pred_unseen_all,
        gen_pred_unseen_test=gen_pred_unseen_test,
        unseen_design_supervised_all_pred=unseen_design_supervised_all_pred,
        shifts_df=shifts_df,
        hist_df=hist_df,
    )
