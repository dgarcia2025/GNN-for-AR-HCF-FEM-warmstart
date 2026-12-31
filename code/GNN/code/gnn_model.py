"""Physics-Informed Edge-Conditioned Message-Passing GNN (`ARHCFGraphNet`).

Predicts:
  1. LP_01 Confinement Loss: `log10(CL_FM)` and `log10(CL_FM_2)` [dB/km]
  2. LP_01 First-Iteration Effective Index: `neff_lp01` (mean & 2 polarization modes)
     and corresponding solver shift `sigma_lp01 = -(k0 * neff_lp01)^2`
  3. LP_11 First-Iteration Effective Index: `neff_lp11` (mean & 4 vector modes)
     and corresponding solver shift `sigma_lp11 = -(k0 * neff_lp11)^2`
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from graph_builder import U01_BESSEL_ROOT, U11_BESSEL_ROOT

BESSEL_RATIO_SQ = (U11_BESSEL_ROOT / U01_BESSEL_ROOT) ** 2  # ~ 2.538805
NEFF_DELTA_SCALE = 1e-4


class GraphStandardScaler:
    """Standardizes node, edge, and global features using ONLY training-split statistics."""

    def __init__(self):
        self.node_mean: np.ndarray | None = None
        self.node_std: np.ndarray | None = None
        self.edge_mean: np.ndarray | None = None
        self.edge_std: np.ndarray | None = None
        self.global_mean: np.ndarray | None = None
        self.global_std: np.ndarray | None = None

    def fit(self, graphs: list[dict]) -> "GraphStandardScaler":
        all_nodes = np.vstack([g["node_features"] for g in graphs])
        all_edges = np.vstack([g["edge_attr"] for g in graphs if len(g["edge_attr"]) > 0])
        all_globals = np.vstack([g["global_features"] for g in graphs])

        self.node_mean = all_nodes.mean(axis=0).astype(np.float32)
        self.node_std = np.where(all_nodes.std(axis=0) > 1e-6, all_nodes.std(axis=0), 1.0).astype(np.float32)
        # Keep one-hot node kind indicators (last 5 cols) unscaled
        self.node_mean[-5:] = 0.0
        self.node_std[-5:] = 1.0

        self.edge_mean = all_edges.mean(axis=0).astype(np.float32)
        self.edge_std = np.where(all_edges.std(axis=0) > 1e-6, all_edges.std(axis=0), 1.0).astype(np.float32)
        # Keep one-hot edge type indicators (last 4 cols) unscaled
        self.edge_mean[-4:] = 0.0
        self.edge_std[-4:] = 1.0

        self.global_mean = all_globals.mean(axis=0).astype(np.float32)
        self.global_std = np.where(all_globals.std(axis=0) > 1e-6, all_globals.std(axis=0), 1.0).astype(np.float32)
        return self

    def transform_graph(self, g: dict) -> dict:
        nf = ((g["node_features"] - self.node_mean) / self.node_std).astype(np.float32)
        ea = (
            ((g["edge_attr"] - self.edge_mean) / self.edge_std).astype(np.float32)
            if len(g["edge_attr"]) > 0
            else g["edge_attr"].astype(np.float32)
        )
        gf = ((g["global_features"] - self.global_mean) / self.global_std).astype(np.float32)
        return {
            **g,
            "node_features_norm": nf,
            "edge_attr_norm": ea,
            "global_features_norm": gf,
            "node_t": torch.from_numpy(nf),
            "edge_index_t": torch.from_numpy(g["edge_index"].astype(np.int64)),
            "edge_attr_t": torch.from_numpy(ea),
            "global_t": torch.from_numpy(gf).unsqueeze(0),
        }

    def state_dict(self) -> dict:
        return dict(
            node_mean=self.node_mean,
            node_std=self.node_std,
            edge_mean=self.edge_mean,
            edge_std=self.edge_std,
            global_mean=self.global_mean,
            global_std=self.global_std,
        )

    @classmethod
    def from_state_dict(cls, state: dict) -> "GraphStandardScaler":
        s = cls()
        s.node_mean = state["node_mean"]
        s.node_std = state["node_std"]
        s.edge_mean = state["edge_mean"]
        s.edge_std = state["edge_std"]
        s.global_mean = state["global_mean"]
        s.global_std = state["global_std"]
        return s


class EdgeGatedMPNNLayer(nn.Module):
    """Relational Edge-Conditioned Message-Passing Layer with soft attention gating."""

    def __init__(self, hidden_dim: int, dropout: float = 0.08):
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_emb: torch.Tensor,
        global_expanded: torch.Tensor,
        inv_deg: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            edge_input = torch.cat([h[src], h[dst], edge_emb], dim=-1)
            messages = self.msg_mlp(edge_input) * self.gate_mlp(edge_input)

            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, messages)
            agg = agg * inv_deg
        else:
            agg = torch.zeros_like(h)

        upd = self.update_mlp(torch.cat([h, agg, global_expanded], dim=-1))
        return self.norm(h + upd)


class ARHCFGraphNet(nn.Module):
    """Multi-Task Physics-Informed GNN for AR-HCF Confinement Loss & First-Iteration Mode Shifts."""

    def __init__(
        self,
        node_in_dim: int = 21,
        edge_in_dim: int = 10,
        global_in_dim: int = 16,
        hidden_dim: int = 96,
        num_layers: int = 3,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.node_encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(global_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        self.layers = nn.ModuleList([
            EdgeGatedMPNNLayer(hidden_dim, dropout=dropout) for _ in range(num_layers)
        ])

        readout_dim = 5 * hidden_dim
        self.shared_trunk = nn.Sequential(
            nn.Linear(readout_dim, 2 * hidden_dim),
            nn.LayerNorm(2 * hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        # Head 1: LP_01 Confinement Loss [log10(CL_FM_1), softplus_delta_log10(CL_FM_2)]
        self.cl_head = nn.Sequential(
            nn.Linear(hidden_dim + global_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

        # Head 2: LP_01 & LP_11 Effective Index Residuals above Marcatili nguess
        self.neff_head = nn.Sequential(
            nn.Linear(hidden_dim + global_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 7),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = batch["node_features"]
        edge_index = batch["edge_index"]
        edge_attr = batch["edge_attr"]
        g_norm = batch["global_features"]
        batch_idx = batch["batch_idx"]
        num_graphs = int(batch["num_graphs"])

        is_core = x[:, -5] > 0.5
        is_main = x[:, -3] > 0.5
        is_nested_or_rod = (x[:, -2] > 0.5) | (x[:, -1] > 0.5)

        h = self.node_encoder(x)
        e_emb = self.edge_encoder(edge_attr) if edge_attr.size(0) > 0 else torch.zeros((0, self.hidden_dim), device=x.device)
        g_emb = self.global_encoder(g_norm)
        g_expanded = g_emb[batch_idx]

        deg = torch.zeros((x.size(0), 1), dtype=h.dtype, device=h.device)
        if edge_index.numel() > 0:
            dst = edge_index[1]
            deg.index_add_(0, dst, torch.ones((dst.size(0), 1), dtype=h.dtype, device=h.device))
        inv_deg = 1.0 / deg.clamp(min=1.0)

        for layer in self.layers:
            h = layer(h, edge_index, e_emb, g_expanded, inv_deg)

        def _masked_pool(node_emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((num_graphs, self.hidden_dim), dtype=node_emb.dtype, device=node_emb.device)
            counts = torch.zeros((num_graphs, 1), dtype=node_emb.dtype, device=node_emb.device)
            if mask.any():
                b_m = batch_idx[mask]
                out.index_add_(0, b_m, node_emb[mask])
                counts.index_add_(0, b_m, torch.ones((b_m.size(0), 1), dtype=node_emb.dtype, device=node_emb.device))
            return out / counts.clamp(min=1.0)

        h_core = _masked_pool(h, is_core)
        h_primary = _masked_pool(h, is_main)
        h_nested = _masked_pool(h, is_nested_or_rod)
        h_all = _masked_pool(h, torch.ones(h.size(0), dtype=torch.bool, device=h.device))

        readout = torch.cat([h_core, h_primary, h_nested, h_all, g_emb], dim=-1)
        trunk = self.shared_trunk(readout)
        head_in = torch.cat([trunk, g_norm], dim=-1)

        # 1. Confinement loss predictions (log10 dB/km)
        cl_raw = self.cl_head(head_in)
        pred_log10_cl_fm_1 = cl_raw[:, 0]
        pred_log10_cl_fm_2 = pred_log10_cl_fm_1 + F.softplus(cl_raw[:, 1])

        # 2. Physics-informed Effective Index predictions anchored by azimuthal L^-3 ray-cast radius
        neff_raw = self.neff_head(head_in)
        prior_delta_01 = batch["prior_delta_neff_lp01"]
        scale_01 = 0.25 + 1.50 * torch.sigmoid(neff_raw[:, 0])
        fine_01 = F.softplus(neff_raw[:, 0] - 1.5) * (0.25 * NEFF_DELTA_SCALE)
        delta_neff_01 = prior_delta_01 * scale_01 + fine_01
        split_01 = F.softplus(neff_raw[:, 1] - 3.0) * (1e-6)

        # Multiplicative Marcatili-Vincetti Bessel-root scaling from LP_01 to LP_11
        dispersion_factor_11 = 1.0 + 0.25 * torch.tanh(neff_raw[:, 2])
        delta_neff_11 = BESSEL_RATIO_SQ * delta_neff_01 * dispersion_factor_11

        multiplet_11 = neff_raw[:, 3:7] * (1e-5)
        multiplet_11 = multiplet_11 - multiplet_11.mean(dim=-1, keepdim=True)

        nguess_01 = batch["nguess_lp01"]
        nguess_11 = batch["nguess_lp11"]

        pred_neff_lp01 = nguess_01 + delta_neff_01
        pred_neff_lp01_1 = pred_neff_lp01 + 0.5 * split_01
        pred_neff_lp01_2 = pred_neff_lp01 - 0.5 * split_01

        pred_neff_lp11 = nguess_11 + delta_neff_11
        pred_neff_lp11_modes = pred_neff_lp11.unsqueeze(-1) + multiplet_11

        return dict(
            pred_log10_cl_fm=pred_log10_cl_fm_1,
            pred_log10_cl_fm_2=pred_log10_cl_fm_2,
            pred_delta_neff_lp01=delta_neff_01,
            pred_delta_neff_lp11=delta_neff_11,
            pred_neff_lp01=pred_neff_lp01,
            pred_neff_lp01_1=pred_neff_lp01_1,
            pred_neff_lp01_2=pred_neff_lp01_2,
            pred_neff_lp11=pred_neff_lp11,
            pred_neff_lp11_modes=pred_neff_lp11_modes,
        )


def _compute_prior_delta_01(it: dict) -> float:
    wl = float(it.get("wavelength_um", 1.55))
    k0 = 2.0 * math.pi / wl
    rc = float(it["core_radius_um"])
    r_hm3 = float(it["graph"].get("r_hm3_um", rc * 1.16))
    r_eff_prior = rc + 0.67 * max(r_hm3 - rc, 0.05 * rc)
    sq = 1.0 - (U01_BESSEL_ROOT / (k0 * max(r_eff_prior, 1e-3))) ** 2
    neff_prior = math.sqrt(max(sq, 1e-6))
    return max(neff_prior - float(it["nguess_lp01"]), 2e-5)


def collate_graphs(items: list[dict], device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    """Collate a list of pre-tensorized graph dicts into a single batch graph."""
    node_list, edge_idx_list, edge_attr_list, global_list, batch_idx_list = [], [], [], [], []
    node_offset = 0

    for i, item in enumerate(items):
        g = item["graph"]
        nf = g["node_t"]
        ei = g["edge_index_t"]
        ea = g["edge_attr_t"]
        gf = g["global_t"]

        n_nodes = nf.size(0)
        node_list.append(nf)
        if ei.size(1) > 0:
            edge_idx_list.append(ei + node_offset)
            edge_attr_list.append(ea)
        global_list.append(gf)
        batch_idx_list.append(torch.full((n_nodes,), i, dtype=torch.long))
        node_offset += n_nodes

    batch = dict(
        node_features=torch.cat(node_list, dim=0).to(device),
        edge_index=(
            torch.cat(edge_idx_list, dim=1).to(device)
            if edge_idx_list
            else torch.zeros((2, 0), dtype=torch.long, device=device)
        ),
        edge_attr=(
            torch.cat(edge_attr_list, dim=0).to(device)
            if edge_attr_list
            else torch.zeros((0, 10), dtype=torch.float32, device=device)
        ),
        global_features=torch.cat(global_list, dim=0).to(device),
        batch_idx=torch.cat(batch_idx_list, dim=0).to(device),
        num_graphs=len(items),
        nguess_lp01=torch.tensor([it["nguess_lp01"] for it in items], dtype=torch.float64, device=device),
        nguess_lp11=torch.tensor([it["nguess_lp11"] for it in items], dtype=torch.float64, device=device),
        prior_delta_neff_lp01=torch.tensor([_compute_prior_delta_01(it) for it in items], dtype=torch.float64, device=device),
    )

    for key in (
        "log10_cl_fm",
        "log10_cl_fm_2",
        "lp01_neff_re",
        "lp01_1_neff_re",
        "lp01_2_neff_re",
        "lp11_neff_re",
        "delta_neff_lp01",
        "delta_neff_lp11",
    ):
        if key in items[0]:
            vals = [float(it[key]) if it[key] is not None else float("nan") for it in items]
            batch[key] = torch.tensor(vals, dtype=torch.float64, device=device)

    if "lp11_modes" in items[0]:
        batch["lp11_modes"] = torch.tensor(
            [it["lp11_modes"] for it in items],
            dtype=torch.float64,
            device=device,
        )

    if "lp11_mode_count" in items[0]:
        counts = [int(it["lp11_mode_count"]) for it in items]
    elif "lp11_modes" in items[0]:
        counts = []
        for it in items:
            if all(math.isfinite(float(v)) for v in it["lp11_modes"]):
                counts.append(4)
            elif "delta_neff_lp11" in it and math.isfinite(float(it["delta_neff_lp11"])):
                counts.append(1)
            else:
                counts.append(0)
    else:
        counts = [0] * len(items)
    batch["lp11_mode_count"] = torch.tensor(counts, dtype=torch.long, device=device)

    return batch
