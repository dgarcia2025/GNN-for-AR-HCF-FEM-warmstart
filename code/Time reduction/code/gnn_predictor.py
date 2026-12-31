"""GNN checkpoint loader and fast first-iteration effective index (n_eff) predictor."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import torch

# Attach GNN `code/` directory for `graph_builder` and `gnn_model`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAIN_CODE_DIR = PROJECT_ROOT / "GNN" / "code"
if str(MAIN_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_CODE_DIR))

from graph_builder import build_ar_hcf_graph  # noqa: E402
from gnn_model import ARHCFGraphNet, GraphStandardScaler, collate_graphs  # noqa: E402


class GNNWarmStartPredictor:
    """Loads a trained ARHCFGraphNet checkpoint and predicts first-iteration n_eff shifts."""

    def __init__(self, checkpoint_path: Path, torch_threads: int = 1):
        self.checkpoint_path = Path(checkpoint_path).resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"GNN checkpoint not found: {self.checkpoint_path}")

        torch.set_num_threads(max(1, int(torch_threads)))
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.metadata = dict(ckpt.get("metadata") or {})

        self.model = ARHCFGraphNet(hidden_dim=96, num_layers=3, dropout=0.08)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.scaler = GraphStandardScaler.from_state_dict(ckpt["scaler_state_dict"])
        self._warmed_up = False

    def warmup(self, definition: dict, params: dict, wl_um: float = 1.55) -> None:
        """Run one untimed forward pass so lazy PyTorch initialization does not bias geometry #0."""
        if not self._warmed_up:
            _ = self.predict(definition, params, wl_um=wl_um)
            self._warmed_up = True

    @torch.no_grad()
    def predict(self, definition: dict, params: dict, wl_um: float = 1.55) -> dict:
        """Build the physical AR-HCF graph, standardize features, and predict n_eff & CL.

        Returns exact wall-clock `inference_time_s` covering BOTH graph construction
        (including 360-deg azimuthal ray casting) and neural network forward pass.
        """
        t0 = time.perf_counter()
        g = build_ar_hcf_graph(definition, params, wl_um=wl_um)
        g_scaled = self.scaler.transform_graph(g)
        item = dict(
            wavelength_um=float(wl_um),
            core_radius_um=float(g["layout"]["core_radius"]),
            nguess_lp01=float(g["nguess_lp01"]),
            nguess_lp11=float(g["nguess_lp11"]),
            graph=g_scaled,
        )
        batch = collate_graphs([item], device="cpu")
        preds = self.model(batch)
        inference_time_s = time.perf_counter() - t0

        k0 = 2.0 * math.pi / float(wl_um)
        pred_neff_01 = float(preds["pred_neff_lp01"][0].item())
        pred_neff_11 = float(preds["pred_neff_lp11"][0].item())
        pred_log10_cl = float(preds["pred_log10_cl_fm"][0].item())

        return dict(
            pred_neff_lp01=pred_neff_01,
            pred_neff_lp01_1=float(preds["pred_neff_lp01_1"][0].item()),
            pred_neff_lp01_2=float(preds["pred_neff_lp01_2"][0].item()),
            pred_sigma_lp01=-((k0 * pred_neff_01) ** 2),
            pred_neff_lp11=pred_neff_11,
            pred_sigma_lp11=-((k0 * pred_neff_11) ** 2),
            pred_log10_cl_fm=pred_log10_cl,
            pred_cl_fm=10.0 ** pred_log10_cl,
            capillary_nguess_lp01=float(g["nguess_lp01"]),
            capillary_nguess_lp11=float(g["nguess_lp11"]),
            core_radius_um=float(g["layout"]["core_radius"]),
            r_hm3_um=float(g["r_hm3_um"]),
            inference_time_s=float(inference_time_s),
        )


def inspect_general_holdout_designs(models_dir: Path) -> list[str]:
    """Return all left-out unseen designs recorded inside `gnn_General_All_Designs.pt`."""
    ckpt_path = Path(models_dir) / "gnn_General_All_Designs.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt.get("metadata") or {}
    left_out_list = meta.get("left_out_designs")
    if left_out_list:
        return sorted(str(d) for d in left_out_list)
    left_out = meta.get("left_out_design")
    if not left_out:
        raise RuntimeError(f"Checkpoint {ckpt_path} does not record `left_out_design` metadata.")
    return [str(left_out)]


def inspect_general_holdout_design(models_dir: Path) -> str:
    """Return the primary left-out unseen design recorded inside `gnn_General_All_Designs.pt`."""
    return inspect_general_holdout_designs(models_dir)[0]
