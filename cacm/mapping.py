"""Cross-camera color mapping MLP and predictor."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .geometry import (
    build_base_diagonal_np,
    illum_rgb_to_rb_np,
    reconstruct_mapping_matrix_np,
    reconstruct_mapping_matrix_torch,
)

MATRIX_NAMES = ("ColorMatrix1", "ColorMatrix2", "ForwardMatrix1", "ForwardMatrix2")
ADOBE_PREFIX = "ADOBE::"
RESIDUAL_DIM = 18
INPUT_DIM = 76  # 2 (illum_a) + 2 (illum_b) + 36 (C_a) + 36 (C_b)

DATASET_CAMERA_TO_MATRIX_KEY = {
    ("nus8", "Canon1DsMkIII"): "NUS_Canon1DsMkIII",
    ("nus8", "Canon600D"): "NUS_Canon600D",
    ("nus8", "FujifilmXM1"): "NUS_FujifilmXM1",
    ("nus8", "NikonD5200"): "NUS_NikonD5200",
    ("nus8", "OlympusEPL6"): "NUS_OlympusEPL6",
    ("nus8", "PanasonicGX1"): "NUS_PanasonicGX1",
    ("nus8", "SamsungNX2000"): "NUS_SamsungNX2000",
    ("nus8", "SonyA57"): "NUS_SonyA57",
    ("gehler", "canon1d"): "Gehler-Shi_1D",
    ("gehler", "canon5d"): "Gehler-Shi_5D",
    ("intel_tau", "Canon_5DSR"): "Intel-TAU_Canon_EOS_5DS",
    ("intel_tau", "Nikon_D810"): "Intel-TAU_Nikon_D810",
    ("cubeplus", "Canon_550D"): "Cube+_Canon_550D",
}


def load_camera_matrices(matrix_json: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """Load camera DNG color and forward matrices from JSON."""
    with open(matrix_json, "r", encoding="utf-8") as f:
        payload = json.load(f)
    raw = payload["matrices"] if "matrices" in payload else payload
    matrices: dict[str, dict[str, np.ndarray]] = {}
    for key, item in raw.items():
        matrices[str(key)] = {
            name: np.asarray(item[name], dtype=np.float32).reshape(3, 3)
            for name in MATRIX_NAMES
        }
    return matrices


def get_adobe_camera_keys(matrices: dict[str, dict[str, np.ndarray]]) -> list[str]:
    """Return sorted list of Adobe Standard DNG camera keys in the pool."""
    return sorted(k for k in matrices if k.startswith(ADOBE_PREFIX))


class ColorMappingMLP(nn.Module):
    """Lightweight MLP predicting the 6x3 cross-camera residual W from camera metadata and illuminants."""

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        dropout: float = 0.05,
        output_dim: int = RESIDUAL_DIM,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = int(input_dim)
        for dim in hidden_dims:
            layers.append(nn.Linear(prev, int(dim)))
            layers.append(nn.LayerNorm(int(dim)))
            layers.append(nn.GELU())
            if dropout > 0.0:
                layers.append(nn.Dropout(float(dropout)))
            prev = int(dim)
        self.head = nn.Linear(prev, int(output_dim))
        layers.append(self.head)
        self.net = nn.Sequential(*layers)

    def forward_residual(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out[:, :RESIDUAL_DIM]

    def forward(
        self,
        x: torch.Tensor,
        illum_a_rb: torch.Tensor,
        illum_b_rb: torch.Tensor,
    ) -> torch.Tensor:
        w_raw = self.forward_residual(x)
        return reconstruct_mapping_matrix_torch(w_raw, illum_a_rb, illum_b_rb)


class ColorMappingPredictor:
    """Frozen cross-camera mapping predictor with optional stochastic residual perturbation."""

    def __init__(
        self,
        checkpoint_path: str | Path | None,
        matrix_json: str | Path,
        alpha: float = 0.01,
        diagonal_only: bool = False,
        min_std: float = 1e-6,
    ) -> None:
        self.alpha = float(alpha)
        self.diagonal_only = bool(diagonal_only)
        self.min_std = float(min_std)
        self.matrices = load_camera_matrices(matrix_json)

        self.model: ColorMappingMLP | None = None
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None

        if not self.diagonal_only:
            if checkpoint_path is None:
                raise ValueError("checkpoint_path is required when diagonal_only=False")
            ckpt_path = Path(checkpoint_path)
            if not ckpt_path.is_file():
                raise FileNotFoundError(ckpt_path)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            config = dict(ckpt.get("config", {}))
            state_dict = ckpt["state_dict"]
            input_dim = int(config.get("input_dim", INPUT_DIM))
            hidden_dims = [int(d) for d in config.get("hidden_dims", [128, 64])]
            dropout = float(config.get("dropout", 0.05))

            head_w = state_dict.get("head.weight", state_dict.get("net.8.weight"))
            output_dim = int(head_w.shape[0]) if head_w is not None else RESIDUAL_DIM

            self.model = ColorMappingMLP(
                input_dim=input_dim,
                hidden_dims=hidden_dims,
                dropout=dropout,
                output_dim=output_dim,
            )
            missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
            if missing and not unexpected:
                # Support checkpoints saved without the explicit .head alias.
                remapped = dict(state_dict)
                last_idx = len(self.model.net) - 1
                if f"net.{last_idx}.weight" in remapped:
                    remapped["head.weight"] = remapped[f"net.{last_idx}.weight"]
                    remapped["head.bias"] = remapped[f"net.{last_idx}.bias"]
                self.model.load_state_dict(remapped, strict=True)
            self.model.eval()
            self.x_mean = np.asarray(ckpt["x_mean"], dtype=np.float32).reshape(1, input_dim)
            self.x_std = np.asarray(ckpt["x_std"], dtype=np.float32).reshape(1, input_dim)

    def matrices_for_camera(self, dataset: str, camera: str) -> dict[str, np.ndarray]:
        if dataset == "adobe" or str(camera).startswith(ADOBE_PREFIX):
            return self.matrices[str(camera)]
        key = DATASET_CAMERA_TO_MATRIX_KEY[(str(dataset), str(camera))]
        return self.matrices[key]

    def _build_feature(
        self,
        illum_a_rb: np.ndarray,
        illum_b_rb: np.ndarray,
        mat_a: dict[str, np.ndarray],
        mat_b: dict[str, np.ndarray],
    ) -> np.ndarray:
        parts = [illum_a_rb, illum_b_rb]
        for item in (mat_a, mat_b):
            for name in MATRIX_NAMES:
                parts.append(item[name].reshape(-1))
        x = np.concatenate(parts, axis=0).reshape(1, -1).astype(np.float32)
        assert self.x_mean is not None and self.x_std is not None
        return (x - self.x_mean) / np.maximum(self.x_std, 1e-6)

    @torch.no_grad()
    def predict_matrix(
        self,
        illum_a: np.ndarray,
        illum_b: np.ndarray,
        source_dataset: str,
        source_camera: str,
        target_dataset: str,
        target_camera: str,
    ) -> np.ndarray:
        """Predict the 6x3 cross-camera mapping matrix from source to target camera."""
        illum_a_rb = illum_rgb_to_rb_np(illum_a)
        illum_b_rb = illum_rgb_to_rb_np(illum_b)

        if self.diagonal_only:
            return build_base_diagonal_np(illum_a_rb, illum_b_rb)

        assert self.model is not None
        mat_a = self.matrices_for_camera(source_dataset, source_camera)
        mat_b = self.matrices_for_camera(target_dataset, target_camera)
        x = torch.from_numpy(self._build_feature(illum_a_rb, illum_b_rb, mat_a, mat_b))
        w_mu = self.model.forward_residual(x)

        if self.alpha > 0.0:
            std = (w_mu.abs().clamp(min=self.min_std) * self.alpha).clamp(min=self.min_std)
            w_sample = w_mu + torch.randn_like(w_mu) * std
        else:
            w_sample = w_mu

        w_np = w_sample.cpu().numpy().reshape(6, 3).astype(np.float32)
        return reconstruct_mapping_matrix_np(w_np, illum_a_rb, illum_b_rb)
