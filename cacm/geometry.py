"""Color space geometry, constrained root-polynomial mapping, and angular error metrics."""
from __future__ import annotations

import numpy as np
import torch


def normalize_illuminant_np(illum: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize a 3-channel illuminant vector to unit L1 sum."""
    arr = np.clip(np.asarray(illum, dtype=np.float32), eps, None)
    return (arr / float(np.sum(arr) + eps)).astype(np.float32)


def normalize_illuminant_torch(illum: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize a batch of (B, 3) illuminant vectors to unit L1 sum."""
    arr = torch.clamp(illum, min=eps)
    return arr / arr.sum(dim=1, keepdim=True).clamp_min(eps)


def illum_rgb_to_rb_np(illum: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Convert RGB illuminant(s) to green-normalized chromaticity [r/g, b/g]."""
    arr = np.clip(np.asarray(illum, dtype=np.float32), eps, None)
    if arr.ndim == 1:
        g = max(float(arr[1]), eps)
        return np.asarray([arr[0] / g, arr[2] / g], dtype=np.float32)
    g = np.clip(arr[:, 1:2], eps, None)
    return (arr[:, [0, 2]] / g).astype(np.float32)


def illum_rb_to_rgb_torch(illum_rb: torch.Tensor) -> torch.Tensor:
    """Convert green-normalized (B, 2) chromaticities [r/g, b/g] to (B, 3) RGB."""
    return torch.stack(
        [illum_rb[:, 0], torch.ones_like(illum_rb[:, 0]), illum_rb[:, 1]],
        dim=-1,
    )


def root_poly_features_np(rgb: np.ndarray) -> np.ndarray:
    """Second-order root-polynomial features: (r, g, b, sqrt(rg), sqrt(rb), sqrt(gb))."""
    arr = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, None)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    return np.stack(
        [
            r,
            g,
            b,
            np.sqrt(np.clip(r * g, 0.0, None)),
            np.sqrt(np.clip(r * b, 0.0, None)),
            np.sqrt(np.clip(g * b, 0.0, None)),
        ],
        axis=-1,
    ).astype(np.float32)


def root_poly_features_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Second-order root-polynomial features in PyTorch."""
    arr = torch.clamp(rgb, min=0.0)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    return torch.stack(
        [
            r,
            g,
            b,
            torch.sqrt(torch.clamp(r * g, min=0.0)),
            torch.sqrt(torch.clamp(r * b, min=0.0)),
            torch.sqrt(torch.clamp(g * b, min=0.0)),
        ],
        dim=-1,
    )


def build_base_diagonal_np(
    illum_a_rb: np.ndarray,
    illum_b_rb: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """Construct the 6x3 base diagonal mapping M_0 mapping illum_a to illum_b."""
    a = np.clip(np.asarray(illum_a_rb, dtype=np.float32), eps, None)
    b = np.clip(np.asarray(illum_b_rb, dtype=np.float32), eps, None)
    m0 = np.zeros((6, 3), dtype=np.float32)
    m0[0, 0] = b[0] / a[0]
    m0[1, 1] = 1.0
    m0[2, 2] = b[1] / a[1]
    return m0


def build_base_diagonal_torch(
    illum_a_rb: torch.Tensor,
    illum_b_rb: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Construct batched (B, 6, 3) base diagonal mapping matrices M_0."""
    a = torch.clamp(illum_a_rb, min=eps)
    b = torch.clamp(illum_b_rb, min=eps)
    m0 = torch.zeros(a.shape[0], 6, 3, device=a.device, dtype=a.dtype)
    m0[:, 0, 0] = b[:, 0] / a[:, 0]
    m0[:, 1, 1] = 1.0
    m0[:, 2, 2] = b[:, 1] / a[:, 1]
    return m0


def reconstruct_mapping_matrix_np(
    w_raw: np.ndarray,
    illum_a_rb: np.ndarray,
    illum_b_rb: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """Construct illuminant-preserving 6x3 mapping M = M_0 + P W."""
    a = np.clip(np.asarray(illum_a_rb, dtype=np.float32), eps, None)
    phi1 = root_poly_features_np(np.asarray([a[0], 1.0, a[1]], dtype=np.float32))
    norm_sq = max(float(np.dot(phi1, phi1)), eps)
    proj = np.eye(6, dtype=np.float32) - np.outer(phi1, phi1) / norm_sq
    m0 = build_base_diagonal_np(illum_a_rb, illum_b_rb, eps=eps)
    return (m0 + proj @ np.asarray(w_raw, dtype=np.float32).reshape(6, 3)).astype(np.float32)


def reconstruct_mapping_matrix_torch(
    w_raw: torch.Tensor,
    illum_a_rb: torch.Tensor,
    illum_b_rb: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Construct batched (B, 6, 3) illuminant-preserving mappings M = M_0 + P W."""
    a = torch.clamp(illum_a_rb, min=eps)
    phi1 = root_poly_features_torch(illum_rb_to_rgb_torch(a))
    norm_sq = torch.sum(phi1 * phi1, dim=-1, keepdim=True).clamp(min=eps)
    outer = phi1.unsqueeze(-1) @ phi1.unsqueeze(-2)
    eye = torch.eye(6, device=phi1.device, dtype=phi1.dtype).unsqueeze(0).expand(phi1.shape[0], -1, -1)
    proj = eye - outer / norm_sq.unsqueeze(-1)
    m0 = build_base_diagonal_torch(illum_a_rb, illum_b_rb, eps=eps)
    return m0 + torch.bmm(proj, w_raw.reshape(-1, 6, 3))


def apply_mapping_matrix_np(img: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Apply a 6x3 root-polynomial mapping matrix to an (H, W, 3) linear RGB image."""
    feats = root_poly_features_np(img)
    return np.einsum("hwk,kc->hwc", feats, np.asarray(mat, dtype=np.float32)).astype(np.float32)


def normalize_linear_image_np(img: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Rescale a linear RGB image by its maximum intensity into [0, 1]."""
    arr = np.clip(np.asarray(img, dtype=np.float32), 0.0, None)
    max_val = float(arr.max())
    if max_val > eps:
        arr = arr / max_val
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def angular_error_deg_np(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """Compute angular error in degrees between two 3-vectors."""
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    va = va / (float(np.linalg.norm(va)) + eps)
    vb = vb / (float(np.linalg.norm(vb)) + eps)
    sin_v = float(np.linalg.norm(np.cross(va, vb)))
    cos_v = float(np.clip(np.dot(va, vb), -1.0, 1.0))
    return float(np.degrees(np.arctan2(sin_v, cos_v)))


def angular_error_deg_torch(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute batched angular errors in degrees between (B, 3) tensors."""
    va = a / torch.linalg.norm(a, dim=1, keepdim=True).clamp_min(eps)
    vb = b / torch.linalg.norm(b, dim=1, keepdim=True).clamp_min(eps)
    sin_v = torch.linalg.norm(torch.cross(va, vb, dim=1), dim=1)
    cos_v = torch.sum(va * vb, dim=1).clamp(-1.0, 1.0)
    return torch.atan2(sin_v, cos_v) * (180.0 / np.pi)


def summarize_angular_errors(errors: list[float] | np.ndarray) -> dict[str, float]:
    """Compute standard color constancy metrics: Mean, Median, Trimean, Best-25%, Worst-25%."""
    arr = np.sort(np.asarray(errors, dtype=np.float64))
    n = int(arr.size)
    if n == 0:
        return {"mean": 0.0, "median": 0.0, "trimean": 0.0, "best_25": 0.0, "worst_25": 0.0}
    q1, med, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
    k = max(1, int(round(0.25 * n)))
    return {
        "mean": float(np.mean(arr)),
        "median": float(med),
        "trimean": float(0.25 * q1 + 0.50 * med + 0.25 * q3),
        "best_25": float(np.mean(arr[:k])),
        "worst_25": float(np.mean(arr[-k:])),
    }
