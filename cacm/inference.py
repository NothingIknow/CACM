"""Iterative illuminant refinement and benchmark evaluation."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .geometry import (
    angular_error_deg_torch,
    normalize_illuminant_torch,
    summarize_angular_errors,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@torch.no_grad()
def iterative_predict(
    model: nn.Module,
    imgs_linear: np.ndarray | torch.Tensor,
    iterations: int = 3,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run T-step iterative illuminant refinement on a batch of linear RGB images.

    Args:
        model: Trained IlluminantEstimator in eval mode.
        imgs_linear: Linear RGB batch of shape (B, H, W, 3) as numpy array or (B, 3, H, W) tensor.
        iterations: Number of refinement iterations T (default: 3).
        device: Computation device.

    Returns:
        final_pred: (B, 3) normalized illuminant estimate after T iterations.
        history: List of T tensors of shape (B, 3) containing estimates at each iteration.
    """
    dev = torch.device(device)
    if isinstance(imgs_linear, np.ndarray):
        arr = np.asarray(imgs_linear, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        img_current = torch.from_numpy(arr.transpose(0, 3, 1, 2).copy()).to(dev)
    else:
        img_current = imgs_linear.to(dev, dtype=torch.float32)
        if img_current.ndim == 3:
            img_current = img_current.unsqueeze(0)

    batch_size = img_current.shape[0]
    cumulative = normalize_illuminant_torch(torch.ones((batch_size, 3), dtype=torch.float32, device=dev))
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=dev).view(1, 3, 1, 1)

    history: list[torch.Tensor] = []
    for _ in range(max(1, int(iterations))):
        max_per_img = img_current.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
        inp = (img_current / max_per_img).clamp(0.0, 1.0)
        inp = (inp - mean) / std

        residual_pred = normalize_illuminant_torch(model(inp))
        cumulative = normalize_illuminant_torch(cumulative * residual_pred)
        history.append(cumulative.clone())

        img_current = torch.clamp(
            img_current / residual_pred[:, :, None, None].clamp_min(1e-8),
            min=0.0,
        )

    return cumulative, history


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    imgs_linear: np.ndarray,
    gt_illum: np.ndarray,
    iterations: int = 3,
    batch_size: int = 64,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Evaluate iterative illuminant estimation across a dataset."""
    dev = torch.device(device)
    model.eval()
    n = int(len(imgs_linear))
    num_iters = max(1, int(iterations))
    per_iter_errors: list[list[float]] = [[] for _ in range(num_iters)]

    for start in range(0, n, max(1, int(batch_size))):
        end = min(start + int(batch_size), n)
        _, history = iterative_predict(
            model=model,
            imgs_linear=imgs_linear[start:end],
            iterations=num_iters,
            device=dev,
        )
        gt_batch = normalize_illuminant_torch(
            torch.from_numpy(np.asarray(gt_illum[start:end], dtype=np.float32)).to(dev)
        )
        for it_idx, pred_t in enumerate(history):
            errs = angular_error_deg_torch(pred_t, gt_batch).cpu().tolist()
            per_iter_errors[it_idx].extend(errs)

    metrics_by_iter = [summarize_angular_errors(errs) for errs in per_iter_errors]
    return {
        "num_images": n,
        "iterations": num_iters,
        "final": metrics_by_iter[-1],
        "by_iteration": metrics_by_iter,
    }
