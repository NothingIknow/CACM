"""Illuminant estimator model and angular error loss."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import angular_error_deg_torch

BACKBONE_ALIASES = {
    "vit_large": "vit_large_patch16_dinov3.lvd1689m",
    "vit_small": "vit_small_patch16_dinov3.lvd1689m",
    "convnext_large": "convnext_large.dinov3_lvd1689m",
}


def resolve_backbone_name(name: str) -> str:
    """Resolve short backbone aliases to timm model names."""
    return BACKBONE_ALIASES.get(name, name)


class IlluminantEstimator(nn.Module):
    """Pretrained vision backbone with a linear regression head predicting normalized RGB illuminant."""

    def __init__(
        self,
        backbone: str = "vit_large_patch16_dinov3.lvd1689m",
        pretrained: bool = True,
        img_size: int | None = 224,
    ) -> None:
        super().__init__()
        model_name = resolve_backbone_name(backbone)
        kwargs: dict[str, Any] = dict(pretrained=pretrained, num_classes=3)
        try:
            self.model = (
                timm.create_model(model_name, img_size=img_size, **kwargs)
                if img_size is not None
                else timm.create_model(model_name, **kwargs)
            )
        except TypeError:
            self.model = timm.create_model(model_name, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        illum = F.softplus(self.model(x)) + 1e-6
        return illum / illum.sum(dim=1, keepdim=True).clamp_min(1e-6)


class AngularErrorLoss(nn.Module):
    """Mean angular error loss in degrees between predicted and ground-truth illuminants."""

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return angular_error_deg_torch(pred, target, eps=self.eps).mean()


def _strip_ddp_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


def load_estimator_checkpoint(
    checkpoint_path: str | Path,
    backbone: str | None = None,
    img_size: int | None = None,
    device: torch.device | str | None = None,
) -> tuple[IlluminantEstimator, dict[str, Any]]:
    """Load a trained IlluminantEstimator checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    meta = dict(ckpt.get("config", ckpt.get("args", {})))
    state_dict = ckpt.get("model_state", ckpt.get("state_dict"))
    if state_dict is None:
        raise KeyError(f"Checkpoint {checkpoint_path} does not contain model weights")

    resolved_backbone = backbone or meta.get("backbone") or meta.get("encoder") or "vit_large_patch16_dinov3.lvd1689m"
    resolved_img_size = int(img_size) if img_size is not None else int(meta.get("img_size", 224))
    model = IlluminantEstimator(
        backbone=resolved_backbone,
        pretrained=False,
        img_size=resolved_img_size,
    )
    model.load_state_dict(_strip_ddp_prefix(state_dict), strict=True)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model, meta
